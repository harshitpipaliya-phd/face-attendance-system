"""
FAISS-based face matcher with dict embedding support.
Optimized for CPU environment with cosine similarity matching.
"""
import numpy as np
import faiss
from typing import Dict, List, Tuple, Optional
import logging

logger = logging.getLogger(__name__)


class FaceMatcher:
    """FAISS-based face matcher for fast similarity search with cosine similarity."""

    def __init__(self):
        self.index: Optional[faiss.IndexFlatIP] = None
        self.embeddings: Dict[str, np.ndarray] = {}
        self.student_ids: List[str] = []
        self._dimension: int = 0

    # -------------------------
    # Helpers
    # -------------------------
    @staticmethod
    def _ensure_2d_float32(x: np.ndarray) -> np.ndarray:
        """Ensure array is float32 and 2D (N, dim)."""
        x = np.asarray(x, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2:
            raise ValueError(f"Embedding must be 1D or 2D, got shape {x.shape}")
        return x

    @staticmethod
    def _l2_normalize_rows(x: np.ndarray) -> np.ndarray:
        """
        L2 normalize rows of x. x must be 2D (N, dim).
        Uses FAISS normalize_L2 for correctness and speed.
        """
        x = FaceMatcher._ensure_2d_float32(x)
        faiss.normalize_L2(x)
        return x

    # -------------------------
    # Index building
    # -------------------------
    def build_index_from_dict(
        self,
        embedding_dict: Dict[str, np.ndarray],
        dimension: int = 512
    ):
        """
        Build FAISS index from dictionary of embeddings.
        Args:
            embedding_dict: Dict mapping student_id -> embedding numpy array
            dimension: Embedding dimension (default 512 for InsightFace)
        """
        if not embedding_dict:
            logger.warning("Empty embeddings dictionary provided")
            self.index = None
            self.embeddings = {}
            self.student_ids = []
            self._dimension = 0
            return

        self.embeddings = embedding_dict
        self.student_ids = list(embedding_dict.keys())

        embeddings_array = np.asarray(list(embedding_dict.values()), dtype=np.float32)
        embeddings_array = self._ensure_2d_float32(embeddings_array)

        # Use actual dim from data (safer than trusting passed dimension)
        dim = embeddings_array.shape[1]
        self._dimension = dim

        # Normalize all vectors
        embeddings_array = self._l2_normalize_rows(embeddings_array)

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings_array)

        # Defensive consistency check
        if self.index.ntotal != len(self.student_ids):
            raise RuntimeError(
                f"FAISS ntotal ({self.index.ntotal}) != student_ids len ({len(self.student_ids)})"
            )

        logger.info(f"FAISS index built: ntotal={self.index.ntotal}, student_ids_len={len(self.student_ids)}")

    def build_index_from_flat_embeddings(
        self,
        embeddings_list: List[np.ndarray],
        student_keys: List[str],
        dimension: int = 512
    ):
        """
        Build FAISS index from a list of flattened embeddings with explicit keys.
        Used for multi-image gallery per student.
        Args:
            embeddings_list: List of embedding numpy arrays
            student_keys: List of keys corresponding to each embedding (e.g., "{student_id}#{idx}")
            dimension: Embedding dimension (default 512 for InsightFace)
        """
        if not embeddings_list:
            logger.warning("Empty embeddings list provided")
            self.index = None
            self.embeddings = {}
            self.student_ids = []
            self._dimension = 0
            return

        if len(student_keys) != len(embeddings_list):
            raise ValueError(f"student_keys({len(student_keys)}) != embeddings_list({len(embeddings_list)})")

        self.student_ids = list(student_keys)

        embeddings_array = np.asarray(embeddings_list, dtype=np.float32)
        embeddings_array = self._ensure_2d_float32(embeddings_array)

        # Use actual dim from data
        dim = embeddings_array.shape[1]
        self._dimension = dim

        # Normalize all vectors
        embeddings_array = self._l2_normalize_rows(embeddings_array)

        self.index = faiss.IndexFlatIP(dim)
        self.index.add(embeddings_array)

        if self.index.ntotal != len(self.student_ids):
            raise RuntimeError(
                f"FAISS ntotal ({self.index.ntotal}) != student_ids len ({len(self.student_ids)})"
            )

        logger.info(f"FAISS index built: ntotal={self.index.ntotal}, student_ids_len={len(self.student_ids)}")

    # -------------------------
    # Search
    # -------------------------
    def find_best_match(
        self,
        query_embedding: np.ndarray,
        threshold: float = 0.50
    ) -> Tuple[Optional[str], float]:
        """
        Find best matching key above threshold.
        Returns:
            (key, score) or (None, 0.0)
        """
        # index exists?
        if self.index is None or self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return None, 0.0

        if not self.student_ids:
            logger.error("student_ids list is empty or None")
            return None, 0.0

        # Prepare query: (1, dim)
        q = self._ensure_2d_float32(query_embedding)

        # Must be exactly one query vector
        if q.shape[0] != 1:
            q = q[:1, :]

        # Normalize query
        q = self._l2_normalize_rows(q)

        # Search top-1
        scores, indices = self.index.search(q, 1)

        # Validate outputs
        if indices is None or scores is None or indices.size == 0 or scores.size == 0:
            logger.error("FAISS search returned empty results")
            return None, 0.0

        best_idx = int(indices[0][0])
        best_score = float(scores[0][0])

        # FAISS uses -1 sometimes
        if best_idx < 0:
            return None, 0.0

        # Critical mapping guard
        if best_idx >= len(self.student_ids):
            logger.error(
                f"FAISS best_idx out of range: best_idx={best_idx}, "
                f"student_ids_len={len(self.student_ids)}, ntotal={self.index.ntotal}"
            )
            return None, 0.0

        if best_score < float(threshold):
            return None, 0.0

        return self.student_ids[best_idx], best_score

    def search_similar(
        self,
        query_embedding: np.ndarray,
        k: int = 1,
        threshold: float = 0.0
    ) -> List[Tuple[str, float]]:
        """
        Search for similar faces using cosine similarity.
        Returns list of (key, score).
        """
        if self.index is None or self.index.ntotal == 0:
            logger.warning("FAISS index is empty")
            return []

        if not self.student_ids:
            logger.error("student_ids list is empty or None")
            return []

        q = self._ensure_2d_float32(query_embedding)
        if q.shape[0] != 1:
            q = q[:1, :]

        q = self._l2_normalize_rows(q)

        k = int(max(1, min(k, self.index.ntotal)))
        scores, indices = self.index.search(q, k)

        if indices is None or scores is None or indices.size == 0 or scores.size == 0:
            logger.error("FAISS search returned empty results")
            return []

        results: List[Tuple[str, float]] = []
        for score, idx in zip(scores[0], indices[0]):
            idx = int(idx)
            score = float(score)
            if idx < 0 or score < float(threshold):
                continue
            if idx >= len(self.student_ids):
                logger.error(
                    f"FAISS idx out of range in search_similar: idx={idx}, "
                    f"student_ids_len={len(self.student_ids)}, ntotal={self.index.ntotal}"
                )
                continue
            results.append((self.student_ids[idx], score))

        return results

    # -------------------------
    # Utilities
    # -------------------------
    @staticmethod
    def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
        """Cosine similarity between two 1D embeddings."""
        a = np.asarray(embedding1, dtype=np.float32).reshape(1, -1)
        b = np.asarray(embedding2, dtype=np.float32).reshape(1, -1)
        faiss.normalize_L2(a)
        faiss.normalize_L2(b)
        return float(np.dot(a[0], b[0]))

    def get_embedding_count(self) -> int:
        return int(self.index.ntotal) if self.index else 0

    def clear(self):
        self.index = None
        self.embeddings = {}
        self.student_ids = []
        self._dimension = 0


# Global matcher instance
_matcher: Optional[FaceMatcher] = None


def get_face_matcher() -> FaceMatcher:
    global _matcher
    if _matcher is None:
        _matcher = FaceMatcher()
    return _matcher


def cosine_similarity(embedding1: np.ndarray, embedding2: np.ndarray) -> float:
    return FaceMatcher.cosine_similarity(embedding1, embedding2)