"""
Face detection using InsightFace (CPU safe).
Global FaceDetector instance for efficient reuse.
"""
import cv2
import numpy as np
from insightface.app import FaceAnalysis
from typing import List, Dict, Optional
import logging
import os

logger = logging.getLogger(__name__)


class FaceDetector:
    """Face detection + embedding using InsightFace (CPU safe)."""

    _instance: Optional['FaceDetector'] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        
        self.det_size = (640, 640)  # Smaller size for CPU efficiency
        
        # Optional: explicit model root (helps on Windows sometimes)
        self.model_root = os.path.join(os.path.expanduser("~"), ".insightface", "models")

        self.app = None
        self._initialized = True
        self._init_model()

    def _init_model(self):
        """Initialize the face analysis model."""
        # Try preferred model first (antelopev2), fallback to buffalo_l
        preferred_model = "antelopev2"
        fallback_model = "buffalo_l"

        # Try preferred model first
        if preferred_model:
            try:
                logger.info(f"Initializing FaceDetector with model: {preferred_model}")
                self.app = FaceAnalysis(name=preferred_model, root=self.model_root)
                self.app.prepare(ctx_id=-1, det_size=self.det_size)
                logger.info(f"FaceDetector initialized successfully with {preferred_model}")
                return
            except Exception as e:
                logger.warning(f"Failed to load {preferred_model}: {e}")

        # Fallback model
        try:
            logger.info(f"Falling back to model: {fallback_model}")
            self.app = FaceAnalysis(name=fallback_model, root=self.model_root)
            self.app.prepare(ctx_id=-1, det_size=self.det_size)
            logger.info(f"FaceDetector initialized successfully with {fallback_model}")
        except Exception as e:
            logger.error(f"Failed to initialize FaceDetector with fallback model: {e}")
            raise RuntimeError(f"Failed to initialize FaceDetector: {e}")

    def detect_faces(self, image_bytes: bytes) -> List[Dict]:
        """
        Detect faces in image with embeddings.
        
        Args:
            image_bytes: Raw image bytes
            
        Returns:
            List of face dicts: bbox, embedding, quality info
        """
        if self.app is None:
            raise RuntimeError("FaceDetector not initialized")
        
        # Decode image
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError("Invalid image data")

        # Detect faces
        faces = self.app.get(img)
        processed_faces: List[Dict] = []

        for face in faces:
            bbox = face.bbox
            
            # Get bounding box coordinates
            bbox_list = bbox.tolist() if hasattr(bbox, "tolist") else bbox
            
            # Basic quality check based on bbox size
            width = bbox_list[2] - bbox_list[0]
            height = bbox_list[3] - bbox_list[1]
            min_size = 50  # Minimum face size in pixels
            
            is_quality = width >= min_size and height >= min_size
            quality_reason = "face_detected" if is_quality else "face_too_small"

            processed_faces.append({
                "bbox": bbox_list,
                "embedding": face.embedding,
                "is_quality": is_quality,
                "quality_reason": quality_reason,
                "face_id": len(processed_faces) + 1
            })

        logger.debug(f"Detected {len(processed_faces)} faces")
        return processed_faces

    def extract_embedding(self, face) -> np.ndarray:
        """
        Extract embedding from a detected face.
        
        Args:
            face: Face object from InsightFace
            
        Returns:
            Face embedding as numpy array
        """
        return np.array(face.embedding, dtype=np.float32)


# Global detector instance
_detector: Optional[FaceDetector] = None


def get_face_detector() -> FaceDetector:
    """Get global FaceDetector instance."""
    global _detector
    if _detector is None:
        _detector = FaceDetector()
    return _detector


def detect_faces(image_bytes: bytes) -> List[Dict]:
    """Detect faces in image using global detector."""
    detector = get_face_detector()
    return detector.detect_faces(image_bytes)
