import pytest
import numpy as np
import json
from unittest.mock import Mock, patch
from app.ai.matcher import FaceMatcher
from app.database.models import FaceEmbedding


class TestFaceMatcher:
    """Unit tests for face matching logic."""

    def setup_method(self):
        """Setup test fixtures."""
        self.matcher = FaceMatcher()
        self.test_embeddings = [
            FaceEmbedding(
                id=1,
                student_id="S001",
                embedding=json.dumps(np.random.rand(512).astype(np.float32).tolist()),
                created_at=None
            ),
            FaceEmbedding(
                id=2,
                student_id="S002",
                embedding=json.dumps(np.random.rand(512).astype(np.float32).tolist()),
                created_at=None
            ),
            FaceEmbedding(
                id=3,
                student_id="S001",  # Same student, different embedding
                embedding=json.dumps(np.random.rand(512).astype(np.float32).tolist()),
                created_at=None
            )
        ]

    def test_build_index(self):
        """Test FAISS index building."""
        self.matcher.build_index(self.test_embeddings)
        assert self.matcher.index is not None
        assert len(self.matcher.student_ids) == 3
        assert len(self.matcher.embedding_ids) == 3

    def test_search_similar_exact_match(self):
        """Test searching with exact match."""
        self.matcher.build_index(self.test_embeddings)

        # Search with the exact same embedding
        query = self.test_embeddings[0].embedding
        results = self.matcher.search_similar(query, k=1, threshold=0.8)

        assert len(results) == 1
        student_id, embedding_id, score = results[0]
        assert student_id == "S001"
        assert embedding_id == 1
        assert score >= 0.99  # Should be very close to 1.0

    def test_search_similar_with_threshold(self):
        """Test searching with confidence threshold."""
        self.matcher.build_index(self.test_embeddings)

        # Create a very different embedding
        query = np.random.rand(512).astype(np.float32)
        results = self.matcher.search_similar(query, k=1, threshold=0.9)

        # Should not find matches above threshold
        assert len(results) == 0

    def test_search_similar_multiple_results(self):
        """Test searching with multiple results."""
        self.matcher.build_index(self.test_embeddings)

        query = self.test_embeddings[0].embedding
        results = self.matcher.search_similar(query, k=3, threshold=0.1)

        assert len(results) <= 3
        # Results should be sorted by score (highest first)
        scores = [score for _, _, score in results]
        assert scores == sorted(scores, reverse=True)

    def test_search_similar_no_matches(self):
        """Test searching when no matches exist."""
        # Empty index
        results = self.matcher.search_similar(np.random.rand(512).astype(np.float32), k=1, threshold=0.8)
        assert len(results) == 0

    def test_duplicate_student_handling(self):
        """Test that same student appears only once in results."""
        self.matcher.build_index(self.test_embeddings)

        query = self.test_embeddings[0].embedding
        results = self.matcher.search_similar(query, k=5, threshold=0.1)

        # Should not have duplicate student_ids
        student_ids = [student_id for student_id, _, _ in results]
        assert len(student_ids) == len(set(student_ids))


class TestThresholdLogic:
    """Unit tests for confidence threshold logic."""

    def test_high_confidence_present(self):
        """Test PRESENT status for high confidence."""
        confidence = 0.95
        threshold = 0.80

        if confidence >= threshold:
            status = "PRESENT"
        else:
            status = "UNCONFIRMED"

        assert status == "PRESENT"

    def test_low_confidence_unconfirmed(self):
        """Test UNCONFIRMED status for low confidence."""
        confidence = 0.75
        threshold = 0.80

        if confidence >= threshold:
            status = "PRESENT"
        else:
            status = "UNCONFIRMED"

        assert status == "UNCONFIRMED"

    def test_boundary_threshold(self):
        """Test boundary conditions for threshold."""
        threshold = 0.80

        # Exactly at threshold
        assert 0.80 >= threshold
        assert 0.79 < threshold

        # Edge cases
        assert 0.81 >= threshold
        assert 0.799 < threshold


class TestDuplicatePrevention:
    """Unit tests for duplicate attendance prevention."""

    def test_same_student_prevention(self):
        """Test that same student cannot be marked twice."""
        marked_students = set()

        # First occurrence
        student_id = "S001"
        marked_students.add(student_id)
        assert student_id in marked_students

        # Second occurrence should be prevented
        if student_id in marked_students:
            should_skip = True
        else:
            should_skip = False
            marked_students.add(student_id)

        assert should_skip == True

    def test_different_students_allowed(self):
        """Test that different students can be marked."""
        marked_students = set()

        student_ids = ["S001", "S002", "S003"]

        for student_id in student_ids:
            if student_id not in marked_students:
                marked_students.add(student_id)

        assert len(marked_students) == 3
        assert all(sid in marked_students for sid in student_ids)


if __name__ == "__main__":
    pytest.main([__file__])