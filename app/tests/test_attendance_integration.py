import pytest
from fastapi.testclient import TestClient
from app.main import app
from app.database.database import SessionLocal, engine
from app.database.models import Base
from app.core.security import create_access_token
import os
import time

client = TestClient(app)

@pytest.fixture(scope="module")
def setup_database():
    Base.metadata.create_all(bind=engine)
    yield
    Base.metadata.drop_all(bind=engine)

@pytest.fixture
def auth_token():
    # Create a test token
    token = create_access_token({"sub": "test_user"})
    return token

def test_attendance_endpoint_structure(auth_token):
    """Test that attendance endpoint returns proper JSON structure."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "class_id": "10A",
            "division": "A",
            "date": "2024-01-15",
            "subject": "Mathematics",
            "confidence_threshold": "0.80"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )

    assert response.status_code == 200
    data = response.json()

    # Check response structure
    required_fields = ["success", "message", "processing_time_ms", "summary", "attendance"]
    for field in required_fields:
        assert field in data

    # Check summary structure
    summary = data["summary"]
    summary_fields = ["total_faces_detected", "total_matched", "total_unknown", "total_unconfirmed", "attendance_marked"]
    for field in summary_fields:
        assert field in summary
        assert isinstance(summary[field], int)
        assert summary[field] >= 0

    # Check attendance array
    assert isinstance(data["attendance"], list)

def test_attendance_performance_requirement(auth_token):
    """Test that attendance processing completes within 2 seconds."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    start_time = time.time()
    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "class_id": "10A",
            "division": "A",
            "date": "2024-01-15",
            "subject": "Mathematics",
            "confidence_threshold": "0.80"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )
    end_time = time.time()

    processing_time = end_time - start_time
    assert processing_time < 2.0, f"Processing took {processing_time:.2f}s, should be < 2.0s"

    # Also check the reported processing time
    data = response.json()
    assert data["processing_time_ms"] < 2000

def test_attendance_invalid_image_format(auth_token):
    """Test error handling for invalid image formats."""
    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.txt", b"not an image", "text/plain")},
        data={
            "class_id": "10A",
            "division": "A",
            "date": "2024-01-15",
            "subject": "Mathematics",
            "confidence_threshold": "0.80"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )
    assert response.status_code == 400
    data = response.json()
    assert not data["success"]
    assert "error_code" in data

def test_attendance_missing_required_fields(auth_token):
    """Test error handling for missing required fields."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    # Missing class_id
    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "division": "A",
            "date": "2024-01-15",
            "subject": "Mathematics",
            "confidence_threshold": "0.80"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )
    assert response.status_code == 422  # Validation error

def test_attendance_invalid_date_format(auth_token):
    """Test error handling for invalid date formats."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "class_id": "10A",
            "division": "A",
            "date": "invalid-date",
            "subject": "Mathematics",
            "confidence_threshold": "0.80"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )
    assert response.status_code == 422  # Validation error

def test_attendance_no_auth():
    """Test that endpoints require authentication."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "class_id": "10A",
            "division": "A",
            "date": "2024-01-15",
            "subject": "Mathematics",
            "confidence_threshold": "0.80"
        }
    )
    assert response.status_code == 401

def test_attendance_invalid_confidence_threshold(auth_token):
    """Test error handling for invalid confidence threshold."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    # Invalid threshold (> 1.0)
    response = client.post(
        "/api/v1/attendance",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "class_id": "10A",
            "division": "A",
            "date": "2024-01-15",
            "subject": "Mathematics",
            "confidence_threshold": "1.5"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )
    assert response.status_code == 422  # Validation error

def test_enrollment_endpoint_structure(auth_token):
    """Test that enrollment endpoint returns proper JSON structure."""
    with open("test.jpg", "rb") as f:
        image_data = f.read()

    response = client.post(
        "/api/v1/enroll",
        files={"file": ("test.jpg", image_data, "image/jpeg")},
        data={
            "student_id": "TEST001",
            "name": "John Doe",
            "class_name": "10A",
            "division": "A"
        },
        headers={"Authorization": f"Bearer {auth_token}"}
    )

    assert response.status_code in [200, 201]  # Success or created
    data = response.json()

    # Check response structure
    required_fields = ["success", "message"]
    for field in required_fields:
        assert field in data

def test_health_endpoints():
    """Test health check endpoints."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert "Face Attendance API Running" in data["status"]

    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"