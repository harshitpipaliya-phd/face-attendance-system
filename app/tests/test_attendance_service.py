import pytest
from unittest.mock import Mock, patch, AsyncMock
from datetime import date
from app.services.attendance_service import mark_attendance
from app.schemas.attendance import AttendanceRequest
from app.database.models import Student, FaceEmbedding

@pytest.fixture
def mock_db():
    return AsyncMock()

@pytest.fixture
def sample_request():
    return AttendanceRequest(
        class_id="10A",
        division="A",
        date=date(2023, 10, 1),
        subject="Math",
        confidence_threshold=0.80
    )

@pytest.mark.asyncio
@patch('app.services.attendance_service.detect_faces')
@patch('app.database.crud.get_students_by_class_division')
async def test_no_faces_detected(mock_get_students, mock_detect_faces, sample_request, mock_db):
    mock_detect_faces.return_value = []
    response = await mark_attendance(mock_db, b'', sample_request)
    assert response.success == False
    assert response.summary.total_faces_detected == 0
    assert response.summary.total_matched == 0
    assert response.summary.total_unknown == 0

@pytest.mark.asyncio
@patch('app.services.attendance_service.detect_faces')
@patch('app.database.crud.get_students_by_class_division')
async def test_no_enrolled_students(mock_get_students, mock_detect_faces, sample_request, mock_db):
    mock_detect_faces.return_value = [Mock(embedding=[0.1]*512)]
    mock_get_students.return_value = []
    response = await mark_attendance(mock_db, b'', sample_request)
    assert response.success == False
    assert "No students enrolled" in response.message

@pytest.mark.asyncio
@patch('app.services.attendance_service.detect_faces')
@patch('app.database.crud.get_face_embeddings_by_students')
@patch('app.database.crud.get_students_by_class_division')
@patch('app.database.crud.check_existing_attendance')
@patch('app.database.crud.create_attendance')
@patch('app.ai.matcher.get_face_matcher')
async def test_face_matching_above_threshold(mock_get_matcher, mock_create_attendance, mock_check_existing, mock_get_students, mock_get_embeddings, mock_detect_faces, sample_request, mock_db):
    mock_detect_faces.return_value = [{'embedding': [0.1]*512, 'is_quality': True}]

    # Mock student
    mock_student = Mock()
    mock_student.student_id = "S001"
    mock_student.name = "John Doe"
    mock_get_students.return_value = [mock_student]

    # Mock embedding
    mock_embedding = Mock()
    mock_embedding.id = 1
    mock_embedding.student_id = "S001"
    mock_embedding.embedding = "[0.1]*512"
    mock_get_embeddings.return_value = [mock_embedding]

    # Mock matcher
    mock_matcher = Mock()
    mock_matcher.search_similar.return_value = [("S001", 1, 0.85)]
    mock_get_matcher.return_value = mock_matcher

    # Mock no existing attendance
    mock_check_existing.return_value = None

    response = await mark_attendance(mock_db, b'', sample_request)

    assert response.summary.total_matched == 1
    assert response.summary.total_unknown == 0
    assert response.summary.attendance_marked == 1
    assert response.attendance[0].status == "PRESENT"

@pytest.mark.asyncio
@patch('app.services.attendance_service.detect_faces')
@patch('app.database.crud.get_face_embeddings_by_students')
@patch('app.database.crud.get_students_by_class_division')
@patch('app.database.crud.check_existing_attendance')
@patch('app.ai.matcher.get_face_matcher')
async def test_face_matching_below_threshold(mock_get_matcher, mock_check_existing, mock_get_students, mock_get_embeddings, mock_detect_faces, sample_request, mock_db):
    mock_detect_faces.return_value = [{'embedding': [0.1]*512, 'is_quality': True}]

    mock_student = Mock()
    mock_student.student_id = "S001"
    mock_student.name = "John Doe"
    mock_get_students.return_value = [mock_student]

    mock_embedding = Mock()
    mock_embedding.id = 1
    mock_embedding.student_id = "S001"
    mock_embedding.embedding = "[0.1]*512"
    mock_get_embeddings.return_value = [mock_embedding]

    mock_matcher = Mock()
    mock_matcher.search_similar.return_value = [("S001", 1, 0.70)]  # Below threshold
    mock_get_matcher.return_value = mock_matcher

    mock_check_existing.return_value = None

    response = await mark_attendance(mock_db, b'', sample_request)

    assert response.summary.total_matched == 1
    assert response.attendance[0].status == "UNCONFIRMED"

@pytest.mark.asyncio
@patch('app.services.attendance_service.detect_faces')
@patch('app.database.crud.get_face_embeddings_by_students')
@patch('app.database.crud.get_students_by_class_division')
@patch('app.database.crud.check_existing_attendance')
@patch('app.ai.matcher.get_face_matcher')
async def test_duplicate_prevention(mock_get_matcher, mock_check_existing, mock_get_students, mock_get_embeddings, mock_detect_faces, sample_request, mock_db):
    # Two faces, same student
    mock_detect_faces.return_value = [
        {'embedding': [0.1]*512, 'is_quality': True},
        {'embedding': [0.1]*512, 'is_quality': True}
    ]

    mock_student = Mock()
    mock_student.student_id = "S001"
    mock_student.name = "John Doe"
    mock_get_students.return_value = [mock_student]

    mock_embedding = Mock()
    mock_embedding.id = 1
    mock_embedding.student_id = "S001"
    mock_embedding.embedding = "[0.1]*512"
    mock_get_embeddings.return_value = [mock_embedding]

    mock_matcher = Mock()
    mock_matcher.search_similar.return_value = [("S001", 1, 0.85)]
    mock_get_matcher.return_value = mock_matcher

    mock_check_existing.return_value = None

    response = await mark_attendance(mock_db, b'', sample_request)

    assert response.summary.total_faces_detected == 2
    assert response.summary.attendance_marked == 1  # Only one marked
    assert any(d.status == "DUPLICATE" for d in response.attendance)

@pytest.mark.asyncio
@patch('app.services.attendance_service.detect_faces')
@patch('app.database.crud.get_face_embeddings_by_students')
@patch('app.database.crud.get_students_by_class_division')
@patch('app.database.crud.check_existing_attendance')
@patch('app.ai.matcher.get_face_matcher')
async def test_already_marked_prevention(mock_get_matcher, mock_check_existing, mock_get_students, mock_get_embeddings, mock_detect_faces, sample_request, mock_db):
    mock_detect_faces.return_value = [{'embedding': [0.1]*512, 'is_quality': True}]

    mock_student = Mock()
    mock_student.student_id = "S001"
    mock_student.name = "John Doe"
    mock_get_students.return_value = [mock_student]

    mock_embedding = Mock()
    mock_embedding.id = 1
    mock_embedding.student_id = "S001"
    mock_embedding.embedding = "[0.1]*512"
    mock_get_embeddings.return_value = [mock_embedding]

    mock_matcher = Mock()
    mock_matcher.search_similar.return_value = [("S001", 1, 0.85)]
    mock_get_matcher.return_value = mock_matcher

    # Mock existing attendance
    mock_existing = Mock()
    mock_check_existing.return_value = mock_existing

    response = await mark_attendance(mock_db, b'', sample_request)

    assert response.summary.attendance_marked == 0
    assert response.attendance[0].status == "ALREADY_MARKED"