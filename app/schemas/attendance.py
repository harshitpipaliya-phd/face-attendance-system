"""
Simplified attendance schema for the refactored API.
"""
from pydantic import BaseModel
from typing import List, Optional
from datetime import date


class AttendanceRequest(BaseModel):
    """Request model for attendance processing."""
    confidence_threshold: Optional[float] = None  # Will be auto-tuned in service
    standard_id: str
    division_id: str
    sub_institute_id: str
    date_str: str  # yyyy-mm-dd format
    year: str


class AttendanceResponse(BaseModel):
    """Response model for attendance processing."""
    status: int  # 1 for success, 0 for failure
    message: str
    matched_student: List[str]
    unmatchedStudent: List[str]
    debug: Optional[dict] = None  # Only included when settings.DEBUG=True


class DebugResponse(BaseModel):
    """Debug info for matching diagnostics."""
    threshold_used: float
    per_face_best_score: List[float]
    per_face_best_match: List[str]
    quality_skipped_count: int
    total_detected: int
    matched_unique_students: int
    unmatched_faces_count: int


class ErrorResponse(BaseModel):
    """Error response model."""
    status: int = 0
    message: str
    matched_student: List[str] = []
    unmatchedStudent: List[str] = []
