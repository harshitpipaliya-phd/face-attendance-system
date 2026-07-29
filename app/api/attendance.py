"""
Attendance API - Single endpoint for processing face attendance.
"""
from fastapi import APIRouter, UploadFile, File, Form, HTTPException, Depends
from sqlalchemy.ext.asyncio import AsyncSession
from typing import List
import logging
import os

from app.database.database import get_db
from app.services.attendance_service import process_attendance
from app.schemas.attendance import AttendanceResponse, AttendanceRequest

router = APIRouter()
logger = logging.getLogger(__name__)

# Allowed image extensions
ALLOWED_EXTENSIONS = {'.jpg', '.jpeg', '.png'}


def validate_image_format(filename: str) -> bool:
    """Check if file has allowed image extension."""
    ext = os.path.splitext(filename)[1].lower()
    return ext in ALLOWED_EXTENSIONS


@router.post(
    "/attendance",
    response_model=AttendanceResponse,
    summary="Process classroom images and mark attendance using ERP data",
    description="""
    Process 1-5 classroom images to detect faces and match against students from ERP.
    
    **Processing Flow:**
    1. Receive classroom images
    2. Fetch student data from ERP API
    3. Download student images and extract embeddings
    4. Build FAISS index for fast matching
    5. Detect faces in classroom images
    6. Match faces using cosine similarity
    7. Save attendance to database
    
    **Response Format:**
    - status: 1 for success, 0 for failure
    - matched_student: List of matched student IDs (present)
    - unmatchedStudent: List of unmatched student IDs (absent from ERP roster)
    """
)
async def attendance(
    files: List[UploadFile] = File(..., description="Upload 1 to 5 classroom images"),
    confidence_threshold: float = Form(0.65, description="Match threshold (0.0 to 1.0)"),
    standard_id: str = Form(..., description="Standard/class ID"),
    division_id: str = Form(..., description="Division ID"),
    sub_institute_id: str = Form(..., description="Sub-institute ID"),
    date_str: str = Form(..., description="Date in yyyy-mm-dd format"),
    year: str = Form(..., description="Academic year"),
    db: AsyncSession = Depends(get_db)
):
    """Process attendance from classroom images."""
    
    # Validate file count
    if not (1 <= len(files) <= 5):
        raise HTTPException(
            status_code=400,
            detail="Upload 1 to 5 images"
        )
    
    # Validate image formats
    for file in files:
        if not validate_image_format(file.filename or ""):
            raise HTTPException(
                status_code=400,
                detail=f"Invalid image format: {file.filename}. Use JPG or PNG."
            )
    
    # Validate confidence threshold
    if not (0.0 <= confidence_threshold <= 1.0):
        raise HTTPException(
            status_code=400,
            detail="Confidence threshold must be between 0.0 and 1.0"
        )
    
    # Validate date format
    try:
        from datetime import datetime
        datetime.strptime(date_str, "%Y-%m-%d")
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Invalid date format. Use yyyy-mm-dd"
        )
    
    # Read images
    image_bytes_list = []
    for file in files:
        try:
            content = await file.read()
            if not content:
                raise HTTPException(
                    status_code=400,
                    detail=f"Empty file: {file.filename}"
                )
            image_bytes_list.append(content)
        except Exception as e:
            raise HTTPException(
                status_code=400,
                detail=f"Failed to read {file.filename}: {str(e)}"
            )
    
    logger.info(f"Received {len(image_bytes_list)} images for attendance processing")
    
    # Process attendance
    result = await process_attendance(
        db=db,
        image_bytes_list=image_bytes_list,
        confidence_threshold=confidence_threshold,
        standard_id=standard_id,
        division_id=division_id,
        sub_institute_id=sub_institute_id,
        date_str=date_str,
        year=year
    )
    
    return result
