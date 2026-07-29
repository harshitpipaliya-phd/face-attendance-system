"""
ERP Client for fetching student data and face embeddings.
Handles ERP API calls, image downloads, and embedding extraction.
Supports multi-image gallery per student for improved matching.
"""
import httpx
import logging
from typing import Dict, List, Optional
import numpy as np

logger = logging.getLogger(__name__)

ERP_BASE_URL = "https://erp.triz.co.in/face_attendance/student_face_attendance"

# Performance caps
MAX_IMAGES_PER_STUDENT = 5
MAX_TOTAL_GALLERY_EMBEDDINGS = 5000


async def fetch_students(
    sub_institute_id: str,
    standard_id: str,
    division_id: str,
    year: str,
    user_profile_name: str = "admin"
) -> list:
    """
    Fetch student data from ERP API.
    
    Args:
        sub_institute_id: Sub-institute ID
        standard_id: Standard/class ID
        year: Academic year
        user_profile_name: ERP username
        
    Returns:
        List of student records from payload["allCapturedImage"]
    """
    params = {
        "type": "API",
        "sub_institute_id": sub_institute_id,
        "user_profile_name": user_profile_name,
        "submit": "1",
        "standard": standard_id,
        "division": division_id,
        "syear": year
    }
    
    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            response = await client.get(ERP_BASE_URL, params=params)
            response.raise_for_status()
            payload = response.json()
            
            # Log top-level keys and allCapturedImage length for debugging
            logger.info(f"[ERP] Response top-level keys: {list(payload.keys())}")
            all_captured = payload.get("allCapturedImage", [])
            logger.info(f"[ERP] allCapturedImage length: {len(all_captured)}")
            
            # Parse ERP response - use ONLY allCapturedImage
            students = all_captured if isinstance(all_captured, list) else []
            if isinstance(students, dict):
                students = [students]
            
            logger.info(f"[ERP] Fetched {len(students)} student records from ERP")
            return students
            
    except httpx.HTTPStatusError as e:
        logger.error(f"[ERP] API HTTP error: {e.response.status_code}")
        raise Exception(f"ERP API error: {e.response.status_code}")
    except httpx.RequestError as e:
        logger.error(f"[ERP] API request error: {str(e)}")
        raise Exception(f"ERP API request failed: {str(e)}")
    except Exception as e:
        logger.error(f"[ERP] Unexpected error fetching ERP data: {str(e)}")
        raise


async def download_student_image(student_id: str, stu_image: str) -> Optional[bytes]:
    """
    Download student image from ERP storage.
    
    Args:
        student_id: Student ID
        stu_image: Image filename from ERP
        
    Returns:
        Image bytes or None if download failed
    """
    image_url = f"https://erp.triz.co.in/storage/capture_photos/{student_id}/{stu_image}"
    
    try:
        async with httpx.AsyncClient(timeout=30.0) as client:
            response = await client.get(image_url, follow_redirects=True)
            response.raise_for_status()
            
            # Check content-type header
            content_type = response.headers.get("content-type", "")
            if not content_type.startswith("image/"):
                logger.warning(f"[ERP] Invalid content-type for {student_id}/{stu_image}: {content_type}")
                return None
            
            return response.content
            
    except Exception as e:
        logger.warning(f"[ERP] Failed to download image for {student_id}: {str(e)}")
        return None


async def fetch_and_process_erp_students(
    sub_institute_id: str,
    standard_id: str,
    division_id: str,
    year: str,
    face_detector,
    user_profile_name: str = "admin"
) -> Dict[str, List[Dict]]:
    """
    Fetch students from ERP and download their images.
    Returns multi-image gallery per student for improved matching.
    
    Args:
        sub_institute_id: Sub-institute ID
        standard_id: Standard/class ID
        year: Academic year
        face_detector: FaceDetector instance
        user_profile_name: ERP username
        
    Returns:
        Dict mapping student_id -> List of {"stu_image": str, "image_bytes": bytes, "created_on": str}
        Preserves ALL images per student (multiple entries for same student_id)
    """
    # Fetch students from ERP using allCapturedImage
    students = await fetch_students(sub_institute_id, standard_id, division_id, year, user_profile_name)
    
    if not students:
        logger.warning("[ERP] No students returned from ERP")
        return {}
    
    # Group images by student_id - preserve duplicates
    student_images_by_id: Dict[str, List[Dict]] = {}
    
    # Detailed counters
    total_records = 0
    unique_students = 0
    missing_id_or_image = 0
    download_ok = 0
    download_fail = 0
    content_type_invalid = 0
    
    for student in students:
        total_records += 1
        
        # Extract student ID with fallback
        student_id_raw = student.get("student_id") or student.get("id")
        if student_id_raw is None:
            missing_id_or_image += 1
            logger.debug(f"[ERP] Skipping record with missing ID: {student}")
            continue
        student_id = str(student_id_raw)
        
        # Extract image filename with fallback
        stu_image = student.get("stu_image") or student.get("stuImage") or ""
        
        if not student_id or not stu_image:
            missing_id_or_image += 1
            logger.debug(f"[ERP] Skipping record for {student_id} with missing image")
            continue
        
        # Extract created_on timestamp for sorting (most recent first)
        created_on = student.get("created_on") or student.get("createdOn") or ""
        
        # Download student image
        image_bytes = await download_student_image(student_id, stu_image)
        
        if image_bytes:
            # Append to list (preserve multiple images per student)
            if student_id not in student_images_by_id:
                student_images_by_id[student_id] = []
                unique_students += 1
            
            student_images_by_id[student_id].append({
                "stu_image": stu_image,
                "image_bytes": image_bytes,
                "created_on": created_on
            })
            download_ok += 1
            logger.debug(f"[ERP] Downloaded image {stu_image} for student {student_id}")
        else:
            download_fail += 1
            logger.debug(f"[ERP] Failed to download image {stu_image} for student {student_id}")
    
    # Apply performance caps
    capped_student_images: Dict[str, List[Dict]] = {}
    total_capped = 0
    
    for student_id, images in student_images_by_id.items():
        # Sort by created_on (most recent first) if available
        sorted_images = sorted(
            images,
            key=lambda x: x.get("created_on", ""),
            reverse=True
        )
        # Take at most MAX_IMAGES_PER_STUDENT
        capped_images = sorted_images[:MAX_IMAGES_PER_STUDENT]
        capped_student_images[student_id] = capped_images
        total_capped += len(capped_images)
    
    # Log final counters
    logger.info(f"[ERP] Processing complete:")
    logger.info(f"[ERP]   total_records={total_records}")
    logger.info(f"[ERP]   unique_students={unique_students}")
    logger.info(f"[ERP]   missing_id_or_image={missing_id_or_image}")
    logger.info(f"[ERP]   download_ok={download_ok}")
    logger.info(f"[ERP]   download_fail={download_fail}")
    logger.info(f"[ERP]   content_type_invalid={content_type_invalid}")
    logger.info(f"[ERP]   images_after_cap={total_capped} (max {MAX_IMAGES_PER_STUDENT} per student)")
    
    return capped_student_images


def get_unique_student_ids(student_images_by_id: Dict[str, List[Dict]]) -> set:
    """
    Extract unique student IDs from the gallery structure.
    
    Args:
        student_images_by_id: Dict mapping student_id -> List of image entries
        
    Returns:
        Set of unique student IDs (for computing absent students)
    """
    return set(student_images_by_id.keys())
