"""
Attendance service with ERP integration.
Fetches student data from ERP, builds multi-image gallery FAISS index, and matches faces from classroom images.
"""
import time
import numpy as np
import logging
from datetime import datetime
from typing import List, Dict, Optional

from sqlalchemy.ext.asyncio import AsyncSession

from app.ai.face_detector import get_face_detector
from app.ai.matcher import get_face_matcher
from app.integrations.erp_client import fetch_and_process_erp_students, get_unique_student_ids
from app.database.crud import check_existing_attendance, create_attendance
from app.schemas.attendance import AttendanceResponse
from app.core.config import settings

logger = logging.getLogger(__name__)

# Performance caps (must match erp_client.py)
MAX_TOTAL_GALLERY_EMBEDDINGS = 5000


async def process_attendance(
    db: AsyncSession,
    image_bytes_list: List[bytes],
    confidence_threshold: Optional[float],
    standard_id: str,
    division_id: str,
    sub_institute_id: str,
    date_str: str,
    year: str
) -> AttendanceResponse:
    """
    Process attendance from classroom images using ERP student data.
    Uses multi-image gallery per student for improved matching.
    """
    request_id = f"att_{int(time.time())}"
    logger.info(f"[{request_id}] Starting attendance processing")

    try:
        face_detector = get_face_detector()

        # ========== STEP 1: Detect faces from classroom images ==========
        logger.info(f"[{request_id}] Step 1: Detecting faces from {len(image_bytes_list)} images")

        classroom_faces: List[Dict] = []
        for i, image_bytes in enumerate(image_bytes_list):
            try:
                faces = face_detector.detect_faces(image_bytes) or []
                classroom_faces.extend(faces)
                logger.debug(f"[{request_id}] Image {i+1}: Detected {len(faces)} faces")
            except Exception as e:
                logger.warning(f"[{request_id}] Image {i+1} failed: {str(e)}")
                continue

        total_detected = len(classroom_faces)
        logger.info(f"[{request_id}] Total faces detected: {total_detected}")

        # ========== STEP 2: Fetch students from ERP and download images (multi-image gallery) ==========
        logger.info(f"[{request_id}] Step 2: Fetching students from ERP (multi-image gallery)")

        student_images_by_id = await fetch_and_process_erp_students(
            sub_institute_id=sub_institute_id,
            standard_id=standard_id,
            division_id=division_id,
            year=year,
            face_detector=face_detector,
            user_profile_name=getattr(settings, "ERP_USER_NAME", "admin")
        )

        if not student_images_by_id:
            return AttendanceResponse(
                status=0,
                message="No students found in ERP",
                matched_student=[],
                unmatchedStudent=[]
            )

        # Full ERP roster (unique students)
        erp_roster_student_ids = get_unique_student_ids(student_images_by_id)
        unique_students = len(erp_roster_student_ids)
        logger.info(f"[{request_id}] ERP roster: {unique_students} unique students")

        # If no faces detected in classroom => everyone absent
        if total_detected == 0:
            return AttendanceResponse(
                status=0,
                message="No faces detected in the uploaded images",
                matched_student=[],
                unmatchedStudent=sorted(list(erp_roster_student_ids))
            )

        # ========== STEP 3: Extract embeddings from student images (gallery per student) ==========
        logger.info(f"[{request_id}] Step 3: Extracting embeddings from multi-image gallery")

        # Gallery: student_id -> list of embeddings (np.ndarray)
        gallery_embeddings: Dict[str, List[np.ndarray]] = {}

        # Counters
        students_with_at_least_1_embedding = 0
        no_face_count = 0
        low_quality_count = 0
        embedding_fail_count = 0
        total_images_processed = 0

        for student_id, images_list in student_images_by_id.items():
            gallery_embeddings[student_id] = []

            for image_entry in images_list:
                image_bytes = image_entry.get("image_bytes")
                if not image_bytes:
                    continue

                total_images_processed += 1

                try:
                    faces = face_detector.detect_faces(image_bytes) or []
                    if not faces:
                        no_face_count += 1
                        continue

                    # pick best face by largest bbox area if bbox exists else first
                    best_face = faces[0]
                    best_area = -1

                    for f in faces:
                        bbox = f.get("bbox")
                        if bbox and len(bbox) == 4:
                            area = float((bbox[2] - bbox[0]) * (bbox[3] - bbox[1]))
                            if area > best_area:
                                best_area = area
                                best_face = f

                    if not best_face.get("is_quality", True):
                        low_quality_count += 1
                        continue

                    emb = best_face.get("embedding")
                    if emb is None:
                        embedding_fail_count += 1
                        continue

                    embedding = np.asarray(emb, dtype=np.float32).reshape(-1)  # 1D
                    if embedding.size == 0:
                        embedding_fail_count += 1
                        continue

                    # DO NOT normalize here; matcher will normalize for index/query.
                    gallery_embeddings[student_id].append(embedding)

                except Exception as e:
                    embedding_fail_count += 1
                    logger.warning(f"[{request_id}] Failed embedding for {student_id}: {str(e)}")
                    continue

            if len(gallery_embeddings[student_id]) > 0:
                students_with_at_least_1_embedding += 1

        total_gallery_embeddings = sum(len(v) for v in gallery_embeddings.values())

        logger.info(
            f"[{request_id}] Embedding stage: images_processed={total_images_processed}, "
            f"students_with_embeddings={students_with_at_least_1_embedding}/{unique_students}, "
            f"total_gallery_embeddings={total_gallery_embeddings}, "
            f"no_face={no_face_count}, low_quality={low_quality_count}, fail={embedding_fail_count}"
        )

        if total_gallery_embeddings == 0:
            return AttendanceResponse(
                status=0,
                message=f"Could not extract embeddings from any ERP student images. ERP roster={unique_students}.",
                matched_student=[],
                unmatchedStudent=sorted(list(erp_roster_student_ids))
            )

        # ========== Flatten gallery for FAISS ==========
        flat_embeddings: List[np.ndarray] = []
        flat_keys: List[str] = []
        key_to_student_id: Dict[str, str] = {}

        for student_id, embeddings in gallery_embeddings.items():
            for idx, emb in enumerate(embeddings):
                flat_key = f"{student_id}#{idx}"
                flat_embeddings.append(emb)
                flat_keys.append(flat_key)
                key_to_student_id[flat_key] = str(student_id)

                if len(flat_embeddings) >= MAX_TOTAL_GALLERY_EMBEDDINGS:
                    break
            if len(flat_embeddings) >= MAX_TOTAL_GALLERY_EMBEDDINGS:
                break

        logger.info(f"[{request_id}] Built gallery with {len(flat_embeddings)} flattened embeddings")

        # ========== STEP 4: Build FAISS index from flattened gallery ==========
        logger.info(f"[{request_id}] Step 4: Building FAISS index from gallery")

        matcher = get_face_matcher()
        matcher.build_index_from_flat_embeddings(flat_embeddings, flat_keys, dimension=512)

        # Safety log after building index
        logger.info(
            f"[{request_id}] Index built: flat_keys_len={len(flat_keys)}, "
            f"flat_embeddings_len={len(flat_embeddings)}, matcher_ntotal={matcher.index.ntotal if matcher.index else 0}"
        )

        # ========== STEP 5: Match classroom faces against gallery ==========
        logger.info(f"[{request_id}] Step 5: Matching {total_detected} faces against gallery")

        # Threshold default + clamp
        if confidence_threshold is None or float(confidence_threshold) <= 0:
            confidence_threshold = 0.60
        confidence_threshold = float(max(0.35, min(0.90, float(confidence_threshold))))
        logger.info(f"[{request_id}] Using threshold: {confidence_threshold:.2f}")

        matched_students: Dict[str, float] = {}  # student_id -> best confidence

        quality_skipped = 0
        per_face_best_scores: List[float] = []
        per_face_best_matches: List[str] = []

        for face_index, face in enumerate(classroom_faces):
            face_is_quality = face.get("is_quality", True)

            if not face_is_quality:
                quality_skipped += 1
                logger.info(
                    f"[{request_id}] Face {face_index}: is_quality={face_is_quality}, "
                    f"skipped_quality=True, best_match=None, best_score=0.0000, threshold={confidence_threshold:.2f}"
                )
                per_face_best_scores.append(0.0)
                per_face_best_matches.append("")
                continue

            emb = face.get("embedding")
            if emb is None:
                logger.info(
                    f"[{request_id}] Face {face_index}: embedding missing, best_match=None, best_score=0.0000, threshold={confidence_threshold:.2f}"
                )
                per_face_best_scores.append(0.0)
                per_face_best_matches.append("")
                continue

            query_embedding = np.asarray(emb, dtype=np.float32).reshape(-1)  # 1D

            best_flat_key, best_score = matcher.find_best_match(
                query_embedding,
                threshold=confidence_threshold
            )

            if best_flat_key:
                best_match = key_to_student_id.get(best_flat_key)
            else:
                best_match = None

            logger.info(
                f"[{request_id}] Face {face_index}: is_quality={face_is_quality}, "
                f"best_match={best_match or 'None'}, best_score={best_score:.4f}, threshold={confidence_threshold:.2f}"
            )

            per_face_best_scores.append(best_score if best_match else 0.0)
            per_face_best_matches.append(best_match or "")

            if best_match and best_score >= confidence_threshold:
                prev = matched_students.get(best_match)
                if prev is None or best_score > prev:
                    matched_students[best_match] = float(best_score)

        unmatched_faces_count = sum(1 for m in per_face_best_matches if m == "")
        logger.info(
            f"[{request_id}] Matching summary: total_detected={total_detected}, "
            f"quality_skipped={quality_skipped}, matched_unique_students={len(matched_students)}, "
            f"unmatched_faces_count={unmatched_faces_count}"
        )

        # ========== STEP 6: Save attendance ==========
        attendance_date = datetime.strptime(date_str, "%Y-%m-%d").date()

        saved_count = 0
        for student_id, confidence in matched_students.items():
            try:
                existing = await check_existing_attendance(
                    db, student_id, standard_id, division_id, None, attendance_date
                )
                if not existing:
                    await create_attendance(
                        db=db,
                        student_id=student_id,
                        class_id=standard_id,
                        division=division_id,
                        subject=None,
                        attendance_date=attendance_date,
                        status="PRESENT",
                        confidence=confidence
                    )
                    saved_count += 1
            except Exception as e:
                logger.error(f"[{request_id}] Failed to save attendance for {student_id}: {str(e)}")

        await db.commit()

        # ========== STEP 7: Response: matched + absent ==========
        matched_ids = set(map(str, matched_students.keys()))
        absent_ids = sorted(list(set(map(str, erp_roster_student_ids)) - matched_ids))

        logger.info(f"[{request_id}] roster={unique_students} matched={len(matched_ids)} absent={len(absent_ids)}")

        message = f"Processed {total_detected} faces. Matched {len(matched_ids)} students. Saved {saved_count} attendance records."
        logger.info(f"[{request_id}] Completed: {message}")

        response_data = {
            "status": 1,
            "message": message,
            "matched_student": sorted(list(matched_ids)),
            "unmatchedStudent": absent_ids
        }

        # Debug block only if DEBUG enabled (safe)
        if getattr(settings, "DEBUG", False):
            response_data["debug"] = {
                "threshold_used": confidence_threshold,
                "per_face_best_score": per_face_best_scores,
                "per_face_best_match": per_face_best_matches,
                "quality_skipped_count": quality_skipped,
                "total_detected": total_detected,
                "matched_unique_students": len(matched_students),
                "unmatched_faces_count": unmatched_faces_count,
                "gallery_stats": {
                    "unique_students": unique_students,
                    "students_with_embeddings": students_with_at_least_1_embedding,
                    "total_gallery_embeddings": total_gallery_embeddings,
                    "no_face_count": no_face_count,
                    "low_quality_count": low_quality_count,
                    "embedding_fail_count": embedding_fail_count
                }
            }

        return AttendanceResponse(**response_data)

    except Exception as e:
        await db.rollback()
        logger.error(f"[{request_id}] Error: {str(e)}", exc_info=True)

        return AttendanceResponse(
            status=0,
            message=f"Error processing attendance: {str(e)}",
            matched_student=[],
            unmatchedStudent=[]
        )