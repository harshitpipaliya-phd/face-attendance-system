#!/usr/bin/env python3
"""
Test script to verify enrollment and attendance integration
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from app.database.database import SessionLocal, engine
from app.database.models import Base
from app.services.enrollment_service import enroll_student
from app.services.attendance_service import mark_attendance
from app.utils.image_utils import read_image_bytes
from fastapi import UploadFile
import asyncio

def test_enrollment_and_attendance():
    """Test the complete enrollment to attendance workflow"""

    # Create database tables
    Base.metadata.create_all(bind=engine)

    # Create database session
    db = SessionLocal()

    try:
        print("Testing Enrollment and Attendance Integration")
        print("=" * 50)

        # Test 1: Enroll a student
        print("\n1. Testing Student Enrollment...")

        # Read test image
        with open("test.jpg", "rb") as f:
            image_bytes = f.read()

        result = enroll_student(
            db=db,
            student_id="TEST001",
            name="John Doe",
            class_name="10A",
            division="A",
            image_bytes=image_bytes
        )

        print(f"Enrollment result: {result}")

        if not result["success"]:
            print("Enrollment failed!")
            return False

        print("Student enrolled successfully!")

        # Test 2: Mark attendance with the same image
        print("\n2. Testing Attendance Marking...")

        from app.schemas.attendance import AttendanceRequest
        from datetime import date

        request = AttendanceRequest(
            class_id="10A",
            division="A",
            date=date.today(),
            subject="Math",
            confidence_threshold=0.80
        )

        attendance_result = mark_attendance(
            db=db,
            image_bytes=image_bytes,
            request=request
        )

        print(f"Attendance result: {attendance_result}")

        if attendance_result.success and attendance_result.attendance_marked > 0:
            print("Attendance marked successfully!")
            return True
        else:
            print("Attendance marking failed!")
            return False

    except Exception as e:
        print(f"Test failed with error: {e}")
        return False
    finally:
        db.close()

if __name__ == "__main__":
    success = test_enrollment_and_attendance()
    if success:
        print("\nAll tests passed! Enrollment and attendance integration works correctly.")
    else:
        print("\nTests failed!")
        sys.exit(1)