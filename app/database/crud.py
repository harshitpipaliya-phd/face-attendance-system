"""
Database CRUD operations - Only attendance-related functions kept.
"""
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.future import select
from sqlalchemy import and_
from typing import List, Optional
from datetime import date

from .models import Attendance


async def check_existing_attendance(
    db: AsyncSession,
    student_id: str,
    class_id: Optional[str],
    division: Optional[str],
    subject: Optional[str],
    attendance_date: date
) -> Optional[Attendance]:
    """Check if student already has attendance for the date."""
    conditions = [
        Attendance.student_id == student_id,
        Attendance.date == attendance_date
    ]
    if class_id is not None:
        conditions.append(Attendance.class_id == class_id)
    if division is not None:
        conditions.append(Attendance.division == division)
    if subject is not None:
        conditions.append(Attendance.subject == subject)
    
    result = await db.execute(
        select(Attendance).where(and_(*conditions))
    )
    return result.scalars().first()


async def create_attendance(
    db: AsyncSession,
    student_id: str,
    class_id: Optional[str],
    division: Optional[str],
    subject: Optional[str],
    attendance_date: date,
    status: str,
    confidence: float
) -> Attendance:
    """Create a new attendance record."""
    attendance = Attendance(
        student_id=student_id,
        class_id=class_id,
        division=division,
        subject=subject,
        date=attendance_date,
        status=status,
        confidence=confidence
    )
    db.add(attendance)
    await db.commit()
    await db.refresh(attendance)
    return attendance


async def get_attendance_by_date(
    db: AsyncSession,
    attendance_date: date
) -> List[Attendance]:
    """Get all attendance records for a specific date."""
    result = await db.execute(
        select(Attendance).where(Attendance.date == attendance_date)
    )
    return result.scalars().all()


async def get_attendance_by_student(
    db: AsyncSession,
    student_id: str,
    start_date: Optional[date] = None,
    end_date: Optional[date] = None
) -> List[Attendance]:
    """Get attendance records for a student."""
    conditions = [Attendance.student_id == student_id]
    
    if start_date is not None:
        conditions.append(Attendance.date >= start_date)
    if end_date is not None:
        conditions.append(Attendance.date <= end_date)
    
    result = await db.execute(
        select(Attendance).where(and_(*conditions))
    )
    return result.scalars().all()
