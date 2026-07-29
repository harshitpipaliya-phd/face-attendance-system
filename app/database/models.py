"""
Database models - Only Attendance table kept for SQLite.
"""
from sqlalchemy import Column, Integer, String, DateTime, Float, Date
from datetime import datetime
from .database import Base


class Attendance(Base):
    """Attendance records stored in SQLite."""
    __tablename__ = "attendance"

    id = Column(Integer, primary_key=True, index=True)
    student_id = Column(String, index=True)
    class_id = Column(String, nullable=True)
    division = Column(String, nullable=True)
    subject = Column(String, nullable=True)
    date = Column(Date, index=True)
    status = Column(String)  # PRESENT / UNKNOWN
    confidence = Column(Float)
    created_at = Column(DateTime, default=datetime.utcnow)
