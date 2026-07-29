from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy import text
import os
import shutil
from app.core.config import settings


async def reset_database(db: AsyncSession) -> None:
    """
    Completely reset the database by deleting all data.
    For SQLite: temporarily disable foreign keys, delete in correct order.
    Also removes unknown_faces directory.
    """
    # For SQLite, disable foreign keys temporarily
    if "sqlite" in settings.database_url:
        await db.execute(text("PRAGMA foreign_keys = OFF;"))

    # Delete in order to respect foreign keys
    # Attendance -> FaceEmbedding -> Student
    await db.execute(text("DELETE FROM attendance;"))
    await db.execute(text("DELETE FROM face_embeddings;"))
    await db.execute(text("DELETE FROM students;"))

    # Re-enable foreign keys
    if "sqlite" in settings.database_url:
        await db.execute(text("PRAGMA foreign_keys = ON;"))

    # Commit the changes
    await db.commit()

    # Remove unknown_faces directory if exists
    unknown_faces_dir = "unknown_faces"
    if os.path.exists(unknown_faces_dir):
        shutil.rmtree(unknown_faces_dir)