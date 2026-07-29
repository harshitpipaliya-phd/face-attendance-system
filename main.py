"""
Main FastAPI application - Single attendance API endpoint.
"""
from fastapi import FastAPI
from contextlib import asynccontextmanager
import logging

from app.database.database import engine
from app.database.models import Base
from app.api.attendance import router as attendance_router

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan handler."""
    # Startup
    logger.info("Starting Face Recognition Attendance System")
    
    # Create database tables
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
    
    logger.info("Face Attendance System initialized successfully")
    
    yield
    
    # Shutdown
    logger.info("Shutting down Face Recognition Attendance System")


app = FastAPI(
    title="Face Recognition Attendance System",
    description="Single API for face attendance processing using ERP integration",
    version="3.0.0",
    lifespan=lifespan
)

# Include only attendance router
app.include_router(attendance_router, prefix="/api/v1", tags=["attendance"])


@app.get("/", tags=["health"])
async def health_check():
    """Health check endpoint."""
    return {
        "status": "Face Attendance API Running",
        "version": "3.0.0",
        "endpoint": "/api/v1/attendance"
    }


@app.get("/health", tags=["health"])
async def detailed_health_check():
    """Detailed health check."""
    return {
        "status": "healthy",
        "database": "connected",
        "api": "ready"
    }


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
