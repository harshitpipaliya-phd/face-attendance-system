import logging
import os
from datetime import datetime

# Create logs directory if it doesn't exist
os.makedirs("logs", exist_ok=True)

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(f"logs/face_attendance_{datetime.now().strftime('%Y%m%d')}.log"),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)

def log_audit_event(event: str, details: dict = None):
    """Log audit events for security and monitoring."""
    message = f"AUDIT: {event}"
    if details:
        message += f" - {details}"
    logger.info(message)

def log_error(error: str, details: dict = None):
    """Log errors."""
    message = f"ERROR: {error}"
    if details:
        message += f" - {details}"
    logger.error(message)

def log_info(message: str):
    """Log info messages."""
    logger.info(message)