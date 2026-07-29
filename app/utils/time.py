from datetime import datetime, timezone
from typing import Optional


def get_current_utc_time() -> datetime:
    """Get current UTC time with timezone info."""
    return datetime.now(timezone.utc)


def format_timestamp(dt: datetime) -> str:
    """Format datetime to ISO 8601 string."""
    return dt.isoformat()


def parse_date(date_str: str) -> Optional[datetime]:
    """Parse date string to datetime object."""
    try:
        return datetime.fromisoformat(date_str)
    except ValueError:
        return None


def get_request_id() -> str:
    """Generate a unique request ID for logging."""
    import uuid
    return str(uuid.uuid4())