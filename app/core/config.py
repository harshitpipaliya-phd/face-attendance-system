import os
from pydantic_settings import BaseSettings

class Settings(BaseSettings):
    database_url: str = os.getenv("DATABASE_URL", "sqlite:///./attendance.db")
    jwt_secret: str = os.getenv("JWT_SECRET", "your-secret-key")
    jwt_algorithm: str = "HS256"
    jwt_expiration_hours: int = 24
    confidence_threshold: float = float(os.getenv("CONFIDENCE_THRESHOLD", "0.80"))
    debug: bool = os.getenv("DEBUG", "False").lower() in ("true", "1", "yes")

    class Config:
        env_file = ".env"

settings = Settings()