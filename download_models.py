#!/usr/bin/env python3
"""
Script to download InsightFace models before starting the application.
Run this once to ensure models are available.
"""

from insightface.app import FaceAnalysis
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def download_antelopev2():
    """Download and prepare antelopev2 model."""
    try:
        logger.info("Downloading antelopev2 model...")
        app = FaceAnalysis(name="antelopev2")
        app.prepare(ctx_id=-1, det_size=(1024, 1024))
        logger.info("Model downloaded and prepared successfully!")
        return True
    except Exception as e:
        logger.error(f"Failed to download model: {e}")
        return False

if __name__ == "__main__":
    success = download_antelopev2()
    if success:
        print("Model download completed. You can now run the FastAPI app.")
    else:
        print("Model download failed. Check the logs above.")