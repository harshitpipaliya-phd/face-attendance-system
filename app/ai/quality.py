import cv2
import numpy as np
from typing import Tuple, Optional


def calculate_blur_score(image: np.ndarray) -> float:
    """Calculate blur score using Laplacian variance."""
    if len(image.shape) == 3:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    else:
        gray = image

    # Laplacian variance as blur metric
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return laplacian_var


def check_face_quality(
    face_image: np.ndarray,
    min_size: Tuple[int, int] = (64, 64),
    min_blur_score: float = 100.0
) -> Tuple[bool, str]:
    """
    Check if face image meets quality requirements.

    Args:
        face_image: Cropped face image
        min_size: Minimum (width, height)
        min_blur_score: Minimum blur score

    Returns:
        (is_quality, reason)
    """
    height, width = face_image.shape[:2]

    # Check minimum size
    if width < min_size[0] or height < min_size[1]:
        return False, f"Face too small: {width}x{height}, minimum {min_size[0]}x{min_size[1]}"

    # Check blur
    blur_score = calculate_blur_score(face_image)
    if blur_score < min_blur_score:
        return False, f"Face too blurry: score {blur_score:.2f}, minimum {min_blur_score}"

    return True, "Quality check passed"


def crop_face_from_bbox(
    image: np.ndarray,
    bbox: np.ndarray,
    padding: float = 0.2
) -> Optional[np.ndarray]:
    """
    Crop face from bounding box with padding.

    Args:
        image: Full image
        bbox: Bounding box [x1, y1, x2, y2]
        padding: Padding factor

    Returns:
        Cropped face image or None if invalid
    """
    x1, y1, x2, y2 = bbox.astype(int)

    # Add padding
    width = x2 - x1
    height = y2 - y1
    pad_x = int(width * padding)
    pad_y = int(height * padding)

    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(image.shape[1], x2 + pad_x)
    y2 = min(image.shape[0], y2 + pad_y)

    if x2 <= x1 or y2 <= y1:
        return None

    face_crop = image[y1:y2, x1:x2]

    # Ensure minimum size
    if face_crop.shape[0] < 32 or face_crop.shape[1] < 32:
        return None

    return face_crop


def preprocess_face_for_embedding(face_image: np.ndarray) -> np.ndarray:
    """
    Preprocess face image for embedding generation.

    Args:
        face_image: Cropped face image

    Returns:
        Preprocessed image
    """
    # Convert to RGB if needed
    if len(face_image.shape) == 2:
        face_image = cv2.cvtColor(face_image, cv2.COLOR_GRAY2RGB)
    elif face_image.shape[2] == 4:  # RGBA
        face_image = cv2.cvtColor(face_image, cv2.COLOR_RGBA2RGB)

    # Resize to standard size (InsightFace handles this, but ensure consistency)
    target_size = (112, 112)  # Standard for ArcFace
    face_image = cv2.resize(face_image, target_size, interpolation=cv2.INTER_LINEAR)

    return face_image