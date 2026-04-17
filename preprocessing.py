"""
Preprocessing Module - Enhanced edge detection
"""
import cv2
import numpy as np


def preprocess(image: np.ndarray, blur_size: int = 5, canny_low: int = 50, canny_high: int = 150) -> tuple[np.ndarray, np.ndarray]:
    """
    Convert image to grayscale, apply blur, then detect edges.
    Returns (gray, edges)

    Args:
        image: Input color image
        blur_size: Size of Gaussian blur kernel (must be odd)
        canny_low: Lower threshold for Canny edge detector (higher = fewer edges)
        canny_high: Upper threshold for Canny edge detector
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply CLAHE for better contrast in varying lighting
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray = clahe.apply(gray)

    # Apply moderate blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (blur_size, blur_size), 1)

    # Edge detection with higher thresholds to reduce noise
    edges = cv2.Canny(blurred, canny_low, canny_high)

    # Dilate edges to connect broken edges
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
    edges = cv2.dilate(edges, kernel, iterations=1)

    return gray, edges


def enhance_image_for_omr(image: np.ndarray) -> np.ndarray:
    """
    Apply image enhancement specifically for OMR scanning.
    Returns an enhanced grayscale image.
    """
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Apply adaptive histogram equalization
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    enhanced = clahe.apply(gray)

    # Normalize to improve contrast
    enhanced = cv2.normalize(enhanced, None, 0, 255, cv2.NORM_MINMAX)

    return enhanced


def remove_shadows(image: np.ndarray) -> np.ndarray:
    """
    Attempt to remove shadows from the image using gradient-based approach.
    """
    rgb = image.copy()

    # Convert to float
    rgb = rgb.astype(np.float32) / 255.0

    # Estimate illumination
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (50, 50))
    illumination = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, kernel)

    # Remove illumination
    corrected = rgb / (illumination + 1e-8)
    corrected = np.clip(corrected * 255, 0, 255).astype(np.uint8)

    return corrected


def detect_document_boundaries(gray: np.ndarray) -> tuple[tuple, tuple]:
    """
    Detect the main document boundaries using Hough lines.
    Returns ((top-left, top-right, bottom-left, bottom-right), angle)
    """
    # Edge detection
    edges = cv2.Canny(gray, 50, 150)

    # Hough line detection
    lines = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=100,
                            minLineLength=100, maxLineGap=10)

    if lines is None or len(lines) < 4:
        return None, 0

    # Find vertical and horizontal lines
    vertical_lines = []
    horizontal_lines = []

    for line in lines:
        x1, y1, x2, y2 = line[0]
        angle = np.abs(np.arctan2(y2 - y1, x2 - x1) * 180 / np.pi)

        if angle > 80:  # Near vertical
            vertical_lines.append((x1 + x2) // 2)
        elif angle < 10:  # Near horizontal
            horizontal_lines.append((y1 + y2) // 2)

    if not vertical_lines or not horizontal_lines:
        return None, 0

    # Get boundaries
    left = min(vertical_lines)
    right = max(vertical_lines)
    top = min(horizontal_lines)
    bottom = max(horizontal_lines)

    return (left, top, right, bottom), 0
