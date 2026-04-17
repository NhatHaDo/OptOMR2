"""
Contour Detection Module - Enhanced for better rectangle detection
"""
import cv2
import numpy as np


def find_rectangles(edges: np.ndarray, min_area: int = 5000) -> list[np.ndarray]:
    """
    Find all 4-corner contours (rectangles) sorted by area descending.
    Returns list of corner arrays.

    Args:
        edges: Edge-detected image
        min_area: Minimum contour area to consider
    """
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rectangles = []

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        peri = cv2.arcLength(cnt, True)
        # Adaptive epsilon for better polygon approximation
        approx = cv2.approxPolyDP(cnt, 0.02 * peri, True)

        if len(approx) == 4:
            # Check if it's approximately rectangular (not too skewed)
            if is_valid_rectangle(approx):
                rectangles.append(approx)

    rectangles = sorted(rectangles, key=cv2.contourArea, reverse=True)
    return rectangles


def is_valid_rectangle(corners: np.ndarray) -> bool:
    """
    Check if the 4 corners form a valid rectangle (not too skewed).
    """
    corners = corners.reshape(4, 2)

    # Calculate angles between adjacent edges
    angles = []
    for i in range(4):
        p1 = corners[i]
        p2 = corners[(i + 1) % 4]
        p3 = corners[(i + 2) % 4]

        v1 = p1 - p2
        v2 = p3 - p2

        cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-8)
        angle = np.arccos(np.clip(cos_angle, -1, 1)) * 180 / np.pi
        angles.append(angle)

    # Check if all angles are between 60 and 120 degrees (approximately rectangular)
    # Allow some tolerance for skewed sheets
    min_angle = min(angles)
    max_angle = max(angles)

    return min_angle > 50 and max_angle < 130


def find_largest_rectangle(edges: np.ndarray, min_area: int = 5000) -> np.ndarray:
    """
    Find the single largest rectangle on the sheet.
    """
    rects = find_rectangles(edges, min_area)
    if rects:
        return rects[0]
    return None


def find_all_mcq_blocks(edges: np.ndarray, min_area: int = 3000) -> list[dict]:
    """
    Find all potential MCQ blocks on the sheet.
    Returns list of dicts with bounding info.
    """
    contours, hierarchy = cv2.findContours(edges, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)

    blocks = []
    for i, cnt in enumerate(contours):
        area = cv2.contourArea(cnt)
        if area < min_area:
            continue

        peri = cv2.arcLength(cnt, True)
        approx = cv2.approxPolyDP(cnt, 0.03 * peri, True)

        if 4 <= len(approx) <= 6:  # Allow some tolerance
            x, y, w, h = cv2.boundingRect(approx)
            aspect = w / h if h > 0 else 0

            # MCQ blocks typically have specific aspect ratios
            # (wider than tall, or roughly square)
            if 0.3 < aspect < 3.5:
                blocks.append({
                    'contour': approx,
                    'area': area,
                    'x': x, 'y': y,
                    'width': w, 'height': h,
                    'center': (x + w // 2, y + h // 2)
                })

    # Sort by area, then by vertical position
    blocks.sort(key=lambda b: (b['area'], b['y']), reverse=True)

    return blocks


def draw_contours(image: np.ndarray, rectangles: list[np.ndarray],
                  color: tuple = (0, 255, 0), thickness: int = 2) -> np.ndarray:
    """Draw detected rectangles on image."""
    out = image.copy()
    cv2.drawContours(out, rectangles, -1, color, thickness)
    return out


def filter_overlapping_rects(rects: list, overlap_thresh: float = 0.5) -> list:
    """
    Filter out overlapping rectangles, keeping the larger one.
    """
    if not rects:
        return []

    filtered = []
    for i, rect in enumerate(rects):
        x1, y1, w1, h1 = cv2.boundingRect(rect)
        keep = True

        for j, other in enumerate(filtered):
            x2, y2, w2, h2 = cv2.boundingRect(other)

            # Check overlap
            xi = max(x1, x2)
            yi = max(y1, y2)
            wi = min(x1 + w1, x2 + w2) - xi
            hi = min(y1 + h1, y2 + h2) - yi

            if wi > 0 and hi > 0:
                intersection = wi * hi
                area1 = w1 * h1
                area2 = w2 * h2
                overlap_ratio = intersection / min(area1, area2)

                if overlap_ratio > overlap_thresh:
                    keep = False
                    break

        if keep:
            filtered.append(rect)

    return filtered
