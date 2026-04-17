import cv2
import numpy as np


def reorder_points(points: np.ndarray) -> np.ndarray:
    """
    Reorder 4 points to: [top-left, top-right, bottom-left, bottom-right].
    """
    points = points.reshape((4, 2))
    reordered = np.zeros((4, 2), dtype=np.float32)

    s = points.sum(axis=1)
    reordered[0] = points[np.argmin(s)]   # top-left
    reordered[3] = points[np.argmax(s)]   # bottom-right

    diff = np.diff(points, axis=1)
    reordered[1] = points[np.argmin(diff)]  # top-right
    reordered[2] = points[np.argmax(diff)]  # bottom-left

    return reordered


def warp_perspective(image: np.ndarray, corners: np.ndarray,
                     width: int = 700, height: int = 900) -> np.ndarray:
    """
    Apply bird's-eye perspective transform to the detected region.
    """
    src = reorder_points(corners).astype(np.float32)
    dst = np.float32([[0, 0], [width, 0], [0, height], [width, height]])
    M = cv2.getPerspectiveTransform(src, dst)
    warped = cv2.warpPerspective(image, M, (width, height))
    return warped, M


def unwarp_overlay(overlay: np.ndarray, M: np.ndarray,
                   shape: tuple[int, int]) -> np.ndarray:
    """
    Warp the annotated overlay back to original image perspective.
    """
    M_inv = np.linalg.inv(M)
    return cv2.warpPerspective(overlay, M_inv, (shape[1], shape[0]))
