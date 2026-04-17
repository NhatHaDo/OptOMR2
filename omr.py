"""
OMR Processing Module - Advanced version with validation rules
"""
import cv2
import numpy as np


def threshold_image(warped_gray: np.ndarray) -> np.ndarray:
    """Apply binary threshold with Otsu's method + cleanup."""
    # Apply blur to reduce noise
    blur = cv2.GaussianBlur(warped_gray, (5, 5), 0)
    
    # Use Otsu's method - automatic optimal threshold
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    # Clean up small noise with morphology
    kernel = np.ones((2, 2), np.uint8)
    cleaned = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, kernel)
    
    return cleaned


def split_boxes(thresh: np.ndarray, num_questions: int, num_choices: int) -> list[list[np.ndarray]]:
    """Split thresholded region into grid of (num_questions x num_choices) cells."""
    h, w = thresh.shape
    cell_h = h // num_questions
    cell_w = w // num_choices

    rows = np.vsplit(thresh[:num_questions * cell_h, :num_choices * cell_w], num_questions)
    boxes = []
    for row in rows:
        cols = np.hsplit(row, num_choices)
        boxes.append(cols)
    return boxes


def analyze_choice_cell(cell: np.ndarray) -> dict:
    """
    Analyze a single choice cell to determine its fill status.
    Returns dict with fill_ratio, has_line_marker, is_crossed
    """
    cell_h, cell_w = cell.shape
    h, w = cell_h, cell_w

    # Remove small border noise
    margin = 2
    inner = cell[margin:h-margin, margin:w-margin]

    pixel_count = cv2.countNonZero(inner)
    total_pixels = inner.size

    # Calculate fill ratio
    fill_ratio = pixel_count / total_pixels if total_pixels > 0 else 0

    # Analyze for line markers (diagonal/horizontal strokes)
    # Use morphological operations to detect lines
    kernel_line = cv2.getStructuringElement(cv2.MORPH_RECT, (int(w*0.3), 1))
    horizontal_lines = cv2.morphologyEx(cell, cv2.MORPH_OPEN, kernel_line)
    h_line_pixels = cv2.countNonZero(horizontal_lines)

    kernel_line_v = cv2.getStructuringElement(cv2.MORPH_RECT, (1, int(h*0.3)))
    vertical_lines = cv2.morphologyEx(cell, cv2.MORPH_OPEN, kernel_line_v)
    v_line_pixels = cv2.countNonZero(vertical_lines)

    # Check for X (cross) pattern
    kernel_diag = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    crossed = cv2.morphologyEx(cell, cv2.MORPH_OPEN, kernel_diag)
    cross_pixels = cv2.countNonZero(crossed)

    has_line_marker = (h_line_pixels > inner.size * 0.1) or (v_line_pixels > inner.size * 0.1)
    is_crossed = cross_pixels > inner.size * 0.05

    return {
        'fill_ratio': fill_ratio,
        'pixel_count': pixel_count,
        'has_line_marker': has_line_marker,
        'is_crossed': is_crossed,
        'h_line_pixels': h_line_pixels,
        'v_line_pixels': v_line_pixels,
        'cross_pixels': cross_pixels
    }


def detect_answers_with_validation(
    boxes: list[list[np.ndarray]],
    threshold_pixels: int = 100,
    fill_ratio_threshold: float = 0.10,
    dual_fill_max_ratio: float = 0.08
) -> tuple[list[int], list[str]]:
    """
    Detect answers with validation rules.

    Returns:
        - detected: list of detected answer indices (-1 for invalid/marked)
        - warnings: list of warning messages per question
    """
    detected = []
    warnings = []

    for q_idx, row in enumerate(boxes):
        analyses = [analyze_choice_cell(cell) for cell in row]
        pixel_counts = [a['pixel_count'] for a in analyses]
        fill_ratios = [a['fill_ratio'] for a in analyses]

        max_count = max(pixel_counts)
        max_ratio = max(fill_ratios)

        # Count filled choices
        filled_indices = [i for i, c in enumerate(pixel_counts) if c >= threshold_pixels]
        filled_count = len(filled_indices)

        # Check for line markers
        has_line_any = any(a['has_line_marker'] or a['is_crossed'] for a in analyses)

        # Validation rules
        if has_line_any:
            # Rule: gạch chéo/đường thẳng -> invalid
            detected.append(-1)
            warnings.append("invalid")
        elif filled_count == 0:
            # No answer
            detected.append(-1)
            warnings.append("skipped")
        elif filled_count == 1:
            # Exactly one filled choice - valid
            detected.append(filled_indices[0])
            warnings.append("ok")
        elif filled_count == 2:
            # Check if both are significant (dual fill = invalid)
            first_ratio = fill_ratios[filled_indices[0]]
            second_ratio = fill_ratios[filled_indices[1]]

            if first_ratio >= dual_fill_max_ratio and second_ratio >= dual_fill_max_ratio:
                # Both are significantly filled -> invalid
                detected.append(-2)  # Special marker for dual-fill
                warnings.append("invalid")
            else:
                # Pick the more filled one
                best = filled_indices[0] if pixel_counts[filled_indices[0]] >= pixel_counts[filled_indices[1]] else filled_indices[1]
                detected.append(best)
                warnings.append("ok")
        else:
            # More than 2 filled = invalid
            detected.append(-1)
            warnings.append("invalid")
        # else:
        #     # Multiple filled but not significantly -> pick the max
        #     best = int(np.argmax(pixel_counts))
        #     detected.append(best)
        #     warnings.append("ok")

    return detected, warnings


def detect_answers_simple(boxes: list[list[np.ndarray]], threshold_pixels: int = 100) -> list[int]:
    """
    Simple detection without validation (backward compatible).
    """
    detected = []
    for row in boxes:
        pixel_counts = [cv2.countNonZero(cell) for cell in row]
        max_count = max(pixel_counts)
        if max_count < threshold_pixels:
            detected.append(-1)
        else:
            detected.append(int(np.argmax(pixel_counts)))
    return detected
