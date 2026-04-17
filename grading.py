"""
Grading Module - Enhanced with validation rules
"""
import cv2
import numpy as np


CHOICE_LABELS = ["A", "B", "C", "D"]


def grade(detected: list[int], correct: list[int], warnings: list[str] = None) -> dict:
    """
    Compare detected answers vs correct answers.
    Returns score dict with per-question breakdown and validation.
    """
    if warnings is None:
        warnings = ["ok"] * len(detected)

    results = []
    num_correct = 0

    for i, (det, ans, warn) in enumerate(zip(detected, correct, warnings)):
        # Handle special invalid markers
        if det == -2:
            # Dual-filled (tô 2 đáp án) -> marked as wrong
            status = "invalid_dual"
        elif det == -1:
            if warn == "invalid":
                status = "invalid_marker"
            elif warn == "skipped":
                status = "skipped"
            else:
                status = "skipped"
        elif det == ans:
            status = "correct"
            num_correct += 1
        else:
            status = "wrong"

        results.append({
            "question": i + 1,
            "detected": CHOICE_LABELS[det] if det >= 0 else "—",
            "correct": CHOICE_LABELS[ans],
            "status": status,
            "warning": warn if warn != "ok" else None
        })

    total = len(correct)
    # Count only valid questions for scoring
    valid_questions = total
    return {
        "score": num_correct,
        "total": total,
        "valid_total": valid_questions,
        "percentage": round(num_correct / total * 100, 1) if total > 0 else 0,
        "results": results,
    }


def grade_with_sections(section_results: dict, section_names: list[str]) -> dict:
    """
    Grade multiple sections at once.
    """
    total_score = 0
    total_questions = 0
    all_results = {}

    for section, result in section_results.items():
        total_score += result.get("score", 0)
        total_questions += result.get("total", 0)
        all_results[section] = {
            "score": result.get("score", 0),
            "total": result.get("total", 0),
            "percentage": result.get("percentage", 0),
            "results": result.get("results", []),
            "section_label": result.get("section_label", section),
            "warnings": result.get("warnings", [])
        }

    overall_pct = round(total_score / total_questions * 100, 1) if total_questions > 0 else 0

    return {
        "overall_score": total_score,
        "overall_total": total_questions,
        "overall_percentage": overall_pct,
        "sections": all_results,
        "section_order": section_names
    }


def draw_results(
    warped_color: np.ndarray,
    boxes: list[list[np.ndarray]],
    detected: list[int],
    correct: list[int],
    warnings: list[str],
    num_questions: int,
    num_choices: int
) -> np.ndarray:
    """
    Draw colored markers on annotated image:
      - Green for correct
      - Red for wrong
      - Yellow for invalid (dual-fill, crossed)
      - Orange for skipped
    """
    h, w = warped_color.shape[:2]
    cell_h = h // num_questions
    cell_w = w // num_choices
    annotated = warped_color.copy()

    for q_idx, (det, ans, warn) in enumerate(zip(detected, correct, warnings)):
        if det == -1:
            color = (100, 150, 255)  # Orange for skipped
        elif det == -2:
            color = (0, 255, 255)  # Yellow for invalid
        elif det == ans:
            color = (0, 200, 50)  # Green
        else:
            color = (0, 50, 220)  # Red

        # Draw circle at detected answer position
        cx = int(det * cell_w + cell_w / 2) if det >= 0 else int(cell_w * 2)
        cy = int(q_idx * cell_h + cell_h / 2)
        radius = min(cell_w, cell_h) // 2 - 4
        cv2.circle(annotated, (cx, cy), radius, color, 3)

        # If invalid, draw X mark
        if det == -2 or warn == "invalid":
            x1 = int((det if det >= 0 else 0) * cell_w + 10)
            y1 = cy - 10
            x2 = int((det if det >= 0 else 0) * cell_w + cell_w - 10)
            y2 = cy + 10
            cv2.line(annotated, (x1, y1), (x2, y2), (0, 0, 255), 2)
            cv2.line(annotated, (x1, y2), (x2, y1), (0, 0, 255), 2)

    return annotated


def overlay_score(image: np.ndarray, score: int, total: int, section_name: str = "") -> np.ndarray:
    """
    Write score text onto the final output image.
    """
    out = image.copy()
    text = f"{section_name}: {score}/{total} ({round(score/total*100)}%)" if section_name else f"Score: {score}/{total}"
    cv2.putText(out, text, (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 200), 2, cv2.LINE_AA)
    return out
