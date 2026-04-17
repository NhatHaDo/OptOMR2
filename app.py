"""
OMR Grading System — FastAPI Backend (v2.2)
============================================
Enhanced with:
- Smart layout detection for VJU 2026 sheets
- 4 main MCQ blocks detection
- Section mapping based on row labels
"""

import io
import json
import base64
import cv2
import numpy as np
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, UploadFile, Form, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from preprocessing import preprocess
from contour_detection import find_rectangles, find_all_mcq_blocks
from perspective import warp_perspective, unwarp_overlay
from omr import threshold_image, split_boxes, detect_answers_with_validation, detect_answers_simple
from grading import grade, grade_with_sections, draw_results, overlay_score

app = FastAPI(title="OMR Grading API", version="2.2.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Config for VJU 2026 phiếu thi ─────────────────────────────────────────────
# Layout: Main MCQ blocks stacked vertically
SECTION_CONFIG = {
    "toan":   {"num_questions": 15, "warp_w": 400, "warp_h": 780, "label": "Toán (Bắt buộc)"},
    "ptbv":   {"num_questions": 5,  "warp_w": 400, "warp_h": 280, "label": "PTBV (Tự chọn)"},
    "hoa":    {"num_questions": 10, "warp_w": 400, "warp_h": 520, "label": "Hóa học"},
    "sinh":   {"num_questions": 10, "warp_w": 400, "warp_h": 520, "label": "Sinh học"},
    "vatly":  {"num_questions": 10, "warp_w": 400, "warp_h": 520, "label": "Vật lý"},
    "cnnn":   {"num_questions": 10, "warp_w": 400, "warp_h": 520, "label": "CNNN"},
}

SECTION_ORDER = ["toan", "ptbv", "hoa", "sinh", "vatly", "cnnn"]


def encode_image(img: np.ndarray) -> str:
    """Encode numpy image to base64 PNG string."""
    _, buf = cv2.imencode(".png", img)
    return base64.b64encode(buf).decode("utf-8")


def decode_upload(file_bytes: bytes) -> np.ndarray:
    """Decode uploaded image bytes to numpy array."""
    arr = np.frombuffer(file_bytes, np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="Cannot decode image. Use JPG or PNG.")
    return img


def detect_mcq_layout(image: np.ndarray) -> dict:
    """
    Detect the layout of MCQ blocks on the VJU 2026 sheet.
    Returns dict with detected regions and their positions.
    """
    gray, edges = preprocess(image)
    h, w = image.shape[:2]

    # Find all rectangular contours
    rects = find_rectangles(edges, min_area=5000)

    if not rects:
        # Try with smaller area threshold
        rects = find_rectangles(edges, min_area=3000)

    mcq_blocks = []

    for rect in rects:
        x, y, bw, bh = cv2.boundingRect(rect)

        # Filter: MCQ blocks should be wide and have reasonable aspect ratio
        aspect = bw / bh if bh > 0 else 0

        # Skip header/info areas - MCQ blocks are typically in lower portion
        # and have specific dimensions
        if y < h * 0.2:  # Skip if in top 20% (likely header)
            continue

        if 0.4 < aspect < 4.0 and bw > 200 and bh > 100:
            # This looks like an MCQ block
            mcq_blocks.append({
                'corners': rect,
                'x': x, 'y': y,
                'width': bw, 'height': bh,
                'area': bw * bh,
                'center_y': y + bh // 2
            })

    # Sort by vertical position (top to bottom)
    mcq_blocks.sort(key=lambda b: b['center_y'])

    return {
        'blocks': mcq_blocks,
        'total_blocks': len(mcq_blocks),
        'image_height': h,
        'image_width': w
    }


def match_blocks_to_sections(blocks: list, section_configs: dict) -> list:
    """
    Match detected MCQ blocks to section configurations based on
    expected heights and positions.
    """
    if len(blocks) < len(section_configs):
        # Not enough blocks detected
        return []

    # Calculate expected positions
    matched = []
    remaining_blocks = blocks.copy()

    for section, config in section_configs.items():
        expected_h = config['warp_h']

        # Find best matching block
        best_idx = None
        best_score = float('inf')

        for i, block in enumerate(remaining_blocks):
            # Score based on height match
            h_diff = abs(block['height'] - expected_h)
            # Small bonus for vertical position alignment
            pos_score = abs(i - len(matched)) * 50

            score = h_diff + pos_score

            if score < best_score:
                best_score = score
                best_idx = i

        if best_idx is not None:
            matched.append({
                'section': section,
                'config': config,
                'block': remaining_blocks[best_idx],
                'match_score': best_score
            })
            remaining_blocks.pop(best_idx)

    return matched


def run_omr_on_block(
    image: np.ndarray,
    block: dict,
    correct_answers: list[int],
    section: str,
    validate: bool = True
) -> dict:
    """Process a single MCQ block."""
    cfg = SECTION_CONFIG.get(section, {"num_questions": 10, "warp_w": 400, "warp_h": 520, "label": section})
    nq = cfg["num_questions"]
    ww = cfg["warp_w"]
    wh = cfg["warp_h"]

    # Get corners and warp
    corners = block['corners']

    try:
        warped_color, M = warp_perspective(image, corners, width=ww, height=wh)
    except Exception as e:
        # Fallback: crop and resize
        x, y, w, h = block['x'], block['y'], block['width'], block['height']
        cropped = image[y:y+h, x:x+w]
        warped_color = cv2.resize(cropped, (ww, wh))
        M = None

    warped_gray = cv2.cvtColor(warped_color, cv2.COLOR_BGR2GRAY)

    # Threshold and split
    thresh = threshold_image(warped_gray)
    boxes = split_boxes(thresh, nq, 4)

    # Detect answers
    if validate:
        detected, warnings = detect_answers_with_validation(boxes, threshold_pixels=100)
    else:
        detected = detect_answers_simple(boxes, threshold_pixels=100)
        warnings = ["ok"] * nq

    # Grade
    ans = (correct_answers[:nq] + [0] * nq)[:nq]
    result = grade(detected, ans, warnings)

    # Draw annotations
    annotated_warp = draw_results(warped_color, boxes, detected, ans, warnings, nq, 4)

    # Add score overlay
    final = overlay_score(annotated_warp, result["score"], result["total"], cfg["label"])

    return {
        **result,
        "section": section,
        "section_label": cfg["label"],
        "images": {
            "warped":     encode_image(warped_color),
            "binary":     encode_image(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)),
            "annotated":  encode_image(final),
        }
    }


def run_full_grading(image: np.ndarray, correct_answers: dict, validate: bool = True) -> dict:
    """
    Auto-detect all MCQ blocks and grade all sections.
    """
    # Detect layout
    layout = detect_mcq_layout(image)
    blocks = layout['blocks']

    if len(blocks) < 3:
        raise HTTPException(
            status_code=422,
            detail=f"Chỉ phát hiện {len(blocks)} vùng MCQ. Cần ít nhất 3 vùng. "
                   f"Hãy đảm bảo ảnh rõ ràng, đủ sáng và thẳng."
        )

    # Match blocks to sections
    matched = match_blocks_to_sections(blocks, SECTION_CONFIG)

    if len(matched) < 3:
        raise HTTPException(
            status_code=422,
            detail=f"Chỉ khớp được {len(matched)} vùng với cấu hình. "
                   f"Hãy kiểm tra cấu trúc phiếu thi."
        )

    # Grade each matched section
    section_results = {}

    for match in matched:
        section = match['section']
        block = match['block']
        config = match['config']

        answers = correct_answers.get(section, [0] * config['num_questions'])

        try:
            result = run_omr_on_block(image, block, answers, section, validate)
            section_results[section] = {
                "score": result["score"],
                "total": result["total"],
                "percentage": result["percentage"],
                "results": result["results"],
                "section_label": result["section_label"],
                "images": result["images"],
                "block_bounds": {
                    "x": block['x'], "y": block['y'],
                    "w": block['width'], "h": block['height']
                }
            }
        except Exception as e:
            section_results[section] = {
                "score": 0,
                "total": config['num_questions'],
                "percentage": 0,
                "results": [],
                "section_label": config['label'],
                "error": str(e)
            }

    # Calculate overall score
    overall = grade_with_sections(section_results, SECTION_ORDER)

    return {
        **overall,
        "blocks_detected": len(blocks),
        "sections_matched": len(matched),
        "layout_info": {
            "image_height": layout['image_height'],
            "image_width": layout['image_width'],
            "block_positions": [
                {"section": m['section'], "y": m['block']['y'], "h": m['block']['height']}
                for m in matched
            ]
        }
    }


def run_single_section(image: np.ndarray, correct_answers: list, section: str, validate: bool) -> dict:
    """
    Grade a single specified section.
    """
    cfg = SECTION_CONFIG.get(section, SECTION_CONFIG["toan"])
    nq = cfg["num_questions"]
    ww = cfg["warp_w"]
    wh = cfg["warp_h"]

    gray, edges = preprocess(image)
    rects = find_rectangles(edges, min_area=3000)

    if not rects:
        rects = find_rectangles(edges, min_area=1500)

    if not rects:
        raise HTTPException(status_code=422,
                           detail="Không phát hiện được vùng MCQ. Kiểm tra ảnh.")

    # Use first/best rectangle
    rect = rects[0]

    warped_color, M = warp_perspective(image, rect, width=ww, height=wh)
    warped_gray = cv2.cvtColor(warped_color, cv2.COLOR_BGR2GRAY)

    thresh = threshold_image(warped_gray)
    boxes = split_boxes(thresh, nq, 4)

    if validate:
        detected, warnings = detect_answers_with_validation(boxes, threshold_pixels=100)
    else:
        detected = detect_answers_simple(boxes, threshold_pixels=100)
        warnings = ["ok"] * nq

    ans = (correct_answers[:nq] + [0] * nq)[:nq]
    result = grade(detected, ans, warnings)

    annotated_warp = draw_results(warped_color, boxes, detected, ans, warnings, nq, 4)

    # Unwarp overlay
    orig_h, orig_w = image.shape[:2]
    overlay = unwarp_overlay(annotated_warp, M, (orig_h, orig_w))
    final = cv2.addWeighted(image, 0.7, overlay, 0.3, 0)
    final = overlay_score(final, result["score"], result["total"], cfg["label"])

    return {
        **result,
        "section": section,
        "section_label": cfg["label"],
        "images": {
            "edges":      encode_image(cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)),
            "warped":     encode_image(warped_color),
            "binary":     encode_image(cv2.cvtColor(thresh, cv2.COLOR_GRAY2BGR)),
            "annotated":  encode_image(final),
        }
    }


# ── API Routes ───────────────────────────────────────────────────────────────

@app.get("/", response_class=HTMLResponse)
async def index():
    html_path = Path(__file__).parent.parent / "frontend" / "templates" / "index.html"
    if html_path.exists():
        return html_path.read_text(encoding="utf-8")
    return "<h2>OMR API running. POST to /grade to grade a sheet.</h2>"


@app.post("/grade")
async def grade_sheet(
    file: UploadFile = File(...),
    correct_answers: str = Form(...),
    section: str = Form("toan"),
    validate: bool = Form(True),
):
    """
    Grade a single section.

    - **file**: JPG/PNG image
    - **correct_answers**: JSON array [0,1,2,3,...]
    - **section**: toan / ptbv / hoa / sinh
    - **validate**: Enable validation rules
    """
    file_bytes = await file.read()
    image = decode_upload(file_bytes)

    try:
        answers = json.loads(correct_answers)
        if isinstance(answers, dict):
            answers = answers.get(section, [])
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid correct_answers JSON")

    result = run_single_section(image, answers, section, validate)
    return JSONResponse(content=result)


@app.post("/grade/full")
async def grade_full_sheet(
    file: UploadFile = File(...),
    correct_answers: str = Form(...),
    validate: bool = Form(True),
):
    """
    Auto-detect and grade ALL sections.

    Returns combined results with overall score.
    """
    file_bytes = await file.read()
    image = decode_upload(file_bytes)

    try:
        answers_data = json.loads(correct_answers)
        if not isinstance(answers_data, dict):
            raise HTTPException(status_code=400,
                               detail="correct_answers must be JSON object")
    except HTTPException:
        raise
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid correct_answers JSON")

    result = run_full_grading(image, answers_data, validate)
    return JSONResponse(content=result)


@app.post("/grade/detect")
async def detect_layout(file: UploadFile = File(...)):
    """
    Detect MCQ layout on the sheet without grading.
    Returns detected blocks information.
    """
    file_bytes = await file.read()
    image = decode_upload(file_bytes)

    layout = detect_mcq_layout(image)
    return JSONResponse(content=layout)


@app.post("/grade/batch")
async def grade_batch(
    files: list[UploadFile] = File(...),
    correct_answers: str = Form(...),
    section: str = Form("toan"),
    validate: bool = Form(True),
):
    """Grade multiple sheets for one section."""
    try:
        answers = json.loads(correct_answers)
        if isinstance(answers, dict):
            answers = answers.get(section, [])
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid correct_answers JSON")

    results = []
    for f in files:
        file_bytes = await f.read()
        image = decode_upload(file_bytes)
        try:
            r = run_single_section(image, answers, section, validate)
            r["filename"] = f.filename
            results.append(r)
        except HTTPException as e:
            results.append({"filename": f.filename, "error": e.detail})

    return JSONResponse(content={"batch_results": results})


@app.get("/sections")
async def list_sections():
    """List all section configurations."""
    return {"sections": SECTION_CONFIG, "order": SECTION_ORDER}


@app.get("/health")
async def health():
    return {"status": "ok", "version": "2.2.0"}
