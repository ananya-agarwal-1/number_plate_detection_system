"""
Gradio demo app: upload an image, see detected number plates, their OCR-read text, and a
condition/degradation assessment (blur, fading, rust, occlusion, readability).

Usage:
    python app.py --weights models/plate_detector/weights/best.pt
"""
import argparse
import os
import sys
import cv2
import gradio as gr
from ultralytics import YOLO

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "scripts"))
from degradation import assess_condition
from plate_reader import read_plate_detailed, run_plate_ocr, enhance_for_ocr

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(PROJECT_ROOT, "models", "plate_detector", "weights", "best.pt")

parser = argparse.ArgumentParser()
parser.add_argument("--weights", type=str, default=DEFAULT_WEIGHTS,
                     help="Path to trained .pt weights")
parser.add_argument("--conf", type=float, default=0.25)
args = parser.parse_args()
model = YOLO(args.weights)
_reader = None

CATEGORY_COLORS = {
    "Good": (0, 255, 0),
    "Slightly Degraded": (0, 200, 255),
    "Moderately Degraded": (0, 140, 255),
    "Severely Degraded": (0, 0, 255),
    "Unassessable": (128, 128, 128),
}


def get_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


# Words that legitimately appear printed on a plate but are NOT part of the plate's
# identifying number (state/country names, "VALID", month abbreviations on registration
# stickers, etc). Filtered out before joining OCR text so they don't get glued onto the
# actual plate ID.
_NON_PLATE_WORDS = {
    "CALIFORNIA", "VALID", "REGISTRATION", "USA",
    "JAN", "FEB", "MAR", "APR", "MAY", "JUN", "JUL", "AUG", "SEP", "SEPT", "OCT", "NOV", "DEC",
}


def _box_height(ocr_box):
    """ocr_box is a 4-point quad [[x,y], ...] as returned by EasyOCR's readtext()."""
    ys = [p[1] for p in ocr_box]
    return max(ys) - min(ys)


def _plate_text_from_ocr(ocr_raw):
    """
    Turn EasyOCR's raw readtext() output into a single best-guess plate string, plus the
    average confidence of only the regions actually used for that string.

    A plate crop often contains more than just the identifying number: state/country
    names, "VALID" text, and small month/year registration stickers frequently get
    picked up by OCR in the same pass. Naively joining every detected text region
    (even in correct left-to-right order) glues all of that onto the actual plate ID
    and produces garbage like "JUN TM CALIFORNIA ORNIA 04" instead of "TM1273".

    To avoid that: drop known non-plate words, then drop any remaining region whose
    text height is much smaller than the tallest detected region (the actual plate
    number is reliably the largest text on the plate — corner stickers and state
    names are consistently smaller) — then sort what's left left-to-right and join.

    Returns (text, avg_confidence). avg_confidence is computed ONLY over the regions kept
    in `text`, not all raw detections — so a downstream caller using this confidence (e.g.
    the character-detail feature) reflects the same evidence the displayed text is based on.
    """
    candidates = [r for r in ocr_raw if r[2] > 0.3 and r[1].strip().upper() not in _NON_PLATE_WORDS]
    if not candidates:
        return "", 0.0

    max_height = max(_box_height(r[0]) for r in candidates)
    if max_height <= 0:
        return "", 0.0

    main_candidates = [r for r in candidates if _box_height(r[0]) >= 0.6 * max_height]
    if not main_candidates:
        return "", 0.0
    sorted_candidates = sorted(main_candidates, key=lambda r: r[0][0][0])
    text = " ".join(r[1] for r in sorted_candidates).strip().upper()
    avg_conf = sum(r[2] for r in sorted_candidates) / len(sorted_candidates)
    return text, avg_conf


def detect(image, do_ocr, do_assess, do_guess_chars):
    img = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    results = model.predict(img, conf=args.conf, verbose=False)[0]

    print("\n--- YOLO DETECTIONS ---")
    for box in results.boxes:
        print(
            "Confidence:", float(box.conf[0]),
            "Class:", int(box.cls[0]),
            "Box:", box.xyxy[0].tolist()
        )
    print("-----------------------\n")

    plate_summaries = []

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        score = float(box.conf[0])
        label = f"{score:.2f}"
        color = (0, 255, 0)

        crop = img[max(0, y1):y2, max(0, x1):x2]
        text, ocr_raw, avg_conf = "", None, 0.0
        if (do_ocr or do_assess or do_guess_chars) and crop.size > 0:
            # Run OCR ONCE here via the shared run_plate_ocr (upscaled + contrast-enhanced,
            # picks whichever of raw/enhanced scored higher confidence — see plate_reader.py)
            # and reuse this single result for the plate-text display, the degradation
            # readability signal, AND the character-detail feature below. Previously each of
            # those ran its own separate OCR pass with different settings and could return
            # different, contradictory text for the same plate.
            ocr_raw = run_plate_ocr(get_reader(), crop)
            text, avg_conf = _plate_text_from_ocr(ocr_raw)
            if do_ocr and text:
                label = f"{text} ({score:.2f})"

        char_detail = None
        if do_guess_chars and crop.size > 0:
            char_detail = read_plate_detailed(crop, get_reader(),
                                               precomputed=(text, avg_conf) if text else None)
            if char_detail["best_guess"]:
                label = f"{char_detail['display']} ({score:.2f})"

        condition = None
        if do_assess and crop.size > 0:
            condition = assess_condition(crop, ocr_results=ocr_raw)
            label += f" [{condition['category']} {condition['score']:.0f}]"
            color = CATEGORY_COLORS.get(condition["category"], (0, 255, 0))

        display_text = text if do_ocr else ""
        summary_line = f"Plate: '{display_text}'" if display_text else "Plate (text unread)"
        if condition:
            summary_line += f" — {condition['category']} ({condition['score']:.0f}/100)"
        if char_detail:
            if char_detail["character_detail_available"]:
                summary_line += f"\n  Character-level read: {char_detail['display']}"
                if char_detail["num_uncertain"]:
                    summary_line += (f" ({char_detail['num_uncertain']} uncertain character(s) "
                                     f"— bracketed [x/y/z] shows possible alternatives)")
            elif char_detail["note"]:
                summary_line += f"\n  {char_detail['note']}"
        plate_summaries.append(summary_line)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 2)

    out_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    summary = f"{len(results.boxes)} plate(s) detected\n" + "\n".join(plate_summaries)
    return out_img, summary


demo = gr.Interface(
    fn=detect,
    inputs=[
        gr.Image(type="numpy", label="Upload car image"),
        gr.Checkbox(label="Read plate text (OCR)", value=True),
        gr.Checkbox(label="Assess plate condition (degradation score)", value=True),
        gr.Checkbox(label="Guess damaged characters (best-effort, see notes)", value=False),
    ],
    outputs=[gr.Image(type="numpy", label="Detections"),
             gr.Textbox(label="Result")],
    title="Number Plate Detection & Condition Assessment",
    description="Upload an image of a vehicle to detect the license plate, read its text, "
                "and score its physical condition (blur, fading, rust/corrosion, occlusion, "
                "and text readability). Box color reflects condition: green=Good, "
                "yellow=Slightly Degraded, orange=Moderately Degraded, red=Severely Degraded.",
)

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0")
