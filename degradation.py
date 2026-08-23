"""
degradation.py

Heuristic physical-condition assessment for a cropped license-plate image.

This does NOT use a trained model — it's a set of classical CV heuristics
(blur, contrast/fading, rust/corrosion color, occlusion, OCR-confidence-based
readability) combined into a single 0-100 score and a category label. Treat
the score as a rough triage signal, not a precise measurement — the
thresholds below are reasonable starting points, not calibrated against your
actual dataset. If you have (or later collect) plates labeled by condition,
you should tune the weights/thresholds in `assess_condition` against that
ground truth rather than trusting the defaults as-is.

Public entry point: assess_condition(crop, ocr_results=None) -> dict
    Matches what app.py already expects:
        condition["category"]  -> one of "Good", "Slightly Degraded",
                                   "Moderately Degraded", "Severely Degraded",
                                   "Unassessable"
        condition["score"]     -> float 0-100 (100 = best condition)
"""
import cv2
import numpy as np

# ---- Tunable thresholds -----------------------------------------------
# Blur: variance of Laplacian. Lower = blurrier. These bounds were picked to
# give a 0-100 ramp over a "typical sharp crop" to "typical blurry crop"
# range for small plate crops (40-200px tall) — check against real examples
# and adjust if your camera/dataset trends sharper or blurrier overall.
BLUR_VAR_LOW = 15.0    # at/below this -> blur subscore near 0
BLUR_VAR_HIGH = 250.0  # at/above this -> blur subscore near 100

# Fading/contrast: standard deviation of grayscale intensity. A faded/washed
# out plate has low contrast (pixels clustered near one value).
CONTRAST_LOW = 15.0
CONTRAST_HIGH = 70.0

# Rust/corrosion: fraction of pixels in a rust-like HSV range (orange/brown).
# Above this fraction, treat the plate as heavily corroded.
RUST_FRACTION_CAP = 0.35  # fraction at/above which rust subscore bottoms out

# Occlusion: fraction of the crop's area NOT covered by any OCR-detected
# text box, used as a rough proxy for something blocking/obscuring the
# plate. Only meaningful when ocr_results is provided.
OCCLUSION_UNCOVERED_CAP = 0.85

# Minimum crop size (px) below which we consider it too small to assess.
MIN_ASSESSABLE_DIM = 12

# Category score cutoffs (score is 0-100, 100 = best)
CATEGORY_CUTOFFS = [
    (85, "Good"),
    (65, "Slightly Degraded"),
    (40, "Moderately Degraded"),
    (0, "Severely Degraded"),
]

# Relative weights for the four subscores (must sum to 1.0)
WEIGHTS = {
    "blur": 0.30,
    "contrast": 0.20,
    "rust": 0.20,
    "readability": 0.30,
}


def _clamp(value, lo=0.0, hi=100.0):
    return max(lo, min(hi, value))


def _rescale(value, low, high):
    """Linearly map value from [low, high] -> [0, 100], clamped."""
    if high <= low:
        return 100.0
    return _clamp(100.0 * (value - low) / (high - low))


def _blur_subscore(gray):
    """Higher variance of Laplacian = sharper = higher score."""
    lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    return _rescale(lap_var, BLUR_VAR_LOW, BLUR_VAR_HIGH), lap_var


def _contrast_subscore(gray):
    """Higher intensity std = more contrast = less 'faded' = higher score."""
    std = float(gray.std())
    return _rescale(std, CONTRAST_LOW, CONTRAST_HIGH), std


def _rust_subscore(bgr):
    """
    Lower fraction of rust/brown/orange-colored pixels = higher score.
    This is a coarse HSV color-range heuristic, not a corrosion classifier —
    it will also fire on e.g. genuinely orange/brown plates or warm lighting,
    so treat it as a weak signal to combine with the others, not ground
    truth on its own.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # Rust/brown/orange band in OpenCV HSV (H: 0-179)
    lower = np.array([5, 60, 30])
    upper = np.array([25, 255, 200])
    mask = cv2.inRange(hsv, lower, upper)
    rust_fraction = float(np.count_nonzero(mask)) / mask.size
    score = _rescale(RUST_FRACTION_CAP - rust_fraction, 0.0, RUST_FRACTION_CAP)
    return score, rust_fraction


def _readability_subscore(ocr_results):
    """
    Uses OCR confidence (and coverage, as an occlusion proxy) when available.
    Returns (score, detail_dict).

    IMPORTANT: ocr_results=None means "OCR was never attempted" (caller didn't pass
    anything) -> we return None so the caller redistributes this weight to the other
    subscores rather than guessing. But ocr_results=[] means "OCR WAS attempted and
    found nothing readable" -> that's real evidence of poor readability, not an
    absence of information, so it must score low (0) rather than being silently
    dropped/redistributed like the None case. Previously both cases were treated the
    same way (`if not ocr_results`), which let genuinely unreadable plates skip the
    readability penalty entirely and score "Good" based on blur/contrast/rust alone.
    """
    if ocr_results is None:
        return None

    confidences = [float(r[2]) for r in ocr_results if len(r) > 2]
    if not confidences:
        # OCR ran but read nothing at all -> worst possible readability, not "unknown".
        return 0.0, {"avg_ocr_confidence": 0.0, "num_detections": 0}

    avg_conf = sum(confidences) / len(confidences)
    conf_score = _clamp(avg_conf * 100.0)
    return conf_score, {"avg_ocr_confidence": avg_conf, "num_detections": len(confidences)}


def assess_condition(crop, ocr_results=None):
    """
    Assess the physical condition of a plate crop (BGR numpy array, as
    produced by cv2 / the app's `img[y1:y2, x1:x2]` slicing).

    ocr_results: optional raw easyocr.readtext() output
        (list of (box, text, confidence)), used to estimate text
        readability. If omitted, readability is dropped from the score and
        its weight is redistributed across the remaining subscores.

    Returns a dict:
        {
            "category": str,          # see CATEGORY_CUTOFFS
            "score": float,           # 0-100, 100 = best condition
            "subscores": {            # each 0-100, for debugging/tuning
                "blur": float,
                "contrast": float,
                "rust": float,
                "readability": float or None,
            },
            "detail": {...}           # raw measurements behind each subscore
        }
    """
    if crop is None or crop.size == 0 or min(crop.shape[:2]) < MIN_ASSESSABLE_DIM:
        return {
            "category": "Unassessable",
            "score": 0.0,
            "subscores": {"blur": None, "contrast": None, "rust": None, "readability": None},
            "detail": {"reason": "crop too small or empty"},
        }

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)

    blur_score, lap_var = _blur_subscore(gray)
    contrast_score, intensity_std = _contrast_subscore(gray)
    rust_score, rust_fraction = _rust_subscore(crop)
    readability = _readability_subscore(ocr_results)

    weights = dict(WEIGHTS)
    subscores = {"blur": blur_score, "contrast": contrast_score, "rust": rust_score}
    detail = {
        "laplacian_variance": lap_var,
        "intensity_std": intensity_std,
        "rust_pixel_fraction": rust_fraction,
    }

    if readability is None:
        # No OCR info given — redistribute its weight proportionally over
        # the other three so they still sum to 1.0.
        subscores["readability"] = None
        leftover = weights.pop("readability")
        total_remaining = sum(weights.values())
        weights = {k: v + leftover * (v / total_remaining) for k, v in weights.items()}
    else:
        readability_score, readability_detail = readability
        subscores["readability"] = readability_score
        detail.update(readability_detail)

    total = sum(weights[k] * subscores[k] for k in weights)
    total = _clamp(total)

    category = "Severely Degraded"
    for cutoff, name in CATEGORY_CUTOFFS:
        if total >= cutoff:
            category = name
            break

    return {
        "category": category,
        "score": total,
        "subscores": subscores,
        "detail": detail,
    }
