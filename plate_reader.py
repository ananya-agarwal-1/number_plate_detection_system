"""
Character-level plate reading with damage-aware guessing.

Goes beyond whole-plate OCR: segments the plate into individual characters, scores how
*complete/visible* each character actually is (fully formed vs. partially cut off/faded/
obscured), and for characters that are incomplete or low-confidence, offers a short list of
visually similar alternatives (e.g. a damaged '6' where only the top curve survives could
plausibly be '6', '8', '0', or '9' — those all share that stroke).

Honest scope: this is NOT a trained character classifier that reasons about pixel shapes from
scratch. It combines (1) OCR's own best guess for each character crop, and (2) a curated table
of characters that commonly get confused with each other by both OCR engines and humans, applied
only when a character looks incomplete/uncertain. It will not correctly guess a genuinely novel
partial shape it hasn't been told is confusable — for that, a real trained classifier on labeled
partial-character data would be needed. Treat this as a best-effort assistant, not a certainty.
"""
import cv2
import numpy as np

# Characters commonly confused with each other (by OCR engines and by eye), grouped by shared
# visual structure. Used to generate alternatives ONLY for characters flagged as
# incomplete/uncertain — a clean, fully-visible character is reported as-is with no guessing.
CONFUSABLE_GROUPS = {
    "0": ["0", "O", "8", "D", "6", "9"],
    "O": ["O", "0", "D", "Q"],
    "1": ["1", "I", "7", "L"],
    "2": ["2", "Z"],
    "3": ["3", "8", "B"],
    "5": ["5", "S", "6"],
    "6": ["6", "0", "8", "9", "G"],
    "7": ["7", "1", "T"],
    "8": ["8", "0", "6", "9", "B", "3"],
    "9": ["9", "0", "6", "8", "g", "q"],
    "B": ["B", "8", "3"],
    "D": ["D", "0", "O"],
    "G": ["G", "6", "C"],
    "I": ["I", "1", "L"],
    "L": ["L", "1", "I"],
    "Q": ["Q", "0", "O"],
    "S": ["S", "5", "8"],
    "T": ["T", "7", "1"],
    "Z": ["Z", "2"],
}

# Minimum completeness/confidence below which we treat a character as "uncertain" and attach
# alternatives instead of reporting it as a confident single answer.
COMPLETENESS_UNCERTAIN_THRESHOLD = 65.0
CONFIDENCE_UNCERTAIN_THRESHOLD = 0.55


def enhance_for_ocr(crop_bgr, upscale=3):
    """
    Preprocess a plate crop before feeding it to OCR, specifically targeting the two things
    that make real-world plate crops hard: they're small (often 40-90px tall straight out of
    the detector) and low-contrast (sun-faded paint, or chrome-embossed plates where the
    "text" is a subtle shading/shadow difference rather than strong ink-on-background
    contrast that OCR models are mostly trained on).

    1. Upscale (cubic interpolation) - gives the OCR model enough pixels per character to
       work with; OCR models expect roughly word/character-scale input, not a 6px-tall digit.
    2. CLAHE (Contrast Limited Adaptive Histogram Equalization) on the L (lightness) channel
       in LAB color space - boosts LOCAL contrast within small neighborhoods without blowing
       out regions that are already bright (which is what a naive global equalization would
       do, and would actually make sun-glare/reflective plates worse, not better).

    This is preprocessing, not a trained model - it can only make detail that's faintly
    present in the pixels easier for OCR to pick up. It won't invent detail that was lost
    entirely (e.g. a digit worn completely flat and repainted the same color as the plate).

    Only ever use this for OCR input. Never for degradation.py's assess_condition(), which
    measures the plate's genuine physical condition - feeding it an enhanced image would make
    an actually-degraded plate score artificially better than it really is.
    """
    up = cv2.resize(crop_bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
    l_enhanced = clahe.apply(l_channel)
    lab_enhanced = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(lab_enhanced, cv2.COLOR_LAB2BGR)


def run_plate_ocr(reader, crop_bgr, upscale=3, allowlist=None):
    """
    Canonical whole-crop OCR pass — the SINGLE source of truth meant to be used by every
    feature that needs plate text (app.py's main OCR display, the character-detail feature,
    infer.py). Previously each feature ran its own independent OCR pass with different upscale
    factors and allowlists, which could — and did — produce two different, contradictory
    readings for the same plate shown side by side in the UI. Routing everything through this
    one function fixes that: same input in, same detections out, every time.

    Accuracy improvement versus a single naive readtext() call: runs OCR on both the raw
    (upscaled-only) crop and the contrast-enhanced version (see enhance_for_ocr), and keeps
    whichever pass produced higher-confidence detections. This roughly doubles OCR time per
    plate — a deliberate speed-for-accuracy tradeoff, since the enhanced pass is frequently the
    only one that finds anything at all on faded or embossed plates, while occasionally the
    raw pass does better on already-high-contrast plates where CLAHE adds noise.

    Returns raw EasyOCR readtext() output: a list of (box, text, confidence) tuples, in the
    UPSCALED coordinate space. Callers doing their own box-height filtering should compare
    boxes against each other (not against absolute pixel sizes from elsewhere), since both
    passes use the same upscale factor.
    """
    def _avg_conf(results):
        return float(np.mean([r[2] for r in results])) if results else 0.0

    up = cv2.resize(crop_bgr, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    raw_results = reader.readtext(up, allowlist=allowlist)

    enhanced_up = enhance_for_ocr(crop_bgr, upscale=upscale)
    enhanced_results = reader.readtext(enhanced_up, allowlist=allowlist)

    return enhanced_results if _avg_conf(enhanced_results) > _avg_conf(raw_results) else raw_results


def segment_characters(crop_bgr, upscale=4):
    """
    Splits a plate crop into individual character sub-images via connected-component analysis.
    Real plate crops from a detector are usually tiny (40-80px tall), far too small to segment
    reliably at native resolution, so this upscales first.

    Uses adaptive (local) thresholding rather than a single global threshold — real plate photos
    often have uneven lighting/vignetting across the crop, which a global Otsu threshold handles
    poorly (verified: it produced zero usable components on several real test crops that adaptive
    thresholding segmented correctly).

    Returns a list of dicts, left-to-right, each with the character's own image crop and its
    bounding box in the (upscaled) coordinate space. May return an empty list if the crop is too
    degraded to segment at all — callers should handle that case rather than assume characters
    are always found.
    """
    gray = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2GRAY) if crop_bgr.ndim == 3 else crop_bgr
    gray_up = cv2.resize(gray, None, fx=upscale, fy=upscale, interpolation=cv2.INTER_CUBIC)
    gray_up = cv2.GaussianBlur(gray_up, (3, 3), 0)
    h_up, w_up = gray_up.shape

    block_size = max(11, (min(h_up, w_up) // 4) | 1)  # must be odd
    thresh = cv2.adaptiveThreshold(gray_up, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY_INV, block_size, 10)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(thresh)

    candidates = []
    for i in range(1, n_labels):
        x, y, w, h, area = stats[i]
        # Filter out noise specks and non-character-shaped blobs (too short/wide, too small)
        if h < h_up * 0.25 or h > h_up * 0.98:
            continue
        if w > w_up * 0.35 or area < 15:
            continue
        candidates.append({"bbox": (x, y, w, h), "area": area})

    candidates.sort(key=lambda c: c["bbox"][0])  # left to right

    chars = []
    for c in candidates:
        x, y, w, h = c["bbox"]
        pad = max(2, int(0.1 * h))
        y0, y1 = max(0, y - pad), min(h_up, y + h + pad)
        x0, x1 = max(0, x - pad), min(w_up, x + w + pad)
        char_img = gray_up[y0:y1, x0:x1]
        chars.append({"bbox": (x0, y0, x1 - x0, y1 - y0), "image": char_img,
                      "full_crop_shape": (h_up, w_up)})
    return chars


def character_completeness(char_entry):
    """
    Scores 0-100 how "complete"/undamaged a single segmented character looks:
      - Does its bounding box touch the top/bottom of the full plate crop? (suggests the
        character is cut off by cropping or a physical break, not just naturally short)
      - Internal contrast/sharpness within just this character's own small region
      - Stroke continuity (a snapped/broken character often has abnormally low contour area
        relative to its convex hull - large gaps in the outline)
    """
    img = char_entry["image"]
    if img.size == 0 or img.shape[0] < 4 or img.shape[1] < 2:
        return 0.0

    x, y, w, h = char_entry["bbox"]
    full_h, full_w = char_entry["full_crop_shape"]

    # 1. Border-contact penalty: touching top/bottom of the whole plate strongly suggests
    #    the character itself is physically cut off, not just a naturally short glyph
    touches_top = y <= 2
    touches_bottom = (y + h) >= full_h - 2
    border_score = 100.0
    if touches_top and touches_bottom:
        border_score = 40.0  # spans full height AND touches both edges - likely clipped
    elif touches_top or touches_bottom:
        border_score = 70.0

    # 2. Contour continuity: compare contour arc length coverage to convex hull - a broken/
    #    fragmented stroke has a much smaller filled contour area relative to its hull area
    _, thresh = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        continuity_score = 30.0
    else:
        largest = max(contours, key=cv2.contourArea)
        contour_area = cv2.contourArea(largest)
        hull = cv2.convexHull(largest)
        hull_area = cv2.contourArea(hull)
        if hull_area < 1:
            continuity_score = 30.0
        else:
            fill_ratio = contour_area / hull_area
            # Typical intact digit/letter strokes fill roughly 30-75% of their convex hull.
            # Much lower suggests a fragmented/broken shape (e.g. only a sliver survives).
            continuity_score = float(np.clip((fill_ratio / 0.30) * 100, 0, 100))

    # 3. Local sharpness within the character itself (separate from whole-plate blur, since
    #    damage can be localized to one character - e.g. a scratch over just one digit)
    lap_var = cv2.Laplacian(img, cv2.CV_64F).var()
    sharpness_score = float(np.clip((lap_var / 150) * 100, 0, 100))

    overall = 0.35 * border_score + 0.40 * continuity_score + 0.25 * sharpness_score
    return round(float(np.clip(overall, 0, 100)), 1)


def _ocr_whole_plate(reader, crop_bgr, upscale=3):
    """
    OCR the whole plate at once via the shared run_plate_ocr() (upscaled, contrast-enhanced,
    alphanumeric-only). This is consistently more reliable than OCRing individual segmented
    characters in isolation — verified empirically on this project's dataset: single-character
    OCR returned almost nothing but '?' (no read) across real test crops, because OCR models
    rely on word-level context that a single cropped glyph doesn't provide. Whole-plate OCR
    still struggles on this dataset's smallest/blurriest crops (many source images here are
    only 40-90px tall — a genuine resolution limit, not a fixable bug), but it's the more
    trustworthy signal of the two.
    """
    results = run_plate_ocr(reader, crop_bgr, upscale=upscale,
                             allowlist="ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
    if not results:
        return "", 0.0
    text = "".join(r[1] for r in results).strip().upper()
    avg_conf = float(np.mean([r[2] for r in results]))
    return text, avg_conf


def read_plate_detailed(crop_bgr, ocr_reader, precomputed=None):
    """
    Main entry point. Reads the whole plate via OCR (the more reliable signal — see
    `_ocr_whole_plate`), separately segments individual characters to score how physically
    complete/damaged each position looks, and — only when the character count and OCR text
    length actually line up — aligns the two to flag which specific characters look damaged and
    offer look-alike alternatives for those.

    When segmentation and OCR disagree on how many characters there are (common on degraded
    plates, where damage itself often breaks segmentation), this deliberately does NOT force a
    fake position-by-position mapping — it falls back to reporting the whole-plate guess plus an
    honest note that character-level detail isn't available for this image, rather than inventing
    plausible-looking but arbitrary alignments.

    precomputed: optional (text, confidence) tuple. When given, this is used directly instead of
        running a second, independent whole-plate OCR pass here — that used to be exactly how
        this function's reading could end up disagreeing with the main "read plate text" feature
        in app.py, since each ran OCR separately with different settings and could return
        different text for the same plate. Callers (like app.py) should pass in the same
        filtered text/confidence they're already showing the user, so both stay in sync.

    Returns a dict:
      {
        "best_guess": "AB12CD3456",              # whole-plate OCR's best reading
        "ocr_confidence": 0.71,
        "display": "A B 1 2 C D 3 4 5 [6/8/0]",    # per-character view when alignment succeeds
        "characters": [...],                        # [] if alignment wasn't possible
        "num_uncertain": 1,
        "character_detail_available": True,
        "note": "" | "explanation when detail isn't available",
      }
    """
    if precomputed is not None:
        text, ocr_confidence = precomputed
    else:
        text, ocr_confidence = _ocr_whole_plate(ocr_reader, crop_bgr)
    chars = segment_characters(crop_bgr)

    if not text:
        return {
            "best_guess": "", "ocr_confidence": 0.0, "display": "(no text read)",
            "characters": [], "num_uncertain": 0, "character_detail_available": False,
            "note": "OCR could not read any text from this plate — likely too degraded, "
                    "blurry, or low-resolution to recognize.",
        }

    # Only attempt character-level alignment when counts plausibly match (allow off-by-one for
    # minor segmentation noise). Otherwise, be honest that we can't localize damage per-character.
    if not chars or abs(len(chars) - len(text)) > 1 or len(chars) == 0:
        return {
            "best_guess": text, "ocr_confidence": round(ocr_confidence, 2),
            "display": text, "characters": [], "num_uncertain": 0,
            "character_detail_available": False,
            "note": f"Read '{text}' from the whole plate, but couldn't reliably segment "
                    f"individual characters to localize damage (segmentation found "
                    f"{len(chars)} regions vs {len(text)} characters read) — showing the "
                    f"overall reading only.",
        }

    # Counts match (or are off by one, trimmed below) - align position by position
    n = min(len(chars), len(text))
    results = []
    for i in range(n):
        completeness = character_completeness(chars[i])
        guess = text[i]
        is_uncertain = (completeness < COMPLETENESS_UNCERTAIN_THRESHOLD or
                        ocr_confidence < CONFIDENCE_UNCERTAIN_THRESHOLD)
        alternatives = []
        if is_uncertain:
            group = CONFUSABLE_GROUPS.get(guess, [guess])
            alternatives = [c for c in group if c != guess][:4]
        results.append({
            "char": guess, "confidence": round(ocr_confidence, 2),
            "completeness": completeness, "is_uncertain": is_uncertain,
            "alternatives": alternatives,
        })

    display_parts = []
    for r in results:
        if r["is_uncertain"] and r["alternatives"]:
            display_parts.append("[" + "/".join([r["char"]] + r["alternatives"]) + "]")
        else:
            display_parts.append(r["char"])

    return {
        "best_guess": text, "ocr_confidence": round(ocr_confidence, 2),
        "display": " ".join(display_parts), "characters": results,
        "num_uncertain": sum(1 for r in results if r["is_uncertain"]),
        "character_detail_available": True, "note": "",
    }
