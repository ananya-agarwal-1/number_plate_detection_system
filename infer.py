"""
Run number-plate detection (+ optional OCR text reading) on an image, folder, or video.

Usage:
    # Single image, detection only
    python infer.py --weights models/plate_detector/weights/best.pt --source samples/car.jpg

    # Folder of images, with OCR reading of plate text
    python infer.py --weights best.pt --source samples/ --ocr --out outputs/

    # Video / webcam
    python infer.py --weights best.pt --source samples/video.mp4 --ocr
    python infer.py --weights best.pt --source 0 --ocr           # webcam
"""
import argparse
import csv
import os
from datetime import datetime, timezone
import cv2
from ultralytics import YOLO
from degradation import assess_condition
from plate_reader import read_plate_detailed

_reader = None  # lazy-loaded easyocr reader
_csv_path = None  # set by main() when --log is passed


def log_detection(source, plate_text, confidence, condition=None):
    """Append a detection record to the CSV log, if logging is enabled."""
    if _csv_path is None:
        return
    file_exists = os.path.isfile(_csv_path)
    with open(_csv_path, "a", newline="") as f:
        writer = csv.writer(f)
        header = ["timestamp_utc", "source", "plate_text", "confidence",
                  "condition_score", "condition_category"]
        if not file_exists:
            writer.writerow(header)
        writer.writerow([
            datetime.now(timezone.utc).isoformat(timespec="seconds"),
            source,
            plate_text,
            f"{confidence:.3f}",
            condition["score"] if condition else "",
            condition["category"] if condition else "",
        ])


def get_ocr_reader():
    global _reader
    if _reader is None:
        import easyocr
        _reader = easyocr.Reader(["en"], gpu=False)
    return _reader


def run_ocr(crop):
    """Run OCR on a cropped plate image. Returns (text, raw_results) so callers can also
    feed raw_results into assess_condition() for the readability signal without re-running OCR."""
    reader = get_ocr_reader()
    raw_results = reader.readtext(crop)
    if not raw_results:
        return "", raw_results
    sorted_results = sorted(raw_results, key=lambda r: r[0][0][0])  # left-to-right by x
    text = " ".join(r[1] for r in sorted_results if r[2] > 0.3)
    return text.strip().upper(), raw_results


def process_image(model, img_path, conf, do_ocr, out_dir, assess=False, guess_chars=False):
    img = cv2.imread(img_path)
    if img is None:
        print(f"Could not read image: {img_path}")
        return

    results = model.predict(img, conf=conf, verbose=False)[0]

    for box in results.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        score = float(box.conf[0])
        label = f"plate {score:.2f}"

        text, ocr_raw = "", None
        crop = img[max(0, y1):y2, max(0, x1):x2]
        if do_ocr and crop.size > 0:
            text, ocr_raw = run_ocr(crop)
            if text:
                label = f"{text} ({score:.2f})"

        if guess_chars and crop.size > 0:
            reader = get_ocr_reader()
            detailed = read_plate_detailed(crop, reader)
            if detailed["best_guess"]:
                label = f"{detailed['display']} ({score:.2f})"
                if detailed["num_uncertain"]:
                    print(f"  {os.path.basename(img_path)}: {detailed['num_uncertain']} "
                          f"uncertain character(s) - {detailed['display']}")
            elif detailed["note"]:
                print(f"  {os.path.basename(img_path)}: {detailed['note']}")

        condition = None
        if assess and crop.size > 0:
            condition = assess_condition(crop, ocr_results=ocr_raw)
            label += f" [{condition['category']} {condition['score']:.0f}]"

        log_detection(os.path.basename(img_path), text, score, condition)

        color = (0, 255, 0)
        if condition:
            # Green = good, yellow = slightly/moderately degraded, red = severely degraded
            if condition["category"] == "Severely Degraded":
                color = (0, 0, 255)
            elif condition["category"] in ("Moderately Degraded", "Slightly Degraded"):
                color = (0, 200, 255)

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(img, (x1, y1 - th - 8), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX,
                    0.55, (0, 0, 0), 2)

    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, os.path.basename(img_path))
    cv2.imwrite(out_path, img)
    print(f"Saved: {out_path}  ({len(results.boxes)} plate(s) detected)")


def process_video(model, source, conf, do_ocr, out_dir, assess=False):
    cap = cv2.VideoCapture(int(source) if str(source).isdigit() else source)
    if not cap.isOpened():
        print(f"Could not open video source: {source}")
        return

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "output.mp4")
    writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(frame, conf=conf, verbose=False)[0]
        for box in results.boxes:
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            score = float(box.conf[0])
            label = f"plate {score:.2f}"
            color = (0, 255, 0)
            # OCR/condition assessment every few frames only, for speed
            if (do_ocr or assess) and frame_idx % 10 == 0:
                crop = frame[max(0, y1):y2, max(0, x1):x2]
                if crop.size > 0:
                    text, ocr_raw = ("", None)
                    if do_ocr:
                        text, ocr_raw = run_ocr(crop)
                        if text:
                            label = f"{text} ({score:.2f})"
                    condition = None
                    if assess:
                        condition = assess_condition(crop, ocr_results=ocr_raw)
                        label += f" [{condition['category']} {condition['score']:.0f}]"
                        if condition["category"] == "Severely Degraded":
                            color = (0, 0, 255)
                        elif condition["category"] in ("Moderately Degraded", "Slightly Degraded"):
                            color = (0, 200, 255)
                    if text or condition:
                        log_detection(f"{source}:frame{frame_idx}", text, score, condition)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, label, (x1, max(y1 - 8, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
        writer.write(frame)
        frame_idx += 1

    cap.release()
    writer.release()
    print(f"Saved annotated video: {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, required=True, help="Path to trained .pt weights")
    parser.add_argument("--source", type=str, required=True,
                         help="Image file, folder of images, video file, or webcam index (0)")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--ocr", action="store_true", help="Read plate text with OCR")
    parser.add_argument("--assess-condition", action="store_true",
                         help="Score plate condition/degradation (blur, contrast, rust, "
                              "occlusion, readability) and overlay category + score")
    parser.add_argument("--guess-chars", action="store_true",
                         help="Character-level reading with look-alike guesses for damaged "
                              "characters (e.g. a partial '6' may show as [6/8/0/9]). Best-"
                              "effort heuristic, not a trained model — see scripts/plate_reader.py "
                              "docstring for what it can and can't reliably catch.")
    default_out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "outputs")
    parser.add_argument("--out", type=str, default=default_out)
    parser.add_argument("--log", type=str, default=None,
                         help="Path to a CSV file to append detections to "
                              "(timestamp, source, plate_text, confidence, "
                              "condition_score, condition_category).")
    args = parser.parse_args()

    global _csv_path
    _csv_path = args.log

    model = YOLO(args.weights)

    video_exts = (".mp4", ".avi", ".mov", ".mkv")
    if str(args.source).isdigit() or str(args.source).lower().endswith(video_exts):
        process_video(model, args.source, args.conf, args.ocr, args.out, args.assess_condition)
    elif os.path.isdir(args.source):
        img_exts = (".jpg", ".jpeg", ".png", ".bmp")
        for fname in sorted(os.listdir(args.source)):
            if fname.lower().endswith(img_exts):
                process_image(model, os.path.join(args.source, fname), args.conf,
                              args.ocr, args.out, args.assess_condition, args.guess_chars)
    else:
        process_image(model, args.source, args.conf, args.ocr, args.out,
                      args.assess_condition, args.guess_chars)


if __name__ == "__main__":
    main()
