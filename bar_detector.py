"""
Bar Detection Visualizer
=========================
Draws a red horizontal line on the detected bar each frame.
Use this to verify detection before wiring into timing logic.

Usage:
    python bar_detector.py --video your_video.mp4 --method bg
    python bar_detector.py --video your_video.mp4 --method hough
    python bar_detector.py --video your_video.mp4 --method yolo
    python bar_detector.py --video your_video.mp4 --method bg --show
"""

import cv2
import argparse
import numpy as np
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Run: pip install ultralytics")


# ── Detection methods ──────────────────────────────────────────────────────────

def detect_bar_bg(fg_mask, W, H):
    """
    Find the bar in a foreground mask from background subtraction.
    Strategy: look for the widest horizontal blob — the bar spans most of the frame,
    arms and body are narrower or taller.
    Returns (cx, cy, x_left, x_right, label) or None.
    """
    # Horizontal open: erode with a wide thin kernel then dilate back.
    # This kills blobs that aren't wide, keeping only horizontal strips.
    h_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (int(W * 0.08), 3))
    mask = cv2.morphologyEx(fg_mask, cv2.MORPH_OPEN, h_kernel)

    # Close small gaps along the bar
    close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (40, 15))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    candidates = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        if w < W * 0.15:            # too narrow to be the bar
            continue
        if w / (h + 1e-6) < 2.5:   # not horizontal enough
            continue
        cy = y + h / 2
        if cy / H < 0.05 or cy / H > 0.95:
            continue
        candidates.append((w, x, y, w, h))

    if not candidates:
        return None

    candidates.sort(reverse=True)   # widest first
    _, x, y, w, h = candidates[0]
    cy = y + h / 2
    xl, xr = x, x + w
    return (xl + xr) / 2, cy, float(xl), float(xr), f"bg  span={w/W*100:.0f}%"


def detect_bar_hough(frame, W, H):
    """
    Hough-line detection. Returns (cx, cy, x_left, x_right, label) or None.
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blurred, 50, 150)

    lines = cv2.HoughLinesP(edges, 1, np.pi / 180,
                            threshold=60,
                            minLineLength=int(W * 0.25),
                            maxLineGap=20)
    if lines is None:
        return None

    candidates = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        if dx == 0 or np.degrees(np.arctan2(dy, dx)) > 8:
            continue
        cy = (y1 + y2) / 2
        if cy / H < 0.1 or cy / H > 0.9:
            continue
        candidates.append((dx, cy, min(x1, x2), max(x1, x2)))

    if not candidates:
        return None

    candidates.sort(key=lambda c: c[1])
    clusters = []
    for length, cy, xl, xr in candidates:
        if clusters and abs(cy - clusters[-1]["cy"]) < 30:
            cl = clusters[-1]
            total = cl["total_len"] + length
            cl["cy"] = (cl["cy"] * cl["total_len"] + cy * length) / total
            cl["xl"] = min(cl["xl"], xl)
            cl["xr"] = max(cl["xr"], xr)
            cl["total_len"] = total
        else:
            clusters.append({"cy": cy, "xl": xl, "xr": xr, "total_len": length})

    best = max(clusters, key=lambda c: c["xr"] - c["xl"])
    cy, xl, xr = best["cy"], best["xl"], best["xr"]
    return (xl + xr) / 2, cy, float(xl), float(xr), f"hough  span={(xr-xl)/W*100:.0f}%"


def detect_bar_y1(model, frame, W, conf_threshold):
    """
    Uses y1 (top edge) of the widest person bounding box as a bar proxy.
    The bar sits at the top of the lifter's silhouette during a bench press.
    Returns (cx, cy, x_left, x_right, label) or None.
    """
    results = model(frame, verbose=False, conf=conf_threshold)[0]
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None

    names = model.names
    best_w, best_y1, best_xl, best_xr = 0, None, None, None
    for box in boxes:
        if names[int(box.cls[0])] != "person":
            continue
        x1, y1, x2, _ = box.xyxy[0].tolist()
        w = x2 - x1
        if w > best_w:
            best_w, best_y1, best_xl, best_xr = w, y1, x1, x2

    if best_y1 is None:
        return None

    cx = (best_xl + best_xr) / 2
    return cx, best_y1, best_xl, best_xr, f"y1-proxy  w={best_w/W*100:.0f}%"


def detect_bar_yolo(model, frame, W, H, conf_threshold):
    """
    YOLO-based detection. Returns (cx, cy, x_left, x_right, label) or None.
    """
    results = model(frame, verbose=False, conf=conf_threshold)[0]
    boxes = results.boxes
    if boxes is None or len(boxes) == 0:
        return None

    names = model.names
    best = None
    best_score = -1.0

    for box in boxes:
        cls_name = names[int(box.cls[0])]
        conf = float(box.conf[0])
        x1, y1, x2, y2 = box.xyxy[0].tolist()
        w, h = x2 - x1, y2 - y1
        cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
        aspect = w / (h + 1e-6)

        score = conf
        if aspect > 3.0:               score += 3.0
        elif 0.7 < aspect < 1.4:       score += 2.0
        if 0.2 < cy / H < 0.8:         score += 1.0
        if w / W > 0.3:                score += 2.0
        if cls_name == "person":        score -= 3.0

        if score > best_score:
            best_score = score
            best = (cx, cy, x1, x2, f"{conf:.2f} [{cls_name}]")

    return best


# ── Output filename ────────────────────────────────────────────────────────────

def next_output_path(video_path: Path, method: str) -> Path:
    stem, parent = video_path.stem, video_path.parent
    idx = 1
    while True:
        p = parent / f"{stem}_{method}_{idx}.mp4"
        if not p.exists():
            return p
        idx += 1


# ── Main loop ──────────────────────────────────────────────────────────────────

def process(video_path, method, model_path, conf_threshold, show_live):
    model = YOLO(model_path) if method in ("yolo", "y1") else None

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {video_path}")

    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # Background subtractor: pre-warm with first frame so MOG2 starts from
    # a known reference (bar at lockout) rather than a blank slate
    subtractor = None
    if method == "bg":
        subtractor = cv2.createBackgroundSubtractorMOG2(
            history=50, varThreshold=25, detectShadows=False
        )
        ret, first = cap.read()
        if not ret:
            raise RuntimeError("Cannot read first frame")
        for _ in range(30):                         # burn first frame in 30x
            subtractor.apply(first, learningRate=0.5)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)         # rewind

    out_path = next_output_path(video_path, method)
    out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))

    print(f"Input  : {video_path.name}  ({W}×{H} @ {fps:.0f}fps, {total} frames)")
    print(f"Method : {method}")
    print(f"Output : {out_path.name}\n")

    frame_idx = detected_count = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if method == "bg":
            fg = subtractor.apply(frame, learningRate=0.005)
            fg = cv2.threshold(fg, 200, 255, cv2.THRESH_BINARY)[1]
            result = detect_bar_bg(fg, W, H)
        elif method == "hough":
            result = detect_bar_hough(frame, W, H)
        elif method == "y1":
            result = detect_bar_y1(model, frame, W, conf_threshold)
        else:
            result = detect_bar_yolo(model, frame, W, H, conf_threshold)

        if result is not None:
            _, cy, xl, xr, label = result
            cy_int = int(cy)
            detected_count += 1
            cv2.line(frame, (0, cy_int), (W, cy_int), (0, 0, 255), 2)
            cv2.rectangle(frame, (int(xl), cy_int - 12), (int(xr), cy_int + 12), (0, 140, 255), 1)
            cv2.putText(frame, label, (int(xl), cy_int - 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        else:
            cv2.putText(frame, "NO BAR DETECTED", (20, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

        cv2.putText(frame, f"t={frame_idx/fps:.2f}s  f{frame_idx}/{total}  [{method}]",
                    (10, H - 15), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 200, 200), 1)

        out.write(frame)

        if show_live:
            cv2.imshow("Bar Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        frame_idx += 1
        if frame_idx % 30 == 0:
            print(f"  {frame_idx/max(total,1)*100:.0f}%  ({detected_count}/{frame_idx} detected)")

    cap.release()
    out.release()
    if show_live:
        cv2.destroyAllWindows()

    pct = detected_count / max(frame_idx, 1) * 100
    print(f"\nDone. {detected_count}/{frame_idx} frames detected ({pct:.1f}%)")
    print(f"Saved → {out_path}")


# ── CLI ────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Bar Detection Visualizer")
    p.add_argument("--video",  required=True)
    p.add_argument("--method", default="bg", choices=["bg", "hough", "yolo", "y1"],
                   help="Detection method (default: bg)")
    p.add_argument("--model",  default="yolov8n.pt", help="YOLOv8 model (yolo method only)")
    p.add_argument("--conf",   type=float, default=0.25)
    p.add_argument("--show",   action="store_true", help="Preview live while processing")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    process(
        video_path=Path(args.video),
        method=args.method,
        model_path=args.model,
        conf_threshold=args.conf,
        show_live=args.show,
    )
