"""
Single-frame bar finder + interactive pixel ruler.

Usage:
    python find_bar.py --video your_video.mp4
    python find_bar.py --video your_video.mp4 --frame 30
    python find_bar.py --video your_video.mp4 --measure
        Opens an interactive window — click two points to measure pixel distance.
        Use this to get --bar_length_px or --plate_diameter_px for the tracker.
"""

import cv2
import numpy as np
import argparse
from pathlib import Path
from ultralytics import YOLO


def extract_frame(video_path: str, frame_num: int) -> tuple:
    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap.get(cv2.CAP_PROP_FPS)
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_num)
    ret, frame = cap.read()
    cap.release()
    if not ret:
        raise RuntimeError(f"Could not read frame {frame_num}")
    return frame, total, fps


def draw_all_yolo(frame, model, conf=0.15):
    """Draw every YOLO box regardless of class — nothing filtered."""
    H, W = frame.shape[:2]
    results = model(frame, verbose=False, conf=conf)[0]
    boxes = results.boxes
    if boxes is None:
        return frame

    for box in boxes:
        cls  = model.names[int(box.cls[0])]
        conf_val = float(box.conf[0])
        x1, y1, x2, y2 = [int(v) for v in box.xyxy[0].tolist()]
        w, h = x2 - x1, y2 - y1
        cy   = (y1 + y2) // 2
        aspect = w / (h + 1e-6)

        # Colour by class
        colour = (180, 180, 180)
        if cls == "person":   colour = (255, 140,   0)  # orange
        elif cls == "bench":  colour = (0,   200, 200)  # cyan

        cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 2)
        # Horizontal centre-line of the box
        cv2.line(frame, (x1, cy), (x2, cy), colour, 1)

        label = f"{cls} {conf_val:.2f}  w={w/W*100:.0f}% ar={aspect:.1f}"
        cv2.putText(frame, label, (x1 + 4, y1 + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

    # y1-of-widest-person line in bright green
    best_w, best_y1, best_x1, best_x2 = 0, None, 0, W
    if boxes is not None:
        for box in boxes:
            if model.names[int(box.cls[0])] != "person":
                continue
            x1, y1, x2, _ = box.xyxy[0].tolist()
            w = x2 - x1
            if w > best_w:
                best_w, best_y1 = w, y1
                best_x1, best_x2 = int(x1), int(x2)
    if best_y1 is not None:
        y = int(best_y1)
        cv2.line(frame, (0, y), (W, y), (0, 255, 0), 3)
        cv2.putText(frame, f"y1-proxy  y={y}", (10, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    return frame


def draw_hough(frame, target_angle=30, angle_tol=15):
    """
    Overlay Hough lines matching the bar's angle (default ~30 degrees).
    Blue  = lines within tolerance of target angle
    Cyan  = all other long lines (for reference)
    """
    H, W = frame.shape[:2]
    gray    = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    edges   = cv2.Canny(blurred, 50, 150)
    lines   = cv2.HoughLinesP(edges, 1, np.pi / 180,
                               threshold=40,
                               minLineLength=int(W * 0.12),
                               maxLineGap=25)
    bar_lines = []
    if lines is not None:
        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx, dy = x2 - x1, y2 - y1
            angle = abs(np.degrees(np.arctan2(abs(dy), abs(dx))))
            lo, hi = target_angle - angle_tol, target_angle + angle_tol
            if lo <= angle <= hi:
                cv2.line(frame, (x1, y1), (x2, y2), (255, 80, 0), 3)
                bar_lines.append((x1, y1, x2, y2))
            else:
                cv2.line(frame, (x1, y1), (x2, y2), (200, 200, 0), 1)

    return frame, bar_lines


def draw_bg(frame, reference):
    """
    Show background-subtracted foreground as a semi-transparent red overlay.
    reference is the first frame of the video.
    """
    diff  = cv2.absdiff(reference, frame)
    gray  = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, fg = cv2.threshold(gray, 30, 255, cv2.THRESH_BINARY)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (20, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, kernel)
    overlay        = frame.copy()
    overlay[fg > 0] = (0, 0, 200)
    cv2.addWeighted(overlay, 0.35, frame, 0.65, 0, frame)
    return frame


def annotate_rulers(frame):
    """Draw Y-position ruler on the right edge every 100px."""
    H, W = frame.shape[:2]
    for y in range(0, H, 100):
        cv2.line(frame, (W - 40, y), (W, y), (200, 200, 200), 1)
        cv2.putText(frame, str(y), (W - 80, y + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 200), 1)
    return frame


def main():
    ap = argparse.ArgumentParser(description="Single-frame bar finder")
    ap.add_argument("--video",  required=True)
    ap.add_argument("--frame",  type=int, default=None,
                    help="Frame number to inspect (default: middle of video)")
    ap.add_argument("--conf",   type=float, default=0.15,
                    help="YOLO confidence threshold (default 0.15 — show everything)")
    ap.add_argument("--angle",   type=float, default=30,
                    help="Expected bar angle in degrees (default 30)")
    ap.add_argument("--tol",     type=float, default=15,
                    help="Angle tolerance in degrees (default 15)")
    ap.add_argument("--measure", action="store_true",
                    help="Open interactive window to click-measure pixel distances")
    args = ap.parse_args()

    video_path = Path(args.video)

    # Pick frame: default to ~40% through the clip (bar likely mid-rep)
    cap_tmp = cv2.VideoCapture(str(video_path))
    total = int(cap_tmp.get(cv2.CAP_PROP_FRAME_COUNT))
    fps   = cap_tmp.get(cv2.CAP_PROP_FPS)
    cap_tmp.set(cv2.CAP_PROP_POS_FRAMES, 0)
    _, ref_frame = cap_tmp.read()   # first frame for bg diff
    cap_tmp.release()

    frame_num = args.frame if args.frame is not None else int(total * 0.4)
    frame_num = max(0, min(frame_num, total - 1))

    frame, _, _ = extract_frame(str(video_path), frame_num)
    H, W = frame.shape[:2]

    print(f"Video  : {video_path.name}  ({W}×{H}, {total} frames @ {fps:.0f}fps)")
    print(f"Frame  : {frame_num}  (t={frame_num/fps:.2f}s)")

    model = YOLO("yolov8n.pt")

    # ── Print all YOLO detections ──────────────────────────────────────────
    results = model(frame, verbose=False, conf=args.conf)[0]
    print(f"\nYOLO detections at conf≥{args.conf}:")
    if results.boxes is None or len(results.boxes) == 0:
        print("  (none)")
    else:
        for box in results.boxes:
            cls  = model.names[int(box.cls[0])]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w, h = x2 - x1, y2 - y1
            print(f"  {cls:12s}  conf={conf:.2f}  y={int(y1)}-{int(y2)}  "
                  f"w={int(w)}px ({w/W*100:.0f}%)  ar={w/(h+1e-6):.1f}")

    # ── Build annotated frame ──────────────────────────────────────────────
    annotated = frame.copy()
    annotated = draw_bg(annotated, ref_frame)
    annotated, bar_lines = draw_hough(annotated, target_angle=args.angle, angle_tol=args.tol)
    annotated = draw_all_yolo(annotated, model, conf=args.conf)

    print(f"\nHough lines matching ~{args.angle}° ±{args.tol}°: {len(bar_lines)} found")
    for x1, y1, x2, y2 in bar_lines:
        length = np.hypot(x2 - x1, y2 - y1)
        angle = np.degrees(np.arctan2(abs(y2 - y1), abs(x2 - x1)))
        print(f"  ({x1},{y1})->({x2},{y2})  length={length:.0f}px  angle={angle:.1f}°")
    annotated = annotate_rulers(annotated)

    # Header
    cv2.putText(annotated,
                f"frame {frame_num}/{total}  t={frame_num/fps:.2f}s",
                (10, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)

    # Legend
    legends = [
        ((0, 255, 0),      "green  = y1 of widest person (bar proxy)"),
        ((255, 80, 0),     f"blue   = Hough lines at ~{args.angle}° ±{args.tol}°"),
        ((200, 200, 0),    "yellow = other Hough lines (for reference)"),
        ((0, 0, 200),      "red tint = changed pixels vs frame 0 (bg diff)"),
        ((255, 140, 0),    "orange = YOLO person boxes"),
        ((0, 200, 200),    "cyan   = YOLO bench boxes"),
    ]
    for i, (colour, text) in enumerate(legends):
        cv2.putText(annotated, text, (10, H - 20 - i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, colour, 2)

    out_path = video_path.with_name(f"{video_path.stem}_frame{frame_num}.png")
    cv2.imwrite(str(out_path), annotated)
    print(f"\nSaved → {out_path}")

    if args.measure:
        _interactive_measure(annotated, out_path)
    else:
        print("Tip: re-run with --measure to click-measure bar/plate pixels.")


def _interactive_measure(frame: np.ndarray, saved_path: Path):
    """
    Show the annotated frame in a matplotlib window.
    Click two points to measure pixel distance. Click again to start a new measurement.
    Close the window when done.
    """
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches

    # OpenCV is BGR; matplotlib expects RGB
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    fig, ax = plt.subplots(figsize=(8, 12))
    ax.imshow(rgb)
    ax.set_title("Click two points to measure  —  close window when done", fontsize=11)
    ax.axis("off")

    state = {"clicks": [], "artists": []}

    def clear_artists():
        for a in state["artists"]:
            a.remove()
        state["artists"].clear()

    def on_click(event):
        if event.inaxes != ax or event.xdata is None:
            return

        x, y = int(round(event.xdata)), int(round(event.ydata))
        state["clicks"].append((x, y))

        dot = ax.plot(x, y, "o", color="cyan", markersize=7)[0]
        state["artists"].append(dot)

        if len(state["clicks"]) == 2:
            p1, p2 = state["clicks"]
            dist = np.hypot(p2[0] - p1[0], p2[1] - p1[1])
            mid_x = (p1[0] + p2[0]) / 2
            mid_y = (p1[1] + p2[1]) / 2

            line = ax.plot([p1[0], p2[0]], [p1[1], p2[1]], "-", color="cyan", lw=2)[0]
            txt  = ax.text(mid_x, mid_y - 12, f"{dist:.0f} px",
                           color="cyan", fontsize=12, fontweight="bold",
                           ha="center", va="bottom",
                           bbox=dict(fc="black", alpha=0.5, pad=2))
            state["artists"] += [line, txt]

            print(f"  Measured: ({p1[0]},{p1[1]}) → ({p2[0]},{p2[1]})  =  {dist:.0f} px")
            print( "  Use this as --bar_length_px or --plate_diameter_px")
            print( "  Click anywhere to start a new measurement.\n")

            # Reset for next measurement
            state["clicks"].clear()

        fig.canvas.draw()

    fig.canvas.mpl_connect("button_press_event", on_click)

    print("\nInteractive ruler open in a new window.")
    print("  Click point 1, then point 2 — distance prints here and on screen.")
    print("  Close the window when done.\n")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
