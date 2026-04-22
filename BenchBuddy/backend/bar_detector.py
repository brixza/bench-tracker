"""
Bar Detector — BenchBuddy backend
===================================
Analyses a bench press video, detects reps, and returns timing + velocity data.
Works as a library (imported by main.py) and as a standalone CLI.

Usage (CLI):
    python bar_detector.py --video session.mp4
    python bar_detector.py --video session.mp4 --bar_weight 80 --bar_length_px 820
"""

import cv2
import numpy as np
import argparse
import json
from pathlib import Path

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Run: pip install ultralytics")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

SMOOTH_WINDOW          = 7
VELOCITY_THRESHOLD_PXS = 90    # px/s  ≈ 3 px/frame at 30 fps
CONFIRM_FRAMES         = 3
MIN_DESCENT_TRAVEL_PX  = 50    # minimum pixels the bar must travel to count as a rep
PERSON_SHOULDER_M      = 0.45  # assumed shoulder width for auto px/m calibration


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _smooth(values: np.ndarray, window: int = SMOOTH_WINDOW) -> np.ndarray:
    return np.convolve(values, np.ones(window) / window, mode="same")


def _classify(vel_ms: float) -> str:
    if vel_ms >= 0.5:   return "good"
    if vel_ms >= 0.30:  return "warn"
    return "bad"


def _next_output(output_dir: Path, stem: str) -> Path:
    i = 1
    while True:
        p = output_dir / f"{stem}_{i:03d}.mp4"
        if not p.exists():
            return p
        i += 1


def _detect_bar(model, frame) -> tuple:
    """Return (bar_y, bar_x, person_width_px) using y1-of-widest-person proxy."""
    results = model(frame, verbose=False, conf=0.25)[0]
    boxes   = results.boxes
    if boxes is None or len(boxes) == 0:
        return None, None, 0
    names = model.names
    best_w, best_y1, best_cx = 0, None, None
    for box in boxes:
        if names[int(box.cls[0])] != "person":
            continue
        x1, y1, x2, _ = box.xyxy[0].tolist()
        w = x2 - x1
        if w > best_w:
            best_w, best_y1, best_cx = w, y1, (x1 + x2) / 2
    return (best_y1, best_cx, best_w) if best_y1 is not None else (None, None, 0)


# ─────────────────────────────────────────────────────────────────────────────
# Multi-rep detection
# ─────────────────────────────────────────────────────────────────────────────

def _find_reps(smoothed_y: np.ndarray, ts: np.ndarray, px_per_m: float) -> list:
    """
    State-machine rep detector. Returns list of rep dicts with frame indices.
    Image Y increases downward:
      - descent  → Y increases → velocity_px_s > 0
      - ascent   → Y decreases → velocity_px_s < 0
    """
    vel = np.gradient(smoothed_y, ts)   # px/s

    VTHR  = VELOCITY_THRESHOLD_PXS
    SKIP  = 5

    reps  = []
    state = "IDLE"
    cfm   = 0
    desc_i = desc_y = bottom_i = None
    asc_vs = []

    for i in range(SKIP, len(vel) - 1):
        v = vel[i]

        if state == "IDLE":
            if v > VTHR:
                cfm += 1
                if cfm >= CONFIRM_FRAMES:
                    state  = "DESCENT"
                    desc_i = i - CONFIRM_FRAMES + 1
                    desc_y = smoothed_y[desc_i]
                    cfm    = 0
                    asc_vs = []
            else:
                cfm = 0

        elif state == "DESCENT":
            if v < -VTHR:
                travel = abs(smoothed_y[i] - desc_y)
                if travel >= MIN_DESCENT_TRAVEL_PX:
                    bottom_i = i
                    state    = "ASCENT"
                    asc_vs   = []
                    cfm      = 0
                else:
                    state = "IDLE"; cfm = 0

        elif state == "ASCENT":
            if v < 0:                              # bar moving upward
                asc_vs.append(-v / px_per_m)      # convert to m/s upward

            if abs(v) < VTHR:
                cfm += 1
                if cfm >= CONFIRM_FRAMES:
                    asc_end_i = i - CONFIRM_FRAMES + 1

                    # Guard: bar must have returned at least 40% of descent distance
                    travel_up   = abs(smoothed_y[asc_end_i] - smoothed_y[bottom_i])
                    travel_down = abs(smoothed_y[bottom_i]  - desc_y)
                    if travel_up >= travel_down * 0.4 and asc_vs:
                        pos_vs = [v for v in asc_vs if v > 0]
                        mcv    = float(np.mean(pos_vs)) if pos_vs else 0.0
                        reps.append({
                            "desc_start_frame": int(desc_i),
                            "bottom_frame":     int(bottom_i),
                            "asc_end_frame":    int(asc_end_i),
                            "vel":  round(mcv, 3),
                            "time": round(ts[asc_end_i] - ts[desc_i], 2),
                            "desc_dur": round(ts[bottom_i] - ts[desc_i], 2),
                            "asc_dur":  round(ts[asc_end_i] - ts[bottom_i], 2),
                            "cls":  _classify(mcv),
                        })

                    state = "IDLE"; cfm = 0
            else:
                cfm = 0

    return reps


# ─────────────────────────────────────────────────────────────────────────────
# Annotated video writer
# ─────────────────────────────────────────────────────────────────────────────

PHASE_COLORS = {
    "DESCENT": (0, 165, 255),
    "ASCENT":  (0, 230, 80),
}


def _write_annotated(frames, bar_ys, bar_xs, reps, fps, W, H, out_path: Path):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out    = cv2.VideoWriter(str(out_path), fourcc, fps, (W, H))

    # Build per-frame lookup
    frame_meta = {}   # frame_idx -> {"phase", "rep", "vel"}
    for idx, rep in enumerate(reps, 1):
        for fi in range(rep["desc_start_frame"], rep["bottom_frame"] + 1):
            frame_meta[fi] = {"phase": "DESCENT", "rep": idx}
        for fi in range(rep["bottom_frame"], rep["asc_end_frame"] + 1):
            frame_meta[fi] = {"phase": "ASCENT",  "rep": idx, "vel": rep["vel"]}

    for i, frame in enumerate(frames):
        by = bar_ys[i]
        if by is not None:
            cy = int(by)
            cv2.line(frame, (0, cy), (W, cy), (0, 220, 0), 2)

        meta = frame_meta.get(i)
        if meta:
            col   = PHASE_COLORS.get(meta["phase"], (200, 200, 200))
            label = f"REP {meta['rep']}  {meta['phase']}"
            cv2.putText(frame, label, (12, 44),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
            if meta["phase"] == "ASCENT" and "vel" in meta:
                cv2.putText(frame, f"{meta['vel']:.2f} m/s", (12, 82),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.85, (0, 255, 255), 2, cv2.LINE_AA)

        cv2.putText(frame, f"t={i/fps:.2f}s", (W - 110, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (160, 160, 160), 1, cv2.LINE_AA)
        out.write(frame)

    out.release()


# ─────────────────────────────────────────────────────────────────────────────
# Public API
# ─────────────────────────────────────────────────────────────────────────────

def analyse(
    video_path,
    bar_weight_kg: float = None,
    px_per_m: float = None,
    output_dir="outputs",
    model_path="yolov8n.pt",
) -> dict:
    """
    Analyse a bench press video and return rep data.

    Returns:
        {
            "reps": [{"vel", "time", "desc_dur", "asc_dur", "cls"}, ...],
            "peak_velocity":    float,
            "avg_rep_time":     float,
            "velocity_loss_pct": int,
            "annotated_video":  str,   # filename only
            "weight":           float | None,
            "unit":             "kg",
        }
    """
    video_path = Path(video_path)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(model_path)

    cap   = cv2.VideoCapture(str(video_path))
    fps   = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # ── Pass 1: detect ────────────────────────────────────────────────────
    raw_frames, raw_ys, raw_xs, person_widths = [], [], [], []
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        raw_frames.append(frame)
        y1, cx, pw = _detect_bar(model, frame)
        raw_ys.append(y1)
        raw_xs.append(cx)
        person_widths.append(pw)
    cap.release()

    n = len(raw_frames)
    if n < 10:
        return {"error": "Video too short", "reps": []}

    # ── Estimate px/m from median person box width ─────────────────────────
    if px_per_m is None:
        valid_pw = [w for w in person_widths if w > 0]
        if valid_pw:
            px_per_m = float(np.median(valid_pw)) / PERSON_SHOULDER_M
        else:
            px_per_m = H / 1.8   # rough fallback: assume person fills frame height

    # ── Interpolate None gaps ─────────────────────────────────────────────
    ys_arr = np.full(n, np.nan)
    for i, y in enumerate(raw_ys):
        if y is not None:
            ys_arr[i] = float(y)

    detected = np.where(~np.isnan(ys_arr))[0]
    if len(detected) < 10:
        return {"error": "Not enough bar detections", "reps": []}

    x_all = np.arange(n)
    ys_arr = np.interp(x_all, detected, ys_arr[detected])

    ts          = x_all / fps
    smoothed_y  = _smooth(ys_arr)

    # ── Find reps ─────────────────────────────────────────────────────────
    reps = _find_reps(smoothed_y, ts, px_per_m)
    if not reps:
        return {"error": "No reps detected", "reps": []}

    # ── Summary stats ──────────────────────────────────────────────────────
    vels        = [r["vel"]  for r in reps]
    times       = [r["time"] for r in reps]
    peak_vel    = round(max(vels), 3)
    avg_time    = round(sum(times) / len(times), 2)
    vel_loss    = int(round((1 - min(vels) / max(vels)) * 100)) if max(vels) > 0 else 0

    # ── Annotated video ────────────────────────────────────────────────────
    out_path = _next_output(output_dir, video_path.stem)
    _write_annotated(raw_frames, raw_ys, raw_xs, reps, fps, W, H, out_path)

    # Strip internal frame indices before returning
    clean_reps = [
        {k: v for k, v in r.items()
         if k not in ("desc_start_frame", "bottom_frame", "asc_end_frame")}
        for r in reps
    ]

    return {
        "reps":               clean_reps,
        "peak_velocity":      peak_vel,
        "avg_rep_time":       avg_time,
        "velocity_loss_pct":  vel_loss,
        "annotated_video":    out_path.name,
        "weight":             bar_weight_kg,
        "unit":               "kg",
    }


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser(description="BenchBuddy bar detector")
    p.add_argument("--video",          required=True)
    p.add_argument("--bar_weight",     type=float, default=None)
    p.add_argument("--bar_length_px",  type=float, default=None)
    p.add_argument("--bar_length_m",   type=float, default=2.2)
    p.add_argument("--output_dir",     default="outputs")
    p.add_argument("--model",          default="yolov8n.pt")
    args = p.parse_args()

    px_per_m = None
    if args.bar_length_px:
        px_per_m = args.bar_length_px / args.bar_length_m

    result = analyse(
        video_path=args.video,
        bar_weight_kg=args.bar_weight,
        px_per_m=px_per_m,
        output_dir=args.output_dir,
        model_path=args.model,
    )
    print(json.dumps(result, indent=2))
