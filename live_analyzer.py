"""
Live Bench Press Analyzer
==========================
Plays a video (or webcam) in real-time with a metrics overlay.
Bar position uses the y1-of-widest-person proxy (same as the tracker).
Velocity, force, and power are computed from a causal rolling buffer so
there is no dependence on future frames.

Usage:
    python live_analyzer.py --video live_video.mp4 --bar_weight 40 --bar_length_px 823
    python live_analyzer.py --camera 0   --bar_weight 40 --bar_length_px 823
    python live_analyzer.py --video live_video.mp4 --bar_weight 40 --bar_length_px 823 --save
"""

import cv2
import numpy as np
import argparse
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Run: pip install ultralytics")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

SMOOTH_WINDOW        = 7     # frames for rolling average
VELOCITY_THRESHOLD   = 90    # px/s to trigger phase change  (= 3 px/frame × 30 fps)
CONFIRM_FRAMES       = 3     # consecutive frames needed to confirm a transition
GRAPH_FRAMES         = 90    # how many frames of velocity history to show in the graph
MIN_DESCENT_TRAVEL   = 80    # px — ignore tiny movements


# ─────────────────────────────────────────────────────────────────────────────
# Data
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class RepStats:
    rep_num: int
    descent_dur: float
    ascent_dur: float
    mcv: float
    peak_velocity: float
    peak_force: float
    peak_power: float

    @property
    def total_dur(self):
        return self.descent_dur + self.ascent_dur


# ─────────────────────────────────────────────────────────────────────────────
# Rolling buffer — causal smoothing + velocity
# ─────────────────────────────────────────────────────────────────────────────

class RollingBuffer:
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window = window
        self._ys:  deque = deque(maxlen=window * 4)
        self._ts:  deque = deque(maxlen=window * 4)
        # Keep smoothed velocity history to derive acceleration
        self._vel_ms: deque = deque(maxlen=window * 4)

    def push(self, y: float, t: float):
        self._ys.append(y)
        self._ts.append(t)

    @property
    def smoothed(self) -> Optional[float]:
        if not self._ys:
            return None
        return float(np.mean(list(self._ys)[-self.window:]))

    def velocity_px_s(self) -> float:
        """Causal velocity: slope over the last `window` smoothed values."""
        n = len(self._ys)
        if n < 4:
            return 0.0
        ys = list(self._ys)
        ts = list(self._ts)
        w  = self.window
        sm = [float(np.mean(ys[max(0, i - w + 1): i + 1])) for i in range(max(0, n - w - 1), n)]
        tm = ts[max(0, n - w - 1):]
        if len(sm) < 2:
            return 0.0
        dt = tm[-1] - tm[-2]
        return (sm[-1] - sm[-2]) / dt if dt > 0 else 0.0

    def push_vel_ms(self, v: float):
        self._vel_ms.append(v)

    def acceleration_ms2(self, fps: float) -> float:
        """Acceleration from smoothed velocity history (multi-frame window)."""
        n = len(self._vel_ms)
        if n < SMOOTH_WINDOW:
            return 0.0
        vals = list(self._vel_ms)
        # Smooth the velocity series first, then differentiate
        w  = SMOOTH_WINDOW
        sm = [float(np.mean(vals[max(0, i - w + 1): i + 1])) for i in range(max(0, n - w - 1), n)]
        if len(sm) < 2:
            return 0.0
        dt = 1.0 / fps
        return (sm[-1] - sm[-2]) / dt


# ─────────────────────────────────────────────────────────────────────────────
# Phase state machine
# ─────────────────────────────────────────────────────────────────────────────

class PhaseSM:
    IDLE    = "IDLE"
    DESCENT = "DESCENT"
    ASCENT  = "ASCENT"

    def __init__(self):
        self.state           = self.IDLE
        self._confirm        = 0
        self.rep_num         = 0
        self._desc_start_t   = None
        self._desc_start_y   = None
        self._bottom_t       = None
        self._bottom_y       = None
        self._asc_vs: list   = []
        self._asc_fs: list   = []
        self._asc_ps: list   = []
        self.completed: list[RepStats] = []

    def update(
        self,
        vel_px_s: float,
        smoothed_y: float,
        timestamp: float,
        vel_ms: float,
        force_n: float,
        power_w: float,
    ) -> str:
        if self.state == self.ASCENT:
            if vel_ms > 0:                         # only count upward motion
                self._asc_vs.append(vel_ms)
                self._asc_fs.append(force_n)
                self._asc_ps.append(power_w)

        if self.state == self.IDLE:
            if vel_px_s > VELOCITY_THRESHOLD:
                self._confirm += 1
                if self._confirm >= CONFIRM_FRAMES:
                    self.state         = self.DESCENT
                    self._desc_start_t = timestamp
                    self._desc_start_y = smoothed_y
                    self._confirm      = 0
            else:
                self._confirm = 0

        elif self.state == self.DESCENT:
            if vel_px_s < -VELOCITY_THRESHOLD:
                # Validate travel
                travel = abs(smoothed_y - (self._desc_start_y or smoothed_y))
                if travel >= MIN_DESCENT_TRAVEL:
                    self._bottom_t = timestamp
                    self._bottom_y = smoothed_y
                    self.state     = self.ASCENT
                    self._asc_vs   = []
                    self._asc_fs   = []
                    self._asc_ps   = []
                    self._confirm  = 0
                else:
                    # Too small — reset
                    self.state    = self.IDLE
                    self._confirm = 0

        elif self.state == self.ASCENT:
            if abs(vel_px_s) < VELOCITY_THRESHOLD:
                self._confirm += 1
                if self._confirm >= CONFIRM_FRAMES:
                    self._finish_rep(timestamp)
                    self.state    = self.IDLE
                    self._confirm = 0
            else:
                self._confirm = 0

        return self.state

    def _finish_rep(self, end_t: float):
        self.rep_num += 1
        desc = (self._bottom_t - self._desc_start_t) if self._bottom_t and self._desc_start_t else 0.0
        asc  = (end_t - self._bottom_t) if self._bottom_t else 0.0

        mcv    = float(np.mean(self._asc_vs))  if self._asc_vs else 0.0
        peak_v = float(np.max(self._asc_vs))   if self._asc_vs else 0.0
        peak_f = float(np.max(self._asc_fs))   if self._asc_fs else 0.0
        peak_p = float(np.max(self._asc_ps))   if self._asc_ps else 0.0

        stats = RepStats(self.rep_num, desc, asc, mcv, peak_v, peak_f, peak_p)
        self.completed.append(stats)

        print(f"\n  ── Rep {self.rep_num} complete ──────────────────────")
        print(f"     Descent : {desc:.2f}s   Ascent : {asc:.2f}s   Total : {desc+asc:.2f}s")
        print(f"     MCV     : {mcv:.2f} m/s   Peak vel : {peak_v:.2f} m/s")
        print(f"     Peak F  : {peak_f:.0f} N   Peak P   : {peak_p:.0f} W")


# ─────────────────────────────────────────────────────────────────────────────
# Drawing helpers
# ─────────────────────────────────────────────────────────────────────────────

PHASE_COLOR = {
    PhaseSM.IDLE:    (160, 160, 160),
    PhaseSM.DESCENT: (0,   165, 255),   # orange
    PhaseSM.ASCENT:  (0,   230,  80),   # green
}


def _put(frame, text, x, y, scale=0.75, color=(255, 255, 255), thickness=2):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness,
                cv2.LINE_AA)


def draw_metrics_panel(frame, H, W, state, vel_ms, force_n, power_w, bar_y):
    """Left-side semi-transparent panel with live numbers."""
    panel_w = 310
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (panel_w, 180), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    phase_col = PHASE_COLOR.get(state, (200, 200, 200))
    _put(frame, state, 12, 32, scale=1.0, color=phase_col, thickness=3)

    _put(frame, f"Vel:   {vel_ms:+.2f} m/s",  12,  72, color=(0, 255, 255))
    _put(frame, f"Force: {force_n:.0f} N",     12, 108, color=(0, 200, 255))
    _put(frame, f"Power: {power_w:.0f} W",     12, 144, color=(0, 255, 200))

    # Bar position line
    if bar_y is not None:
        cy = int(bar_y)
        cv2.line(frame, (0, cy), (W, cy), (0, 230, 0), 2)
        cv2.circle(frame, (panel_w + 20, cy), 8, (0, 230, 0), -1)


def draw_rep_panel(frame, H, W, sm: PhaseSM, desc_elapsed: Optional[float]):
    """Bottom-right panel showing rep count + last completed rep stats."""
    panel_h = 160
    x0 = W - 340
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, H - panel_h), (W, H), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    # Rep counter
    _put(frame, f"Rep {sm.rep_num + (1 if sm.state != PhaseSM.IDLE else 0)}",
         x0 + 10, H - panel_h + 32, scale=1.0, color=(255, 255, 255), thickness=2)

    # Live descent timer
    if sm.state == PhaseSM.DESCENT and desc_elapsed is not None:
        _put(frame, f"  desc {desc_elapsed:.1f}s", x0 + 120, H - panel_h + 32,
             color=PHASE_COLOR[PhaseSM.DESCENT])

    # Last completed rep
    if sm.completed:
        r = sm.completed[-1]
        _put(frame, f"Last rep #{r.rep_num}", x0 + 10, H - panel_h + 68,
             scale=0.65, color=(200, 200, 200))
        _put(frame, f"  {r.descent_dur:.2f}s dn  {r.ascent_dur:.2f}s up  "
             f"{r.total_dur:.2f}s tot",
             x0 + 10, H - panel_h + 96, scale=0.60, color=(180, 180, 180))
        _put(frame, f"  MCV {r.mcv:.2f} m/s   Peak {r.peak_power:.0f} W",
             x0 + 10, H - panel_h + 122, scale=0.60, color=(180, 180, 180))
        _put(frame, f"  Peak F {r.peak_force:.0f} N   Peak V {r.peak_velocity:.2f} m/s",
             x0 + 10, H - panel_h + 148, scale=0.60, color=(180, 180, 180))


def draw_velocity_graph(frame, H, W, vel_history: deque, px_per_m: Optional[float]):
    """Mini velocity graph in the bottom-left corner."""
    gh, gw = 120, 310
    gx, gy = 0, H - gh

    overlay = frame.copy()
    cv2.rectangle(overlay, (gx, gy), (gx + gw, gy + gh), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    _put(frame, "vel (m/s)", gx + 4, gy + 16, scale=0.45, color=(150, 150, 150), thickness=1)

    if len(vel_history) < 2:
        return

    vals = list(vel_history)
    vmax = max(abs(v) for v in vals) or 1.0
    vmax = max(vmax, 0.3)

    zero_y = gy + gh // 2
    cv2.line(frame, (gx, zero_y), (gx + gw, zero_y), (80, 80, 80), 1)

    pts = []
    for i, v in enumerate(vals):
        x = gx + int(i / (GRAPH_FRAMES - 1) * (gw - 4)) + 2
        y = zero_y - int(v / vmax * (gh // 2 - 8))
        pts.append((x, y))

    for i in range(1, len(pts)):
        col = (0, 230, 80) if vals[i] > 0 else (0, 165, 255)
        cv2.line(frame, pts[i - 1], pts[i], col, 2)


def draw_peaks_panel(frame, H, W, peak_vel, peak_force, peak_power):
    """Top-right corner — session peak values."""
    pw = 280
    overlay = frame.copy()
    cv2.rectangle(overlay, (W - pw, 0), (W, 115), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)
    _put(frame, "SESSION PEAKS",         W - pw + 10, 24, scale=0.55, color=(200, 200, 200), thickness=1)
    _put(frame, f"Vel:   {peak_vel:.2f} m/s",   W - pw + 10, 52,  color=(0, 255, 255), scale=0.7)
    _put(frame, f"Force: {peak_force:.0f} N",    W - pw + 10, 80,  color=(0, 200, 255), scale=0.7)
    _put(frame, f"Power: {peak_power:.0f} W",    W - pw + 10, 108, color=(0, 255, 200), scale=0.7)


def draw_timestamp(frame, H, W, frame_idx, fps, total_frames):
    t = frame_idx / fps
    total_t = total_frames / fps if total_frames else 0
    _put(frame, f"t={t:.2f}s / {total_t:.1f}s   f{frame_idx}",
         W // 2 - 120, 28, scale=0.6, color=(200, 200, 200), thickness=1)


# ─────────────────────────────────────────────────────────────────────────────
# Main analyzer
# ─────────────────────────────────────────────────────────────────────────────

def detect_bar_y1(model, frame, conf_threshold):
    results = model(frame, verbose=False, conf=conf_threshold)[0]
    boxes   = results.boxes
    if boxes is None or len(boxes) == 0:
        return None
    names = model.names
    best_w, best_y1, best_cx = 0, None, None
    for box in boxes:
        if names[int(box.cls[0])] != "person":
            continue
        x1, y1, x2, _ = box.xyxy[0].tolist()
        w = x2 - x1
        if w > best_w:
            best_w, best_y1, best_cx = w, y1, (x1 + x2) / 2
    return (best_y1, best_cx) if best_y1 is not None else None


def run(args):
    source = args.camera if args.camera is not None else args.video
    cap    = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise FileNotFoundError(f"Cannot open: {source}")

    fps          = cap.get(cv2.CAP_PROP_FPS) or 30.0
    W            = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H            = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))  # 0 for webcam

    px_per_m = None
    if args.bar_weight is not None:
        if args.bar_length_px is not None:
            px_per_m = args.bar_length_px / args.bar_length_m
        elif args.plate_diameter_px is not None:
            px_per_m = args.plate_diameter_px / args.plate_diameter_m
        if px_per_m:
            print(f"[INFO] Physics enabled  — {args.bar_weight} kg  |  {px_per_m:.1f} px/m")
        else:
            print("[WARN] --bar_weight set but no pixel scale provided — velocity only in px/s")

    print(f"[INFO] Source : {source}  ({W}×{H} @ {fps:.0f}fps)")
    print("[INFO] Press Q to quit, SPACE to pause.\n")

    model = YOLO(args.model)

    buf           = RollingBuffer(SMOOTH_WINDOW)
    sm            = PhaseSM()
    vel_history   = deque(maxlen=GRAPH_FRAMES)
    peak_vel      = 0.0
    peak_force    = 0.0
    peak_power    = 0.0

    out = None
    if args.save:
        out_path = Path(args.video).with_stem(Path(args.video).stem + "_live_out") if args.video else Path("live_out.mp4")
        out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
        print(f"[INFO] Saving output → {out_path}")

    frame_idx  = 0
    paused     = False
    frame_dur  = 1.0 / fps

    # Scale for display (keep within screen bounds)
    MAX_DISP_H, MAX_DISP_W = 900, 1200
    scale_h = MAX_DISP_H / H
    scale_w = MAX_DISP_W / W
    disp_scale = min(1.0, scale_h, scale_w)
    disp_w = int(W * disp_scale)
    disp_h = int(H * disp_scale)

    WIN = "Live Bench Press Analyzer  —  Q to quit  SPACE to pause"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, disp_w, disp_h)

    while True:
        t_frame_start = time.time()

        if not paused:
            ret, frame = cap.read()
            if not ret:
                break

            timestamp = frame_idx / fps

            # ── Bar detection ──────────────────────────────────────────────
            det = detect_bar_y1(model, frame, args.conf)
            bar_y = det[0] if det else None

            if bar_y is not None:
                buf.push(bar_y, timestamp)

            smoothed_y = buf.smoothed
            vel_px_s   = buf.velocity_px_s()

            # ── Physics ───────────────────────────────────────────────────
            vel_ms  = 0.0
            force_n = 0.0
            power_w = 0.0
            if px_per_m and smoothed_y is not None:
                vel_ms = -vel_px_s / px_per_m           # upward = positive
                buf.push_vel_ms(vel_ms)
                accel   = buf.acceleration_ms2(fps)
                force_n = args.bar_weight * (accel + 9.81)
                power_w = force_n * max(vel_ms, 0)
                # Update session peaks (concentric only)
                if vel_ms > 0:
                    peak_vel   = max(peak_vel,   vel_ms)
                    peak_force = max(peak_force, force_n)
                    peak_power = max(peak_power, power_w)

            vel_history.append(vel_ms if px_per_m else vel_px_s / 100)

            # ── Phase state machine ───────────────────────────────────────
            state = sm.update(vel_px_s, smoothed_y or 0, timestamp, vel_ms, force_n, power_w)

            # Live descent elapsed time
            desc_elapsed = (timestamp - sm._desc_start_t) if sm.state == PhaseSM.DESCENT and sm._desc_start_t else None

            # ── Draw overlays ─────────────────────────────────────────────
            draw_metrics_panel(frame, H, W, state, vel_ms, force_n, power_w, smoothed_y)
            draw_peaks_panel(frame, H, W, peak_vel, peak_force, peak_power)
            draw_rep_panel(frame, H, W, sm, desc_elapsed)
            draw_velocity_graph(frame, H, W, vel_history, px_per_m)
            draw_timestamp(frame, H, W, frame_idx, fps, total_frames)

            if out:
                out.write(frame)

            display = cv2.resize(frame, (disp_w, disp_h)) if disp_scale < 1.0 else frame
            cv2.imshow(WIN, display)
            frame_idx += 1

        # ── Timing: maintain real-time playback ───────────────────────────
        elapsed   = time.time() - t_frame_start
        wait_ms   = max(1, int((frame_dur - elapsed) * 1000))
        key       = cv2.waitKey(wait_ms) & 0xFF

        if key == ord("q") or key == 27:
            break
        if key == ord(" "):
            paused = not paused

    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    if sm.completed:
        print(f"\n{'═'*52}")
        print(f"  SESSION SUMMARY — {len(sm.completed)} rep(s)")
        print(f"{'═'*52}")
        for r in sm.completed:
            print(f"  Rep {r.rep_num}: {r.total_dur:.2f}s  MCV {r.mcv:.2f} m/s  "
                  f"Peak P {r.peak_power:.0f} W  Peak F {r.peak_force:.0f} N")
        print(f"{'═'*52}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Live Bench Press Analyzer")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--video",  help="Path to video file (e.g. live_video.mp4)")
    src.add_argument("--camera", type=int, help="Webcam index (e.g. 0)")

    p.add_argument("--model",  default="yolov8n.pt")
    p.add_argument("--conf",   type=float, default=0.25)
    p.add_argument("--save",   action="store_true", help="Save annotated output video")

    p.add_argument("--bar_weight",         type=float, default=None, help="Bar weight in kg")
    p.add_argument("--bar_length_px",      type=float, default=None)
    p.add_argument("--bar_length_m",       type=float, default=2.2)
    p.add_argument("--plate_diameter_px",  type=float, default=None)
    p.add_argument("--plate_diameter_m",   type=float, default=0.45)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
