"""
Webcam Bench Press Analyzer
=============================
Built for live camera input (MacBook Pro or any webcam).
YOLO runs in a background thread so the display never blocks —
the overlay updates at full camera frame rate with the latest detection.

Usage:
    python webcam_analyzer.py --bar_weight 40 --bar_length_px 823
    python webcam_analyzer.py --bar_weight 40 --bar_length_px 823 --camera 1
    python webcam_analyzer.py --bar_weight 40 --bar_length_px 823 --save

macOS note:
    First run may trigger a camera permission prompt.
    If the window is black, go to System Settings → Privacy → Camera and allow Terminal/Python.
"""

import cv2
import numpy as np
import argparse
import time
import threading
import queue
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Run: pip install ultralytics")


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

SMOOTH_WINDOW      = 7
VELOCITY_THRESHOLD = 90     # px/s  (≈ 3 px/frame at 30 fps)
CONFIRM_FRAMES     = 3
MIN_DESCENT_TRAVEL = 60     # px — lower than file version; webcam framing varies
GRAPH_FRAMES       = 90     # ~3 seconds of velocity history


# ─────────────────────────────────────────────────────────────────────────────
# YOLO background thread
# ─────────────────────────────────────────────────────────────────────────────

class YOLOWorker(threading.Thread):
    """
    Runs YOLO on a background thread so the display loop never stalls.
    Frames are submitted via submit(); only the latest frame is processed
    (old ones are dropped when the queue is full).
    """

    def __init__(self, model_path: str, conf: float):
        super().__init__(daemon=True)
        self._model    = YOLO(model_path)
        self._conf     = conf
        self._q: queue.Queue = queue.Queue(maxsize=1)
        self._lock     = threading.Lock()
        self._result   = {"bar_y": None, "bar_x": None, "ts": 0.0}
        self._stop     = threading.Event()
        self.fps_avg   = 0.0          # detection fps (diagnostic)
        self._t_last   = time.time()

    def submit(self, frame: np.ndarray, ts: float):
        """Non-blocking put — drops old frame if queue is full."""
        try:
            self._q.put_nowait((frame, ts))
        except queue.Full:
            pass

    @property
    def result(self) -> dict:
        with self._lock:
            return dict(self._result)

    def stop(self):
        self._stop.set()

    def run(self):
        while not self._stop.is_set():
            try:
                frame, ts = self._q.get(timeout=0.1)
            except queue.Empty:
                continue

            det = self._detect(frame)
            with self._lock:
                self._result["bar_y"] = det[0] if det else None
                self._result["bar_x"] = det[1] if det else None
                self._result["ts"]    = ts

            now = time.time()
            dt  = now - self._t_last
            self.fps_avg = 0.9 * self.fps_avg + 0.1 * (1.0 / dt) if dt > 0 else self.fps_avg
            self._t_last = now

    def _detect(self, frame):
        results = self._model(frame, verbose=False, conf=self._conf)[0]
        boxes   = results.boxes
        if boxes is None or len(boxes) == 0:
            return None
        names   = self._model.names
        best_w, best_y1, best_cx = 0, None, None
        for box in boxes:
            if names[int(box.cls[0])] != "person":
                continue
            x1, y1, x2, _ = box.xyxy[0].tolist()
            w = x2 - x1
            if w > best_w:
                best_w, best_y1, best_cx = w, y1, (x1 + x2) / 2
        return (best_y1, best_cx) if best_y1 is not None else None


# ─────────────────────────────────────────────────────────────────────────────
# Rolling buffer — causal smoothing + velocity + acceleration
# ─────────────────────────────────────────────────────────────────────────────

class RollingBuffer:
    def __init__(self, window: int = SMOOTH_WINDOW):
        self.window   = window
        self._ys: deque = deque(maxlen=window * 4)
        self._ts: deque = deque(maxlen=window * 4)
        self._vel_ms: deque = deque(maxlen=window * 4)

    def push(self, y: float, t: float):
        self._ys.append(y)
        self._ts.append(t)

    def push_vel(self, v: float):
        self._vel_ms.append(v)

    @property
    def smoothed(self) -> Optional[float]:
        if not self._ys:
            return None
        return float(np.mean(list(self._ys)[-self.window:]))

    def velocity_px_s(self) -> float:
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

    def acceleration_ms2(self) -> float:
        n = len(self._vel_ms)
        if n < SMOOTH_WINDOW:
            return 0.0
        vals = list(self._vel_ms)
        w    = self.window
        sm   = [float(np.mean(vals[max(0, i - w + 1): i + 1])) for i in range(max(0, n - w - 1), n)]
        ts   = list(self._ts)[max(0, len(self._ts) - len(sm)):]
        if len(sm) < 2 or len(ts) < 2:
            return 0.0
        dt = ts[-1] - ts[-2]
        return (sm[-1] - sm[-2]) / dt if dt > 0 else 0.0


# ─────────────────────────────────────────────────────────────────────────────
# Phase state machine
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


class PhaseSM:
    IDLE = "IDLE"; DESCENT = "DESCENT"; ASCENT = "ASCENT"

    def __init__(self):
        self.state          = self.IDLE
        self._confirm       = 0
        self.rep_num        = 0
        self._desc_start_t  = None
        self._desc_start_y  = None
        self._bottom_t      = None
        self._asc_vs        = []
        self._asc_fs        = []
        self._asc_ps        = []
        self.completed: list[RepStats] = []

    def update(self, vel_px_s, smoothed_y, ts, vel_ms, force_n, power_w) -> str:
        if self.state == self.ASCENT and vel_ms > 0:
            self._asc_vs.append(vel_ms)
            self._asc_fs.append(force_n)
            self._asc_ps.append(power_w)

        if self.state == self.IDLE:
            if vel_px_s > VELOCITY_THRESHOLD:
                self._confirm += 1
                if self._confirm >= CONFIRM_FRAMES:
                    self.state = self.DESCENT
                    self._desc_start_t = ts
                    self._desc_start_y = smoothed_y
                    self._confirm = 0
            else:
                self._confirm = 0

        elif self.state == self.DESCENT:
            if vel_px_s < -VELOCITY_THRESHOLD:
                travel = abs(smoothed_y - (self._desc_start_y or smoothed_y))
                if travel >= MIN_DESCENT_TRAVEL:
                    self._bottom_t = ts
                    self.state = self.ASCENT
                    self._asc_vs = []; self._asc_fs = []; self._asc_ps = []
                    self._confirm = 0
                else:
                    self.state = self.IDLE; self._confirm = 0

        elif self.state == self.ASCENT:
            if abs(vel_px_s) < VELOCITY_THRESHOLD:
                self._confirm += 1
                if self._confirm >= CONFIRM_FRAMES:
                    self._finish_rep(ts)
                    self.state = self.IDLE; self._confirm = 0
            else:
                self._confirm = 0

        return self.state

    def _finish_rep(self, end_t):
        self.rep_num += 1
        desc = (self._bottom_t - self._desc_start_t) if self._bottom_t and self._desc_start_t else 0.0
        asc  = (end_t - self._bottom_t) if self._bottom_t else 0.0
        mcv    = float(np.mean(self._asc_vs))  if self._asc_vs else 0.0
        peak_v = float(np.max(self._asc_vs))   if self._asc_vs else 0.0
        peak_f = float(np.max(self._asc_fs))   if self._asc_fs else 0.0
        peak_p = float(np.max(self._asc_ps))   if self._asc_ps else 0.0
        r = RepStats(self.rep_num, desc, asc, mcv, peak_v, peak_f, peak_p)
        self.completed.append(r)
        print(f"\n  ── Rep {r.rep_num} ──────────────────────────────────")
        print(f"     Descent {r.descent_dur:.2f}s  Ascent {r.ascent_dur:.2f}s  Total {r.total_dur:.2f}s")
        print(f"     MCV {r.mcv:.2f} m/s   Peak vel {r.peak_velocity:.2f} m/s")
        print(f"     Peak force {r.peak_force:.0f} N   Peak power {r.peak_power:.0f} W")


# ─────────────────────────────────────────────────────────────────────────────
# Drawing
# ─────────────────────────────────────────────────────────────────────────────

PHASE_COLOR = {
    "IDLE":    (160, 160, 160),
    "DESCENT": (0,   165, 255),
    "ASCENT":  (0,   230,  80),
}


def _put(frame, text, x, y, scale=0.7, color=(255, 255, 255), thickness=2):
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                scale, color, thickness, cv2.LINE_AA)


def _panel(frame, x0, y0, x1, y1, alpha=0.55):
    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x1, y1), (0, 0, 0), -1)
    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)


def draw_left_panel(frame, H, W, state, vel_ms, force_n, power_w, bar_y, det_fps):
    pw = 260
    _panel(frame, 0, 0, pw, 185)
    col = PHASE_COLOR.get(state, (200, 200, 200))
    _put(frame, state, 10, 35, scale=1.0, color=col, thickness=3)
    _put(frame, f"Vel:   {vel_ms:+.2f} m/s", 10,  75, color=(0, 255, 255))
    _put(frame, f"Force: {force_n:.0f} N",    10, 110, color=(0, 200, 255))
    _put(frame, f"Power: {power_w:.0f} W",    10, 145, color=(0, 255, 200))
    _put(frame, f"det {det_fps:.0f} fps",     10, 175, scale=0.45,
         color=(120, 120, 120), thickness=1)

    if bar_y is not None:
        cy = int(bar_y)
        cv2.line(frame, (0, cy), (W, cy), (0, 220, 0), 2)


def draw_peaks_panel(frame, H, W, pv, pf, pp):
    pw = 260
    _panel(frame, W - pw, 0, W, 130)
    _put(frame, "SESSION PEAKS", W - pw + 10, 28, scale=0.55,
         color=(180, 180, 180), thickness=1)
    _put(frame, f"Vel:   {pv:.2f} m/s",  W - pw + 10,  60, color=(0, 255, 255), scale=0.7)
    _put(frame, f"Force: {pf:.0f} N",    W - pw + 10,  90, color=(0, 200, 255), scale=0.7)
    _put(frame, f"Power: {pp:.0f} W",    W - pw + 10, 120, color=(0, 255, 200), scale=0.7)


def draw_rep_panel(frame, H, W, sm, desc_elapsed):
    ph, pw = 145, 340
    _panel(frame, W - pw, H - ph, W, H)
    rep_label = f"Rep {sm.rep_num + (1 if sm.state != 'IDLE' else 0)}"
    _put(frame, rep_label, W - pw + 10, H - ph + 30, scale=1.0, thickness=2)
    if sm.state == "DESCENT" and desc_elapsed is not None:
        _put(frame, f"  {desc_elapsed:.1f}s",
             W - pw + 130, H - ph + 30, color=PHASE_COLOR["DESCENT"])
    if sm.completed:
        r = sm.completed[-1]
        _put(frame, f"Last rep #{r.rep_num}",
             W - pw + 10, H - ph + 62, scale=0.60, color=(200, 200, 200))
        _put(frame, f"  {r.descent_dur:.2f}s dn  {r.ascent_dur:.2f}s up  {r.total_dur:.2f}s",
             W - pw + 10, H - ph + 88, scale=0.55, color=(170, 170, 170))
        _put(frame, f"  MCV {r.mcv:.2f} m/s   Peak P {r.peak_power:.0f} W",
             W - pw + 10, H - ph + 113, scale=0.55, color=(170, 170, 170))
        _put(frame, f"  Peak F {r.peak_force:.0f} N   Peak V {r.peak_velocity:.2f} m/s",
             W - pw + 10, H - ph + 138, scale=0.55, color=(170, 170, 170))


def draw_velocity_graph(frame, H, W, vel_history):
    gh, gw = 110, 300
    gx, gy = 0, H - gh
    _panel(frame, gx, gy, gx + gw, H)
    _put(frame, "vel (m/s)", gx + 4, gy + 16, scale=0.42,
         color=(130, 130, 130), thickness=1)

    if len(vel_history) < 2:
        return
    vals  = list(vel_history)
    vmax  = max(max(abs(v) for v in vals), 0.3)
    mid_y = gy + gh // 2
    cv2.line(frame, (gx, mid_y), (gx + gw, mid_y), (70, 70, 70), 1)
    pts = []
    for i, v in enumerate(vals):
        x = gx + int(i / max(GRAPH_FRAMES - 1, 1) * (gw - 4)) + 2
        y = mid_y - int(v / vmax * (gh // 2 - 8))
        pts.append((x, y))
    for i in range(1, len(pts)):
        col = (0, 220, 70) if vals[i] > 0 else (0, 165, 255)
        cv2.line(frame, pts[i - 1], pts[i], col, 2)


def draw_hud(frame, H, W, ts, cam_fps):
    _put(frame, f"t={ts:.1f}s   cam {cam_fps:.0f}fps",
         W // 2 - 100, 28, scale=0.55, color=(190, 190, 190), thickness=1)


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def open_camera(index: int) -> cv2.VideoCapture:
    # Try AVFoundation backend first (macOS native, best performance)
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if cap.isOpened():
        return cap
    # Fallback to default backend
    cap = cv2.VideoCapture(index)
    if cap.isOpened():
        return cap
    raise RuntimeError(f"Could not open camera {index}. "
                       "Check System Settings → Privacy → Camera.")


def run(args):
    px_per_m = None
    if args.bar_weight is not None:
        if args.bar_length_px:
            px_per_m = args.bar_length_px / args.bar_length_m
        elif args.plate_diameter_px:
            px_per_m = args.plate_diameter_px / args.plate_diameter_m
        if px_per_m:
            print(f"[INFO] Physics on — {args.bar_weight} kg | {px_per_m:.1f} px/m")
        else:
            print("[WARN] No pixel scale — velocity shown in px/s only. "
                  "Add --bar_length_px or --plate_diameter_px.")

    print(f"[INFO] Opening camera {args.camera}...")
    cap = open_camera(args.camera)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH,  1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS,         30)
    cap.set(cv2.CAP_PROP_BUFFERSIZE,  1)   # minimise latency

    W   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    print(f"[INFO] Camera {W}×{H} @ {fps:.0f}fps")
    print("[INFO] Press Q to quit, SPACE to pause.\n")

    # Start YOLO thread
    worker = YOLOWorker(args.model, args.conf)
    worker.start()

    out = None
    if args.save:
        out_path = Path(f"webcam_session_{int(time.time())}.mp4")
        out = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"),
                              fps, (W, H))
        print(f"[INFO] Recording → {out_path}")

    buf         = RollingBuffer(SMOOTH_WINDOW)
    sm          = PhaseSM()
    vel_history = deque(maxlen=GRAPH_FRAMES)
    peak_vel = peak_force = peak_power = 0.0

    t_start    = time.time()
    paused     = False
    frame_idx  = 0
    cam_fps    = fps
    t_fps      = time.time()

    WIN = "Bench Press — Live  |  Q quit  SPACE pause"
    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WIN, min(W, 1280), min(H, 800))

    while True:
        if not paused:
            ret, frame = cap.read()
            if not ret:
                print("[WARN] Lost camera feed.")
                break

            ts = time.time() - t_start

            # Submit to YOLO thread (non-blocking)
            worker.submit(frame, ts)

            # Read latest detection result
            res   = worker.result
            bar_y = res["bar_y"]
            bar_x = res["bar_x"]

            if bar_y is not None:
                buf.push(bar_y, ts)

            smoothed_y = buf.smoothed
            vel_px_s   = buf.velocity_px_s()

            # Physics
            vel_ms = force_n = power_w = 0.0
            if px_per_m and smoothed_y is not None:
                vel_ms  = -vel_px_s / px_per_m
                buf.push_vel(vel_ms)
                accel   = buf.acceleration_ms2()
                force_n = args.bar_weight * (accel + 9.81)
                power_w = force_n * max(vel_ms, 0)
                if vel_ms > 0:
                    peak_vel   = max(peak_vel,   vel_ms)
                    peak_force = max(peak_force, force_n)
                    peak_power = max(peak_power, power_w)

            vel_history.append(vel_ms if px_per_m else vel_px_s / 100)

            state = sm.update(vel_px_s, smoothed_y or 0, ts, vel_ms, force_n, power_w)

            desc_elapsed = (ts - sm._desc_start_t) if sm.state == "DESCENT" and sm._desc_start_t else None

            # Camera fps
            frame_idx += 1
            now = time.time()
            if now - t_fps >= 1.0:
                cam_fps = frame_idx / (now - t_fps + 1e-6)
                frame_idx = 0
                t_fps = now

            # Draw
            draw_left_panel(frame, H, W, state, vel_ms, force_n, power_w, smoothed_y, worker.fps_avg)
            draw_peaks_panel(frame, H, W, peak_vel, peak_force, peak_power)
            draw_rep_panel(frame, H, W, sm, desc_elapsed)
            draw_velocity_graph(frame, H, W, vel_history)
            draw_hud(frame, H, W, ts, cam_fps)

            if out:
                out.write(frame)

            cv2.imshow(WIN, frame)

        key = cv2.waitKey(1) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord(" "):
            paused = not paused

    worker.stop()
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()

    if sm.completed:
        print(f"\n{'═' * 52}")
        print(f"  SESSION SUMMARY — {len(sm.completed)} rep(s)")
        print(f"{'═' * 52}")
        for r in sm.completed:
            print(f"  Rep {r.rep_num}: {r.total_dur:.2f}s  MCV {r.mcv:.2f} m/s  "
                  f"Peak P {r.peak_power:.0f} W  Peak F {r.peak_force:.0f} N")
        print(f"{'═' * 52}\n")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Live Webcam Bench Press Analyzer")
    p.add_argument("--camera",            type=int,   default=0,
                   help="Camera index (default 0 = built-in MacBook webcam)")
    p.add_argument("--model",             default="yolov8n.pt")
    p.add_argument("--conf",              type=float, default=0.25)
    p.add_argument("--save",              action="store_true",
                   help="Record the annotated session to a timestamped mp4")
    p.add_argument("--bar_weight",        type=float, default=None,
                   help="Total bar weight in kg")
    p.add_argument("--bar_length_px",     type=float, default=None,
                   help="Pixel width of the bar in frame (from find_bar.py --measure)")
    p.add_argument("--bar_length_m",      type=float, default=2.2)
    p.add_argument("--plate_diameter_px", type=float, default=None)
    p.add_argument("--plate_diameter_m",  type=float, default=0.45)
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
