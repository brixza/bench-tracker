"""
Bench Press Bar Velocity Tracker
=================================
Uses YOLOv8 to detect the barbell in each frame of a video,
tracks vertical position over time, and measures timing, velocity,
force, and power for each phase of the lift.

Requirements:
    pip install ultralytics opencv-python numpy matplotlib

Usage:
    python bench_press_tracker.py --video my_lift.mp4
    python bench_press_tracker.py --video my_lift.mp4 --save_output
    python bench_press_tracker.py --video my_lift.mp4 --bar_weight 60 --bar_length_px 820
    python bench_press_tracker.py --video my_lift.mp4 --bar_weight 60 --plate_diameter_px 210
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
import argparse
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

try:
    from ultralytics import YOLO
except ImportError:
    raise ImportError("Run: pip install ultralytics")


# ─────────────────────────────────────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class FrameData:
    frame_idx: int
    timestamp: float
    bar_y: Optional[float]
    bar_x: Optional[float]
    confidence: float = 0.0


@dataclass
class LiftResult:
    phase: str
    start_frame: int
    end_frame: int
    start_time: float
    end_time: float
    duration: float
    start_y: float
    end_y: float
    pixel_distance: float


@dataclass
class PhysicsMetrics:
    px_per_m: float
    bar_mass_kg: float
    timestamps: np.ndarray
    velocity_ms: np.ndarray       # m/s, positive = upward
    acceleration_ms2: np.ndarray
    force_n: np.ndarray
    power_w: np.ndarray
    # Concentric (ascent) summary
    mean_concentric_velocity: float
    peak_velocity: float
    peak_force: float
    peak_power: float


# ─────────────────────────────────────────────────────────────────────────────
# Core tracker
# ─────────────────────────────────────────────────────────────────────────────

class BenchPressTracker:
    CANDIDATE_CLASSES = {
        "sports ball", "frisbee", "clock", "bottle",
        "cup", "bowl", "donut", "person"
    }

    def __init__(
        self,
        video_path: str,
        model_path: str = "yolov8n.pt",
        conf_threshold: float = 0.25,
        use_custom_model: bool = False,
        save_output: bool = False,
    ):
        self.video_path = Path(video_path)
        self.conf_threshold = conf_threshold
        self.save_output = save_output
        self.use_custom_model = use_custom_model

        print(f"[INFO] Loading model: {model_path}")
        self.model = YOLO(model_path)

        self.fps: float = 30.0
        self.frame_count: int = 0
        self.width: int = 0
        self.height: int = 0
        self.frame_data: list[FrameData] = []

    # ── Detection ─────────────────────────────────────────────────────────

    def _detect_bar(self, frame: np.ndarray, frame_idx: int) -> FrameData:
        results = self.model(frame, verbose=False, conf=self.conf_threshold)[0]
        timestamp = frame_idx / self.fps

        best_box = None
        best_score = -1.0
        boxes = results.boxes

        if boxes is None or len(boxes) == 0:
            return FrameData(frame_idx, timestamp, None, None, 0.0)

        names = self.model.names

        for box in boxes:
            cls_name = names[int(box.cls[0])]
            conf = float(box.conf[0])
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            w, h = x2 - x1, y2 - y1
            cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
            aspect = w / (h + 1e-6)

            score = 0.0
            if self.use_custom_model:
                score = conf * 10
            else:
                if cls_name in self.CANDIDATE_CLASSES and cls_name != "person":
                    score += conf * 5
                    if aspect > 3.0:               score += 3.0
                    elif 0.7 < aspect < 1.4:       score += 2.0
                    if 0.2 < cy / self.height < 0.8: score += 1.0
                    if w / self.width > 0.3:       score += 2.0
                    score += conf

            if score > 0 and score > best_score:
                best_score = score
                best_box = (cx, cy, conf)

        if best_box is not None:
            cx, cy, conf = best_box
            return FrameData(frame_idx, timestamp, cy, cx, conf)

        # Fallback: y1 of widest person box
        best_w, best_y1, best_cx, best_conf = 0, None, None, 0.0
        for box in boxes:
            if names[int(box.cls[0])] != "person":
                continue
            conf = float(box.conf[0])
            x1, y1, x2, _ = box.xyxy[0].tolist()
            w = x2 - x1
            if w > best_w:
                best_w, best_y1, best_cx, best_conf = w, y1, (x1 + x2) / 2, conf

        if best_y1 is not None:
            return FrameData(frame_idx, timestamp, best_y1, best_cx, best_conf)
        return FrameData(frame_idx, timestamp, None, None, 0.0)

    # ── Smoothing & phase detection ────────────────────────────────────────

    def _smooth(self, values: list[float], window: int = 5) -> np.ndarray:
        arr = np.array(values, dtype=float)
        return np.convolve(arr, np.ones(window) / window, mode="same")

    def _detect_phases(self) -> list[LiftResult]:
        detected = [fd for fd in self.frame_data if fd.bar_y is not None]
        if len(detected) < 10:
            print("[WARN] Not enough bar detections to determine phases.")
            return []

        frames = [fd.frame_idx for fd in detected]
        ys     = [fd.bar_y for fd in detected]
        ts     = [fd.timestamp for fd in detected]

        smoothed_y = self._smooth(ys, window=7)
        velocity   = np.gradient(smoothed_y)  # px/frame, positive = bar moving down

        VELOCITY_THRESHOLD   = 3.0
        SKIP_FRAMES          = 5
        MIN_DESCENT_DURATION = 0.3
        MIN_DESCENT_TRAVEL   = 80.0

        def make_result(phase, si, ei):
            return LiftResult(
                phase=phase,
                start_frame=frames[si], end_frame=frames[ei],
                start_time=ts[si], end_time=ts[ei],
                duration=ts[ei] - ts[si],
                start_y=smoothed_y[si], end_y=smoothed_y[ei],
                pixel_distance=abs(smoothed_y[ei] - smoothed_y[si]),
            )

        results: list[LiftResult] = []
        search_from = SKIP_FRAMES

        while search_from < len(velocity) - 5:
            # ── Find next descent start ────────────────────────────────────
            descent_start_idx = None
            for i in range(search_from, len(velocity) - 3):
                if all(velocity[i:i+3] > VELOCITY_THRESHOLD):
                    descent_start_idx = i
                    break

            if descent_start_idx is None:
                break

            # ── Find bottom (velocity crosses + → -) ──────────────────────
            bottom_idx = None
            for j in range(descent_start_idx + 1, len(velocity) - 1):
                if velocity[j] > 0 and velocity[j + 1] < 0:
                    bottom_idx = j
                    break

            if bottom_idx is None:
                break

            # ── Validate descent quality ───────────────────────────────────
            duration = ts[bottom_idx] - ts[descent_start_idx]
            travel   = abs(smoothed_y[bottom_idx] - smoothed_y[descent_start_idx])
            if duration < MIN_DESCENT_DURATION or travel < MIN_DESCENT_TRAVEL:
                search_from = descent_start_idx + 1
                continue

            # ── Find ascent end ────────────────────────────────────────────
            bottom_y     = smoothed_y[bottom_idx]
            half_descent = (smoothed_y[bottom_idx] - smoothed_y[descent_start_idx]) * 0.5
            ascent_end_idx = None
            for i in range(bottom_idx + 1, len(velocity) - 1):
                if smoothed_y[i] > bottom_y - half_descent:
                    continue
                if velocity[i] < 0 and velocity[i + 1] > -VELOCITY_THRESHOLD:
                    ascent_end_idx = i + 1
                    break
            if ascent_end_idx is None:
                ascent_end_idx = len(velocity) - 1

            results.append(make_result("descent",  descent_start_idx, bottom_idx))
            results.append(make_result("ascent",   bottom_idx,        ascent_end_idx))
            results.append(make_result("full_rep", descent_start_idx, ascent_end_idx))

            print(f"[INFO] Rep {len([r for r in results if r.phase=='full_rep'])} detected: "
                  f"{ts[descent_start_idx]:.2f}s → {ts[ascent_end_idx]:.2f}s "
                  f"({ts[ascent_end_idx]-ts[descent_start_idx]:.2f}s)")

            search_from = ascent_end_idx + SKIP_FRAMES

        return results

    # ── Physics ────────────────────────────────────────────────────────────

    def compute_physics(
        self,
        results: list[LiftResult],
        bar_mass_kg: float,
        px_per_m: float,
    ) -> Optional[PhysicsMetrics]:
        detected = [fd for fd in self.frame_data if fd.bar_y is not None]
        if len(detected) < 10:
            return None

        ys = [fd.bar_y for fd in detected]
        ts = np.array([fd.timestamp for fd in detected])
        smoothed_y = self._smooth(ys, window=7)

        # Convert to metres; invert so upward motion = positive velocity
        y_m = -np.array(smoothed_y) / px_per_m
        velocity_ms      = np.gradient(y_m, ts)
        acceleration_ms2 = np.gradient(velocity_ms, ts)

        g = 9.81
        force_n = bar_mass_kg * (acceleration_ms2 + g)
        power_w = force_n * velocity_ms

        ascent = next((r for r in results if r.phase == "ascent"), None)
        if ascent:
            mask     = (ts >= ascent.start_time) & (ts <= ascent.end_time)
            v_asc    = velocity_ms[mask]
            f_asc    = force_n[mask]
            p_asc    = power_w[mask]
            mcv      = float(np.mean(v_asc))  if len(v_asc) else 0.0
            peak_v   = float(np.max(v_asc))   if len(v_asc) else 0.0
            peak_f   = float(np.max(f_asc))   if len(f_asc) else 0.0
            peak_p   = float(np.max(p_asc))   if len(p_asc) else 0.0
        else:
            mcv = peak_v = peak_f = peak_p = 0.0

        return PhysicsMetrics(
            px_per_m=px_per_m,
            bar_mass_kg=bar_mass_kg,
            timestamps=ts,
            velocity_ms=velocity_ms,
            acceleration_ms2=acceleration_ms2,
            force_n=force_n,
            power_w=power_w,
            mean_concentric_velocity=mcv,
            peak_velocity=peak_v,
            peak_force=peak_f,
            peak_power=peak_p,
        )

    # ── Processing ────────────────────────────────────────────────────────

    def process(self) -> list[LiftResult]:
        """First pass: detect bar position in every frame."""
        cap = cv2.VideoCapture(str(self.video_path))
        if not cap.isOpened():
            raise FileNotFoundError(f"Cannot open video: {self.video_path}")

        self.fps         = cap.get(cv2.CAP_PROP_FPS) or 30.0
        self.frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.width       = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        print(f"[INFO] Video: {self.video_path.name}")
        print(f"[INFO] Resolution: {self.width}×{self.height}  |  FPS: {self.fps:.1f}  |  Frames: {self.frame_count}")

        t0 = time.time()
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            fd = self._detect_bar(frame, frame_idx)
            self.frame_data.append(fd)
            frame_idx += 1
            if frame_idx % 30 == 0:
                elapsed = time.time() - t0
                pct = frame_idx / max(self.frame_count, 1) * 100
                print(f"  {pct:.0f}%  frame {frame_idx}/{self.frame_count}  ({elapsed:.1f}s elapsed)")

        cap.release()
        print(f"[INFO] Processing complete in {time.time()-t0:.1f}s")
        return self._detect_phases()

    def write_annotated_video(
        self,
        results: list[LiftResult],
        physics: Optional[PhysicsMetrics],
    ):
        """Second pass: write video with HUD-style overlay matching the BenchBuddy UI."""
        from PIL import Image, ImageDraw, ImageFont

        FONT_DIR = Path(__file__).parent / "assets" / "fonts"
        def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
            path = FONT_DIR / name
            return ImageFont.truetype(str(path), size) if path.exists() else ImageFont.load_default()

        # Colours (RGBA)
        CYAN   = (0,   212, 255, 255)
        ORANGE = (255, 92,  26,  255)
        GREEN  = (0,   255, 136, 255)
        DIM    = (122, 143, 160, 255)
        PANEL  = (15,  20,  25,  200)

        PHASE_COL = {"descent": ORANGE, "ascent": GREEN}

        S = self.height / 1920
        f_big     = _font("BarlowCondensed-Bold.ttf",  int(110 * S))
        f_mono    = _font("ShareTechMono-Regular.ttf", int(44  * S))
        f_mono_sm = _font("ShareTechMono-Regular.ttf", int(32  * S))

        def draw_panel(img: Image.Image, x0, y0, x1, y1):
            overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
            ImageDraw.Draw(overlay).rectangle([x0, y0, x1, y1], fill=PANEL)
            img.alpha_composite(overlay)
            d = ImageDraw.Draw(img)
            d.line([(x0, y0), (x1, y0)], fill=CYAN, width=max(2, int(3 * S)))
            return d

        def draw_hud_corners(draw, x0, y0, x1, y1):
            size = int(50 * S)
            w    = max(2, int(3 * S))
            for px, py, sx, sy in [(x0, y0, 1, 1), (x1, y0, -1, 1),
                                    (x0, y1, 1, -1), (x1, y1, -1, -1)]:
                draw.line([(px, py), (px + sx * size, py)], fill=CYAN, width=w)
                draw.line([(px, py), (px, py + sy * size)], fill=CYAN, width=w)

        # Only show physics inside detected rep phases — idle frames have noisy
        # acceleration (jitter amplified by np.gradient) that produces fake spikes
        rep_frames: set[int] = set()
        for r in results:
            if r.phase in ("descent", "ascent"):
                for fi in range(r.start_frame, r.end_frame + 1):
                    rep_frames.add(fi)

        phys_by_frame: dict[int, tuple] = {}
        if physics is not None:
            detected = [fd for fd in self.frame_data if fd.bar_y is not None]
            for i, fd in enumerate(detected):
                if fd.frame_idx in rep_frames:
                    phys_by_frame[fd.frame_idx] = (
                        float(physics.velocity_ms[i]),
                        float(physics.force_n[i]),
                        float(physics.power_w[i]),
                    )

        # Smoothed metrics — rolling average over 30 frames so numbers are readable
        SMOOTH = 30
        smoothed: dict[int, tuple] = {}
        buf: list[tuple] = []
        for fi in range(self.frame_count):
            if fi in phys_by_frame:
                buf.append(phys_by_frame[fi])
            if buf:
                w = buf[-SMOOTH:]
                smoothed[fi] = tuple(float(np.mean([x[j] for x in w])) for j in range(3))

        # Running peak values (update as new highs are hit during the video)
        run_pv = run_pf = run_pp = 0.0
        running_peaks: list[tuple] = []
        for fi in range(self.frame_count):
            if fi in smoothed:
                v, f, p = smoothed[fi]
                run_pv = max(run_pv, v)
                run_pf = max(run_pf, f)
                run_pp = max(run_pp, p)
            running_peaks.append((run_pv, run_pf, run_pp))

        # Phase lookup
        phase_by_frame: dict[int, str] = {}
        for r in results:
            if r.phase == "full_rep":
                continue
            for fi in range(r.start_frame, r.end_frame + 1):
                phase_by_frame[fi] = r.phase

        # Pre-build graph arrays (all frames) — clamp power to >= 0
        all_power = [max(0.0, phys_by_frame.get(fi, (0, 0, 0))[2]) for fi in range(self.frame_count)]
        all_vel   = [phys_by_frame.get(fi, (0, 0, 0))[0] for fi in range(self.frame_count)]
        # Use 95th percentile to avoid spikes dominating the scale
        non_zero_power = [p for p in all_power if p > 0]
        max_power = float(np.percentile(non_zero_power, 95)) if non_zero_power else 1.0
        non_zero_vel = [abs(v) for v in all_vel if abs(v) > 0.01]
        max_vel = float(np.percentile(non_zero_vel, 95)) if non_zero_vel else 1.0

        out_path = self.video_path.with_stem(self.video_path.stem + "_tracked")
        cap    = cv2.VideoCapture(str(self.video_path))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out    = cv2.VideoWriter(str(out_path), fourcc, self.fps, (self.width, self.height))
        print(f"[INFO] Writing annotated video → {out_path}")

        pad      = int(24  * S)
        graph_h  = int(260 * S)

        # Pre-compute graph x positions (same every frame)
        n = self.frame_count
        gx0, gx1 = pad, self.width - pad
        inner_w  = gx1 - gx0 - int(24 * S)
        graph_xs = [gx0 + int(12 * S) + int(i / max(n - 1, 1) * inner_w) for i in range(n)]

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            fd    = self.frame_data[frame_idx] if frame_idx < len(self.frame_data) else None
            phase = phase_by_frame.get(frame_idx)

            img  = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).convert("RGBA")
            draw = ImageDraw.Draw(img)

            # ── Bar position line ──────────────────────────────────────────
            if fd and fd.bar_y is not None:
                by  = int(fd.bar_y)
                bx  = int(fd.bar_x)
                col = PHASE_COL.get(phase, CYAN)
                draw.line([(0, by), (self.width, by)], fill=(*col[:3], 180), width=max(2, int(3 * S)))
                r = int(18 * S)
                draw.ellipse([(bx - r, by - r), (bx + r, by + r)],
                             outline=col, width=max(2, int(3 * S)))

            # ── Left metrics panel ─────────────────────────────────────────
            pw = int(440 * S)
            ph = int(300 * S)
            draw = draw_panel(img, pad, pad, pad + pw, pad + ph)

            phase_col = PHASE_COL.get(phase, DIM) if phase else DIM
            draw.text((pad + int(20 * S), pad + int(8 * S)),
                      phase.upper() if phase else "IDLE",
                      font=f_big, fill=phase_col)

            sm = smoothed.get(frame_idx)
            if sm:
                v, f, p = sm
                y = pad + int(120 * S)
                for label, val, col in [
                    ("VEL",   f"{v:+.2f} m/s", CYAN),
                    ("FORCE", f"{f:.0f} N",     (*CYAN[:3], 200)),
                    ("POWER", f"{p:.0f} W",     (*GREEN[:3], 200)),
                ]:
                    draw.text((pad + int(20 * S), y),
                              label, font=f_mono_sm, fill=DIM)
                    draw.text((pad + int(20 * S), y + int(26 * S)),
                              val, font=f_mono, fill=col)
                    y += int(80 * S)

            # ── Peak values panel (top-right) ─────────────────────────────
            pk_pv, pk_pf, pk_pp = running_peaks[frame_idx] if frame_idx < len(running_peaks) else (0.0, 0.0, 0.0)
            ppw = int(380 * S)
            pph = int(300 * S)
            px0 = self.width - pad - ppw
            draw = draw_panel(img, px0, pad, self.width - pad, pad + pph)
            draw.text((px0 + int(20 * S), pad + int(8 * S)),
                      "PEAK", font=f_big, fill=CYAN)
            y = pad + int(120 * S)
            for label, val, col in [
                ("VEL",   f"{pk_pv:.2f} m/s", CYAN),
                ("FORCE", f"{pk_pf:.0f} N",   (*CYAN[:3], 200)),
                ("POWER", f"{pk_pp:.0f} W",   (*GREEN[:3], 200)),
            ]:
                draw.text((px0 + int(20 * S), y),
                          label, font=f_mono_sm, fill=DIM)
                draw.text((px0 + int(20 * S), y + int(26 * S)),
                          val, font=f_mono, fill=col)
                y += int(80 * S)

            # ── Timestamp (below peak panel) ───────────────────────────────
            ts_str = f"t={frame_idx / self.fps:.2f}s"
            tw = draw.textlength(ts_str, font=f_mono_sm)
            draw.text((self.width - tw - pad, pad + pph + int(8 * S)),
                      ts_str, font=f_mono_sm, fill=DIM)

            # ── Power curve graph (bottom) ─────────────────────────────────
            gy0 = self.height - graph_h - pad
            gy1 = self.height - pad
            draw = draw_panel(img, gx0, gy0, gx1, gy1)

            draw.text((gx0 + int(12 * S), gy0 + int(10 * S)),
                      "POWER CURVE  (W)", font=f_mono_sm, fill=DIM)

            inner_h = graph_h - int(70 * S)
            zero_y  = gy0 + int(55 * S) + inner_h

            # Zero baseline
            draw.line([(gx0 + int(12 * S), zero_y), (gx1 - int(12 * S), zero_y)],
                      fill=(*DIM[:3], 60), width=1)

            # Build graph points
            pts_power, pts_vel = [], []
            for i in range(n):
                x  = graph_xs[i]
                py = zero_y - int((all_power[i] / max_power) * inner_h * 0.88)
                vy = zero_y - int((all_vel[i]   / max_vel)   * inner_h * 0.88)
                pts_power.append((x, py))
                pts_vel.append((x, vy))

            # Only draw up to current frame
            visible = min(frame_idx + 1, n)

            # Velocity (dim, behind power)
            for i in range(1, visible):
                draw.line([pts_vel[i - 1], pts_vel[i]],
                          fill=(*CYAN[:3], 80), width=max(2, int(3 * S)))

            # Power curve
            for i in range(1, visible):
                draw.line([pts_power[i - 1], pts_power[i]],
                          fill=ORANGE, width=max(3, int(5 * S)))

            # Current position marker
            if frame_idx < n:
                cx = graph_xs[frame_idx]
                draw.line([(cx, gy0 + int(45 * S)), (cx, gy1 - int(8 * S))],
                          fill=(*CYAN[:3], 200), width=max(1, int(2 * S)))

            # ── HUD corner brackets ────────────────────────────────────────
            margin = int(20 * S)
            draw_hud_corners(draw, margin, margin,
                             self.width - margin, self.height - margin)

            rgb = img.convert("RGB")
            out.write(cv2.cvtColor(np.array(rgb), cv2.COLOR_RGB2BGR))
            frame_idx += 1

        cap.release()
        out.release()
        print(f"[INFO] Saved → {out_path}")

    # ── Reporting ──────────────────────────────────────────────────────────

    def print_results(self, results: list[LiftResult], physics: Optional[PhysicsMetrics] = None):
        print("\n" + "═" * 62)
        print("  BENCH PRESS TIMING RESULTS")
        print("═" * 62)
        for r in results:
            print(f"\n  Phase       : {r.phase.upper()}")
            print(f"  Start time  : {r.start_time:.3f}s  ({r.start_time*1000:.0f}ms)  frame {r.start_frame}")
            print(f"  End time    : {r.end_time:.3f}s  ({r.end_time*1000:.0f}ms)  frame {r.end_frame}")
            print(f"  Duration    : {r.duration:.3f}s  ({r.duration*1000:.0f}ms)")
            print(f"  Pixel travel: {r.pixel_distance:.1f}px")
            if physics is not None:
                dist_m = r.pixel_distance / physics.px_per_m
                print(f"  Distance    : {dist_m:.3f} m")

        print("\n" + "═" * 62)
        total = next((r for r in results if r.phase == "full_rep"), None)
        if total:
            print(f"  TOTAL REP TIME: {total.duration:.3f}s  ({total.duration*1000:.0f}ms)")

        if physics is not None:
            print()
            print("  PHYSICS SUMMARY  (concentric / ascent phase)")
            print(f"  Scale           : {physics.px_per_m:.1f} px/m")
            print(f"  Bar mass        : {physics.bar_mass_kg:.1f} kg")
            print(f"  Mean velocity   : {physics.mean_concentric_velocity:.2f} m/s  (MCV)")
            print(f"  Peak velocity   : {physics.peak_velocity:.2f} m/s")
            print(f"  Peak force      : {physics.peak_force:.0f} N  ({physics.peak_force/9.81:.1f} kg)")
            print(f"  Peak power      : {physics.peak_power:.0f} W")

        print("═" * 62 + "\n")

    def plot_trajectory(
        self,
        results: list[LiftResult],
        physics: Optional[PhysicsMetrics] = None,
    ):
        detected = [fd for fd in self.frame_data if fd.bar_y is not None]
        if not detected:
            print("[WARN] No bar positions to plot.")
            return

        ts_all       = [fd.timestamp for fd in detected]
        ys_all       = [fd.bar_y for fd in detected]
        smoothed_all = self._smooth(ys_all, window=7)

        TRIM = 5
        ts       = ts_all[TRIM:-TRIM]
        ys       = ys_all[TRIM:-TRIM]
        smoothed = smoothed_all[TRIM:-TRIM]

        ref_y         = detected[0].bar_y
        ys_up         = [ref_y - y for y in ys]
        smoothed_up   = [ref_y - y for y in smoothed]

        colors = {"descent": "orange", "ascent": "green", "full_rep": "red"}

        if physics is not None:
            fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
            fig.suptitle("Bench Press – Bar Trajectory & Physics", fontsize=13)
        else:
            fig, ax1 = plt.subplots(figsize=(12, 5))
            ax1.set_title("Bench Press – Bar Trajectory")

        # ── Top panel: position ──────────────────────────────────────────
        ax1.plot(ts, ys_up, alpha=0.3, color="steelblue", label="Raw position")
        ax1.plot(ts, smoothed_up, color="steelblue", linewidth=2, label="Smoothed")
        ax1.set_ylabel("Bar height (px above start)")

        y_label_pos = ax1.get_ylim()[0]
        for r in results:
            c = colors.get(r.phase, "purple")
            ax1.axvspan(r.start_time, r.end_time, alpha=0.15, color=c,
                        label=f"{r.phase} ({r.duration:.2f}s)")
            mid = (r.start_time + r.end_time) / 2
            ax1.text(mid, y_label_pos, f"{r.duration:.2f}s",
                     ha="center", va="bottom", color=c, fontsize=9, fontweight="bold")

        ax1.legend(loc="upper right", fontsize=8)

        # ── Bottom panel: velocity & power ───────────────────────────────
        if physics is not None:
            ts_ph = physics.timestamps[TRIM:-TRIM]
            vel   = physics.velocity_ms[TRIM:-TRIM]
            pwr   = physics.power_w[TRIM:-TRIM]

            ax2_twin = ax2.twinx()
            ax2.plot(ts_ph, vel, color="darkorange", linewidth=2, label="Velocity (m/s)")
            ax2.axhline(0, color="gray", linewidth=0.8, linestyle="--")
            ax2_twin.plot(ts_ph, pwr, color="mediumseagreen", linewidth=2,
                          linestyle="--", label="Power (W)")

            for r in results:
                c = colors.get(r.phase, "purple")
                ax2.axvspan(r.start_time, r.end_time, alpha=0.10, color=c)

            ax2.set_xlabel("Time (s)")
            ax2.set_ylabel("Velocity (m/s)", color="darkorange")
            ax2_twin.set_ylabel("Power (W)", color="mediumseagreen")
            ax2.tick_params(axis="y", labelcolor="darkorange")
            ax2_twin.tick_params(axis="y", labelcolor="mediumseagreen")

            lines1, labels1 = ax2.get_legend_handles_labels()
            lines2, labels2 = ax2_twin.get_legend_handles_labels()
            ax2.legend(lines1 + lines2, labels1 + labels2, loc="upper right", fontsize=8)

            # Annotate MCV
            ascent = next((r for r in results if r.phase == "ascent"), None)
            if ascent:
                ax2.annotate(
                    f"MCV {physics.mean_concentric_velocity:.2f} m/s",
                    xy=((ascent.start_time + ascent.end_time) / 2,
                        physics.mean_concentric_velocity),
                    xytext=(0, 18), textcoords="offset points",
                    ha="center", fontsize=8, color="darkorange",
                    arrowprops=dict(arrowstyle="-", color="darkorange", lw=0.8),
                )
        else:
            ax1.set_xlabel("Time (s)")

        plt.tight_layout()
        plot_path = Path(self.video_path).with_suffix(".png")
        plt.savefig(plot_path, dpi=150)
        print(f"[INFO] Trajectory plot saved → {plot_path}")
        plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(description="Bench Press Bar Timing & Physics Tracker")
    p.add_argument("--video",     required=True)
    p.add_argument("--model",     default="yolov8n.pt")
    p.add_argument("--conf",      type=float, default=0.25)
    p.add_argument("--custom_model", action="store_true")
    p.add_argument("--save_output",  action="store_true",
                   help="Write annotated video with per-frame metrics overlay")

    # Physics args
    p.add_argument("--bar_weight",       type=float, default=None,
                   help="Total loaded bar weight in kg (enables force/power output)")
    p.add_argument("--bar_length_px",    type=float, default=None,
                   help="Pixel width of the full bar in the video (for px/m scale)")
    p.add_argument("--bar_length_m",     type=float, default=2.2,
                   help="Physical bar length in metres (default: 2.2)")
    p.add_argument("--plate_diameter_px", type=float, default=None,
                   help="Pixel diameter of a weight plate in the video (for px/m scale)")
    p.add_argument("--plate_diameter_m",  type=float, default=0.45,
                   help="Physical plate diameter in metres (default: 0.45)")
    return p.parse_args()


def _resolve_px_per_m(args) -> Optional[float]:
    """Compute px/m from whichever reference the user provided."""
    estimates = []
    if args.bar_length_px is not None:
        estimates.append(args.bar_length_px / args.bar_length_m)
        print(f"[INFO] Scale from bar length : {args.bar_length_px:.0f}px / {args.bar_length_m}m"
              f" = {estimates[-1]:.1f} px/m")
    if args.plate_diameter_px is not None:
        estimates.append(args.plate_diameter_px / args.plate_diameter_m)
        print(f"[INFO] Scale from plate diam : {args.plate_diameter_px:.0f}px / {args.plate_diameter_m}m"
              f" = {estimates[-1]:.1f} px/m")
    if not estimates:
        return None
    avg = float(np.mean(estimates))
    if len(estimates) > 1:
        print(f"[INFO] Scale averaged        : {avg:.1f} px/m")
    return avg


def main():
    args = parse_args()

    tracker = BenchPressTracker(
        video_path=args.video,
        model_path=args.model,
        conf_threshold=args.conf,
        use_custom_model=args.custom_model,
        save_output=args.save_output,
    )

    results = tracker.process()

    # Physics
    physics = None
    if args.bar_weight is not None:
        px_per_m = _resolve_px_per_m(args)
        if px_per_m is None:
            print("[WARN] --bar_weight given but no pixel scale provided.")
            print("       Pass --bar_length_px or --plate_diameter_px to enable physics.")
            print("       Tip: run find_bar.py to see a ruler-annotated frame and measure.")
        else:
            physics = tracker.compute_physics(results, args.bar_weight, px_per_m)

    tracker.print_results(results, physics)

    if args.save_output:
        tracker.write_annotated_video(results, physics)

    tracker.plot_trajectory(results, physics)


if __name__ == "__main__":
    main()
