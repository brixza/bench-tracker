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
        velocity   = np.gradient(smoothed_y)  # px/frame

        VELOCITY_THRESHOLD  = 3.0
        SKIP_FRAMES         = 5
        MIN_DESCENT_DURATION = 0.3
        MIN_DESCENT_TRAVEL  = 80.0

        descent_start_idx = None
        bottom_idx = None
        for i in range(max(1, SKIP_FRAMES), len(velocity) - 3):
            if not all(velocity[i:i+3] > VELOCITY_THRESHOLD):
                continue
            candidate_bottom = None
            for j in range(i + 1, len(velocity) - 1):
                if velocity[j] > 0 and velocity[j + 1] < 0:
                    candidate_bottom = j
                    break
            if candidate_bottom is None:
                continue
            duration = ts[candidate_bottom] - ts[i]
            travel   = abs(smoothed_y[candidate_bottom] - smoothed_y[i])
            if duration >= MIN_DESCENT_DURATION and travel >= MIN_DESCENT_TRAVEL:
                descent_start_idx = i
                bottom_idx = candidate_bottom
                break

        ascent_end_idx = None
        if bottom_idx is not None and descent_start_idx is not None:
            bottom_y     = smoothed_y[bottom_idx]
            half_descent = (smoothed_y[bottom_idx] - smoothed_y[descent_start_idx]) * 0.5
            for i in range(bottom_idx + 1, len(velocity) - 1):
                if smoothed_y[i] > bottom_y - half_descent:
                    continue
                if velocity[i] < 0 and velocity[i + 1] > -VELOCITY_THRESHOLD:
                    ascent_end_idx = i + 1
                    break
            if ascent_end_idx is None:
                ascent_end_idx = len(velocity) - 1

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
        if descent_start_idx is not None and bottom_idx is not None:
            results.append(make_result("descent", descent_start_idx, bottom_idx))
        if bottom_idx is not None and ascent_end_idx is not None:
            results.append(make_result("ascent", bottom_idx, ascent_end_idx))
        if descent_start_idx is not None and ascent_end_idx is not None:
            results.append(make_result("full_rep", descent_start_idx, ascent_end_idx))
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
        """Second pass: write video with bar position + physics overlay."""
        out_path = self.video_path.with_stem(self.video_path.stem + "_tracked")
        cap = cv2.VideoCapture(str(self.video_path))
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out = cv2.VideoWriter(str(out_path), fourcc, self.fps, (self.width, self.height))
        print(f"[INFO] Writing annotated video → {out_path}")

        # Build per-frame physics lookup
        phys_by_frame: dict[int, tuple] = {}
        if physics is not None:
            detected = [fd for fd in self.frame_data if fd.bar_y is not None]
            for i, fd in enumerate(detected):
                phys_by_frame[fd.frame_idx] = (
                    physics.velocity_ms[i],
                    physics.force_n[i],
                    physics.power_w[i],
                )

        # Build phase label per frame
        PHASE_COLOR = {
            "descent": (0, 165, 255),   # orange
            "ascent":  (0, 255, 0),     # green
            "full_rep": (0, 0, 255),    # red
        }
        phase_by_frame: dict[int, str] = {}
        for r in results:
            if r.phase == "full_rep":
                continue
            for fi in range(r.start_frame, r.end_frame + 1):
                phase_by_frame[fi] = r.phase

        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            fd = self.frame_data[frame_idx] if frame_idx < len(self.frame_data) else None

            # Bar position
            if fd and fd.bar_y is not None:
                cy = int(fd.bar_y)
                cx = int(fd.bar_x)
                cv2.circle(frame, (cx, cy), 12, (0, 255, 0), 3)
                cv2.line(frame, (0, cy), (self.width, cy), (0, 200, 0), 1)

            # Physics panel (top-left)
            if frame_idx in phys_by_frame:
                v, f, p = phys_by_frame[frame_idx]
                metrics = [
                    (f"Vel:   {v:+.2f} m/s", (0, 255, 255)),
                    (f"Force: {f:.0f} N",     (0, 200, 255)),
                    (f"Power: {p:.0f} W",     (0, 255, 200)),
                ]
                for i, (text, colour) in enumerate(metrics):
                    cv2.putText(frame, text, (10, 70 + i * 36),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.85, colour, 2)

            # Phase label (top-right)
            phase = phase_by_frame.get(frame_idx)
            if phase:
                colour = PHASE_COLOR.get(phase, (255, 255, 255))
                label  = phase.upper()
                (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 3)
                cv2.putText(frame, label, (self.width - tw - 20, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.2, colour, 3)

            # Timestamp footer
            cv2.putText(frame, f"t={frame_idx/self.fps:.2f}s  frame:{frame_idx}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

            out.write(frame)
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
