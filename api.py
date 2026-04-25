"""
Bench Press Tracker — REST API
==============================
POST /analyze          Upload a video, receive a job_id immediately.
GET  /jobs/{job_id}    Poll for status + rep stats (JSON).
GET  /jobs/{job_id}/video  Download the annotated video once done.

Run:
    uvicorn api:app --reload
"""

import asyncio
import shutil
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse

from bench_press_tracker import BenchPressTracker

# ─────────────────────────────────────────────────────────────────────────────
# Setup
# ─────────────────────────────────────────────────────────────────────────────

app = FastAPI(title="Bench Press Tracker API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

DEMO_VIDEO = Path("BenchBuddy/uploads/demo.mp4")

# In-memory job store — replace with a DB in production
jobs: dict[str, dict] = {}

# YOLO is CPU-bound; run in a thread pool so the event loop stays free
_executor = ThreadPoolExecutor(max_workers=2)


def _classify(vel: float) -> str:
    if vel >= 0.75: return "good"
    if vel >= 0.50: return "warn"
    return "bad"


def _detect_plate_px_per_m(video_path: Path, plate_diameter_m: float = 0.45) -> Optional[float]:
    """
    Auto-detect weight plate diameter in pixels from the first video frame.
    Camera is positioned at the end of the bar (front/back), so the plates
    appear as large circles. Their vertical pixel diameter = plate_diameter_m.

    Tries progressively more permissive Hough parameters before giving up.
    """
    cap = cv2.VideoCapture(str(video_path))
    ret, frame = cap.read()
    cap.release()
    if not ret:
        return None

    H, W = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # Boost local contrast to help with compressed/dark video
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    gray  = clahe.apply(gray)

    min_r = int(H * 0.07)
    max_r = int(H * 0.45)

    # Try progressively looser param2 (accumulator threshold) until we find circles
    for blur_k, param2 in [(9, 30), (9, 20), (15, 15), (15, 10)]:
        blurred = cv2.GaussianBlur(gray, (blur_k, blur_k), 2)
        circles = cv2.HoughCircles(
            blurred,
            cv2.HOUGH_GRADIENT,
            dp=1,
            minDist=int(W * 0.2),
            param1=50,
            param2=param2,
            minRadius=min_r,
            maxRadius=max_r,
        )
        if circles is not None:
            break

    # Save debug frame showing what was detected (or not)
    debug_frame = frame.copy()
    if circles is not None:
        for cx, cy, r in np.round(circles[0]).astype(int):
            cv2.circle(debug_frame, (cx, cy), r, (0, 255, 0), 3)
            cv2.circle(debug_frame, (cx, cy), 3, (0, 0, 255), -1)
    debug_path = video_path.with_name(video_path.stem + "_plate_debug.jpg")
    cv2.imwrite(str(debug_path), debug_frame)
    print(f"[DEBUG] Plate detection frame saved → {debug_path}")

    if circles is None:
        print("[WARN] Plate auto-detection failed — no circles found.")
        return None

    circles = np.round(circles[0]).astype(int)  # [[cx, cy, r], ...]

    # Prefer one plate per side; fall back to two largest overall
    left  = sorted([c for c in circles if c[0] < W * 0.5],  key=lambda c: -c[2])
    right = sorted([c for c in circles if c[0] >= W * 0.5], key=lambda c: -c[2])

    radii = []
    if left:  radii.append(left[0][2])
    if right: radii.append(right[0][2])
    if not radii:
        radii = sorted([c[2] for c in circles], reverse=True)[:2]

    if not radii:
        return None

    diameter_px = float(np.mean(radii)) * 2
    px_per_m    = diameter_px / plate_diameter_m
    print(f"[INFO] Auto plate detection: diameter={diameter_px:.1f}px → {px_per_m:.1f} px/m")
    return px_per_m


# ─────────────────────────────────────────────────────────────────────────────
# Analysis worker (runs in thread pool)
# ─────────────────────────────────────────────────────────────────────────────

def _run_analysis(
    job_id: str,
    video_path: Path,
    bar_weight_kg: Optional[float],
    bar_length_px: Optional[float],
    bar_length_m: float,
    plate_diameter_px: Optional[float],
    plate_diameter_m: float,
    weight_display: Optional[float],
    unit: str,
):
    jobs[job_id]["status"] = "processing"
    print(f"[DEBUG] bar_weight_kg={bar_weight_kg} plate_diameter_px={plate_diameter_px} plate_diameter_m={plate_diameter_m} bar_length_px={bar_length_px}")
    try:
        tracker = BenchPressTracker(video_path=str(video_path))
        phases = tracker.process()

        physics  = None
        px_per_m = None
        if bar_weight_kg is not None:
            if bar_length_px:
                px_per_m = bar_length_px / bar_length_m
            elif plate_diameter_px:
                px_per_m = plate_diameter_px / plate_diameter_m
            else:
                px_per_m = _detect_plate_px_per_m(video_path, plate_diameter_m)
            if px_per_m:
                physics = tracker.compute_physics(phases, bar_weight_kg, px_per_m)

        tracker.write_annotated_video(phases, physics)
        output_path = video_path.with_stem(video_path.stem + "_tracked")

        # Map phases to reps array for the frontend (one entry per rep)
        full_reps = [p for p in phases if p.phase == "full_rep"]
        ascents   = [p for p in phases if p.phase == "ascent"]
        reps = []
        for i, full_rep in enumerate(full_reps):
            # Per-rep mean concentric velocity from the matching ascent
            asc = ascents[i] if i < len(ascents) else None
            if physics is not None and asc is not None:
                mask = (physics.timestamps >= asc.start_time) & (physics.timestamps <= asc.end_time)
                v_asc = physics.velocity_ms[mask]
                vel = float(np.mean(v_asc)) if len(v_asc) else 0.0
            else:
                vel = physics.mean_concentric_velocity if physics else 0.0
            reps.append({
                "rep": i + 1,
                "vel": round(vel, 3),
                "time": round(full_rep.duration, 2),
                "cls": _classify(vel),
            })

        result: dict = {
            "reps": reps,
            "weight": weight_display,
            "unit": unit,
            "px_per_m": round(px_per_m, 1) if px_per_m else None,
            "phases": [
                {
                    "phase": p.phase,
                    "start_time": round(p.start_time, 3),
                    "end_time": round(p.end_time, 3),
                    "duration": round(p.duration, 3),
                    "pixel_distance": round(p.pixel_distance, 1),
                }
                for p in phases
            ],
        }

        if physics is not None:
            result["physics"] = {
                "bar_mass_kg": physics.bar_mass_kg,
                "px_per_m": round(physics.px_per_m, 1),
                "mean_concentric_velocity": round(physics.mean_concentric_velocity, 3),
                "peak_velocity": round(physics.peak_velocity, 3),
                "peak_force": round(physics.peak_force, 1),
                "peak_power": round(physics.peak_power, 1),
            }

        jobs[job_id].update(
            status="done",
            result=result,
            output_path=str(output_path),
        )

    except Exception as exc:
        jobs[job_id].update(status="failed", error=str(exc))


# ─────────────────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────────────────

@app.get("/")
async def index():
    return FileResponse("BenchBuddy/frontend/benchbuddy.html")


@app.get("/demo", status_code=202)
async def demo(
    bar_weight: float = 40.0,
    plate_diameter_px: float = 168.0,
    unit: str = "kg",
):
    if not DEMO_VIDEO.exists():
        raise HTTPException(status_code=404, detail="Demo video not found")

    job_id = "demo"
    # Re-run if not already done
    if jobs.get(job_id, {}).get("status") != "done":
        jobs[job_id] = {"status": "pending", "result": None, "output_path": None, "error": None}
        loop = asyncio.get_event_loop()
        loop.run_in_executor(
            _executor,
            _run_analysis,
            job_id, DEMO_VIDEO,
            bar_weight, None, 2.2,
            plate_diameter_px, 0.45,
            bar_weight, unit,
        )

    return {"job_id": job_id}


@app.post("/analyze", status_code=202)
async def analyze(
    video: UploadFile = File(...),
    bar_weight: Optional[float] = Form(None),
    bar_length_px: Optional[float] = Form(None),
    bar_length_m: float = Form(2.2),
    plate_diameter_px: Optional[float] = Form(None),
    plate_diameter_m: float = Form(0.45),
    unit: str = Form("kg"),
):
    job_id = str(uuid.uuid4())
    suffix = Path(video.filename).suffix or ".mp4"
    video_path = UPLOAD_DIR / f"{job_id}{suffix}"

    with open(video_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    weight_display = bar_weight
    bar_weight_kg = bar_weight
    if bar_weight is not None and unit == "lbs":
        bar_weight_kg = bar_weight * 0.453592

    jobs[job_id] = {"status": "pending", "result": None, "output_path": None, "error": None}

    loop = asyncio.get_event_loop()
    loop.run_in_executor(
        _executor,
        _run_analysis,
        job_id, video_path,
        bar_weight_kg, bar_length_px, bar_length_m,
        plate_diameter_px, plate_diameter_m,
        weight_display, unit,
    )

    return {"job_id": job_id}


@app.get("/jobs/{job_id}")
async def get_job(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    return {
        "job_id": job_id,
        "status": job["status"],
        "result": job["result"],
        "error": job["error"],
    }


@app.get("/jobs/{job_id}/video")
async def get_job_video(job_id: str):
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail="Job not found")
    if job["status"] != "done":
        raise HTTPException(status_code=400, detail=f"Job not ready (status: {job['status']})")
    output_path = Path(job["output_path"])
    if not output_path.exists():
        raise HTTPException(status_code=404, detail="Output video not found")
    return FileResponse(output_path, media_type="video/mp4", filename=f"{job_id}_tracked.mp4")


@app.get("/video/{job_id}")
async def get_video(job_id: str):
    return await get_job_video(job_id)
