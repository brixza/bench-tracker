"""
BenchBuddy FastAPI backend
===========================
Run:
    uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
"""

import os
import shutil
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from backend.bar_detector import analyse

# ── Dirs (override via env vars for cloud deployment) ─────────────────────────
UPLOAD_DIR = Path(os.getenv("UPLOAD_DIR", "uploads"))
OUTPUT_DIR = Path(os.getenv("OUTPUT_DIR", "outputs"))
MODEL_PATH = os.getenv("MODEL_PATH", "yolov8n.pt")

UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


# ── App ───────────────────────────────────────────────────────────────────────
app = FastAPI(title="BenchBuddy", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Auto-increment upload filename ────────────────────────────────────────────
def _next_upload(suffix: str) -> Path:
    i = 1
    while True:
        p = UPLOAD_DIR / f"session_{i:03d}{suffix}"
        if not p.exists():
            return p
        i += 1


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/analyse")
async def analyse_video(
    video: UploadFile = File(...),
    bar_weight: float = Form(None),
    unit: str        = Form("kg"),
    bar_length_px: float = Form(None),
    bar_length_m:  float = Form(2.2),
):
    # Save upload
    suffix      = Path(video.filename).suffix or ".mp4"
    upload_path = _next_upload(suffix)
    with open(upload_path, "wb") as f:
        shutil.copyfileobj(video.file, f)

    # Convert weight to kg if needed
    weight_kg = bar_weight
    if unit == "lbs" and bar_weight is not None:
        weight_kg = bar_weight * 0.453592

    # Resolve pixel scale
    px_per_m = None
    if bar_length_px is not None:
        px_per_m = bar_length_px / bar_length_m

    # Run analysis
    result = analyse(
        video_path=upload_path,
        bar_weight_kg=weight_kg,
        px_per_m=px_per_m,
        output_dir=OUTPUT_DIR,
        model_path=MODEL_PATH,
    )

    if "error" in result:
        raise HTTPException(status_code=422, detail=result["error"])

    # Attach original weight/unit for the frontend display
    result["weight"] = bar_weight
    result["unit"]   = unit
    return result


@app.get("/video/{filename}")
def get_video(filename: str):
    # Prevent path traversal
    if "/" in filename or "\\" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = OUTPUT_DIR / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Video not found")
    return FileResponse(str(path), media_type="video/mp4")
