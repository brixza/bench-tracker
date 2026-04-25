# BenchBuddy — Bench Press Velocity Tracker

Mobile web app for bench press velocity-based training. User records a set on their phone, video is uploaded to the backend, YOLOv8 tracks the bar frame-by-frame, and an annotated video with metrics overlay is produced.

---

## Project structure

```
bench-tracker/
├── api.py                          # FastAPI backend — all routes live here
├── bench_press_tracker.py          # Core tracker: YOLO detection, phase detection, physics, video overlay
├── requirements.txt
├── assets/
│   └── fonts/                      # BarlowCondensed-Bold, ShareTechMono (used in video overlay)
├── uploads/                        # Incoming raw videos (auto-created)
├── BenchBuddy/
│   ├── frontend/
│   │   └── benchbuddy.html         # Single-file mobile web app (served by FastAPI at GET /)
│   └── uploads/
│       └── demo.mp4                # Demo video for GET /demo
└── find_bar.py                     # Dev tool — annotates a frame with a ruler to measure px values
```

---

## Local setup

### 1. Create venv and install dependencies

```bash
cd bench-tracker
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Start the service

```bash
uvicorn api:app --reload
```

Open **http://localhost:8000** — the backend serves the frontend directly, so camera access works (requires localhost or HTTPS).

---

## User flow

1. User opens `http://localhost:8000` on their phone (same network as the server)
2. Enters bar weight and unit (kg/lbs) on the home screen
3. Taps **Start Recording** — browser captures video via `MediaRecorder`
4. Taps **Stop** — video is uploaded to `POST /analyze`
5. Frontend polls `GET /jobs/{job_id}` every 2 seconds until `status === "done"`
6. Annotated video is available at `GET /jobs/{job_id}/video`

---

## API reference

### `POST /analyze`

Accepts multipart form. Returns immediately with a `job_id`; analysis runs in a background thread.

| Field | Type | Default | Description |
|---|---|---|---|
| `video` | file | required | Raw video (mp4/webm) |
| `bar_weight` | float | — | Total loaded bar weight (enables physics) |
| `unit` | string | `kg` | `kg` or `lbs` |
| `plate_diameter_px` | float | — | Pixel diameter of a weight plate in the video frame — **use 168 for a standard 45cm plate** |
| `plate_diameter_m` | float | `0.45` | Physical plate diameter in metres |
| `bar_length_px` | float | — | Alternative scale reference: pixel width of the full bar |
| `bar_length_m` | float | `2.2` | Physical bar length in metres |

**Response**
```json
{ "job_id": "abc123" }
```

---

### `GET /jobs/{job_id}`

Poll this until `status` is `"done"` or `"failed"`.

```json
{
  "job_id": "abc123",
  "status": "done",
  "result": {
    "reps": [
      { "rep": 1, "vel": 0.82, "time": 1.93, "cls": "good" },
      { "rep": 2, "vel": 0.71, "time": 2.10, "cls": "warn" }
    ],
    "weight": 80,
    "unit": "kg",
    "px_per_m": 373.3,
    "phases": [
      { "phase": "descent", "start_time": 0.83, "end_time": 2.10, "duration": 1.27, "pixel_distance": 184.3 },
      { "phase": "ascent",  "start_time": 2.10, "end_time": 3.47, "duration": 1.37, "pixel_distance": 178.9 },
      { "phase": "full_rep","start_time": 0.83, "end_time": 3.47, "duration": 2.64, "pixel_distance": 184.3 }
    ],
    "physics": {
      "bar_mass_kg": 80,
      "px_per_m": 373.3,
      "mean_concentric_velocity": 0.82,
      "peak_velocity": 1.04,
      "peak_force": 1243.0,
      "peak_power": 987.0
    }
  },
  "error": null
}
```

Rep `cls`: `good` ≥ 0.75 m/s · `warn` ≥ 0.50 m/s · `bad` < 0.50 m/s

---

### `GET /jobs/{job_id}/video`

Downloads the annotated MP4 once `status === "done"`.

---

### `GET /demo`

Runs analysis on `BenchBuddy/uploads/demo.mp4`. Accepts query params: `bar_weight`, `plate_diameter_px`, `unit`. Result cached under `job_id = "demo"`.

---

## Video overlay (HUD)

`write_annotated_video` in `bench_press_tracker.py` renders a HUD using Pillow (not OpenCV text):

- **Top-left panel** — current phase label (IDLE/DESCENT/ASCENT), live VEL / FORCE / POWER (30-frame rolling average)
- **Top-right panel** — running peak VEL / FORCE / POWER (only increases during playback)
- **Bottom panel** — power curve graph + dim velocity line, drawn progressively up to the current frame
- **Bar position line** — horizontal line + circle tracking the bar, colored by phase (orange = descent, green = ascent, cyan = idle)
- **Corner brackets** — HUD-style decoration

Scale factor `S = height / 1920` keeps all sizes resolution-independent.

Fonts: `assets/fonts/BarlowCondensed-Bold.ttf` and `assets/fonts/ShareTechMono-Regular.ttf`.

---

## Key implementation details

### Bar detection
Uses `yolov8n.pt` (generic COCO model). Primary strategy: find the non-person object that looks most like a bar (wide aspect ratio, spans >30% of frame width). Fallback: use `y1` (top edge) of the widest detected person bounding box as a bar proxy — works well when recording from the end of the bar.

### Phase detection
State machine looped over the full video to find all reps:
- Descent = sustained positive pixel velocity (bar moving down in screen coords)
- Bottom = velocity zero-crossing (+ → -)
- Ascent = sustained negative velocity back to starting height
- Repeats from `ascent_end + 5 frames` to catch the next rep

### Physics
- Pixel velocity → m/s via `px_per_m` (derived from `plate_diameter_px / plate_diameter_m`)
- Force = `mass × (acceleration + g)`
- **Physics values are zeroed outside detected rep phases** — idle-frame jitter causes fake acceleration spikes otherwise
- Graph scaling uses 95th percentile of non-zero values so outlier spikes don't compress the curve

### Scale calibration
Best: pass `plate_diameter_px=168` (measured with `find_bar.py --measure` on a standard 45cm plate filmed from the end of the bar). Automatic Hough circle detection is implemented but unreliable on compressed video — manual measurement is preferred for now.

---

## Camera tips

| Tip | Why |
|---|---|
| Film from the **end of the bar** (front or back) | Plates appear as full circles — easy to measure diameter in pixels for scale calibration |
| Phone mounted on a stand, not handheld | Stable background, consistent bar tracking |
| Good lighting | Reduces motion blur on fast reps |
| Lifter centred in frame | Person bounding box used as bar proxy works better |

---

## Dev tools

```bash
# Annotate a single frame with a pixel ruler — use to measure plate_diameter_px
python find_bar.py --video my_lift.mp4 --measure

# Run tracker directly on a video (CLI, no API)
python bench_press_tracker.py --video my_lift.mp4 --bar_weight 80 --plate_diameter_px 168 --save_output
```
