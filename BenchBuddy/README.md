# BenchBuddy

Mobile web app for real-time bench press velocity tracking. Record a set, get rep-by-rep velocity, force, and fatigue data instantly.

---

## How it works

1. Enter bar weight on the home screen
2. Tap **Start Recording** — your phone camera captures the set
3. Tap stop when the set is done
4. The video is sent to the backend, YOLOv8 detects the bar path frame by frame, phases are identified, and metrics are calculated
5. Results screen shows peak velocity, velocity loss %, per-rep breakdown, and the annotated video playback

---

## Stack

| Layer | Tech |
|---|---|
| Frontend | Vanilla HTML/CSS/JS — single file, no build step |
| Backend | FastAPI + Uvicorn |
| Detection | YOLOv8n (Ultralytics) — y1-of-widest-person proxy |
| CV | OpenCV |

---

## Project structure

```
BenchBuddy/
├── frontend/
│   └── benchbuddy.html     # Full mobile web app (3 screens)
├── backend/
│   ├── main.py             # FastAPI — /analyse and /video/{filename}
│   ├── bar_detector.py     # YOLOv8 analysis, multi-rep detection, annotated video
│   └── __init__.py
├── uploads/                # Incoming video files (gitignored)
├── outputs/                # Annotated output videos (gitignored)
├── requirements.txt
└── .gitignore
```

---

## Local setup

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Start the backend

Run from the `BenchBuddy/` directory:

```bash
uvicorn backend.main:app --reload --host 0.0.0.0 --port 8000
```

### 3. Open the frontend

Open `frontend/benchbuddy.html` directly in a browser, or serve it with any static server:

```bash
npx serve frontend/
```

The frontend points to `http://localhost:8000` by default. To change the backend URL, edit the `BACKEND_URL` constant at the top of the `<script>` block in `benchbuddy.html`.

---

## API

### `POST /analyse`

Accepts a multipart form upload.

| Field | Type | Required | Description |
|---|---|---|---|
| `video` | file | yes | Recorded video (mp4 or webm) |
| `bar_weight` | float | no | Total bar weight |
| `unit` | string | no | `kg` or `lbs` (default: `kg`) |
| `bar_length_px` | float | no | Pixel width of bar in frame — improves velocity accuracy |
| `bar_length_m` | float | no | Physical bar length in metres (default: 2.2) |

**Response**

```json
{
  "reps": [
    { "vel": 0.82, "time": 2.0, "desc_dur": 1.1, "asc_dur": 0.9, "cls": "good" },
    { "vel": 0.71, "time": 2.3, "desc_dur": 1.2, "asc_dur": 1.1, "cls": "warn" }
  ],
  "peak_velocity": 0.82,
  "avg_rep_time": 2.15,
  "velocity_loss_pct": 13,
  "annotated_video": "session_001.mp4",
  "weight": 80,
  "unit": "kg"
}
```

Rep `cls` values: `good` (≥ 0.5 m/s) · `warn` (0.3–0.5 m/s) · `bad` (< 0.3 m/s)

### `GET /video/{filename}`

Streams the annotated output video from the `outputs/` directory.

### `GET /health`

Returns `{"status": "ok"}`.

---

## Velocity accuracy

Without a calibration reference, bar velocity is estimated using the detected person's shoulder width (~0.45 m) as a scale reference. This gives approximate m/s values suitable for comparing reps within a set.

For better accuracy, measure the bar's pixel width in the video using the companion `find_bar.py --measure` tool and pass it as `bar_length_px`.

---

## Camera tips

| Tip | Why |
|---|---|
| Side-on or slight angle | Bar moves in a clear vertical path |
| Phone mounted, not handheld | Stable background improves detection |
| Lifter fills the frame | Larger person bounding box = better scale estimate |
| Good lighting | Reduces motion blur on faster reps |

---

## Environment variables

| Variable | Default | Description |
|---|---|---|
| `UPLOAD_DIR` | `uploads` | Where incoming videos are saved |
| `OUTPUT_DIR` | `outputs` | Where annotated videos are written |
| `MODEL_PATH` | `yolov8n.pt` | YOLOv8 model weights path |
