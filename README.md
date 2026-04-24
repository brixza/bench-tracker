# Bench Press Bar Tracker — Setup & Usage Guide

## Quick Start

### 1. Create and activate a virtual environment
```bash
python3 -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run on your video
```bash
python bench_press_tracker.py --video my_lift.mp4
```

### 4. Save annotated video too
```bash
python bench_press_tracker.py --video my_lift.mp4 --save_output
```

---

## Output

| Output | Description |
|---|---|
| Console table | Start time, end time, duration for each phase |
| `your_video.png` | Trajectory plot with phase shading |
| `your_video_tracked.mp4` | Annotated video (with `--save_output`) |

### Example console output
```
═══════════════════════════════════════════════════════
  BENCH PRESS TIMING RESULTS
═══════════════════════════════════════════════════════

  Phase       : DESCENT
  Start time  : 0.833s  (frame 25)
  End time    : 2.100s  (frame 63)
  Duration    : 1.267s
  Pixel travel: 184.3px

  Phase       : ASCENT
  Start time  : 2.100s  (frame 63)
  End time    : 3.467s  (frame 104)
  Duration    : 1.367s
  Pixel travel: 178.9px

  TOTAL REP TIME: 2.634s
═══════════════════════════════════════════════════════
```

---

## Model Options

### Option A — Generic YOLOv8 (default, no training needed)
The script uses heuristics (aspect ratio, position, width) to pick the bar
from among all COCO detections. Works reasonably well with a side-on camera.

```bash
python bench_press_tracker.py --video lift.mp4 --model yolov8n.pt   # fast, less accurate
python bench_press_tracker.py --video lift.mp4 --model yolov8m.pt   # balanced
python bench_press_tracker.py --video lift.mp4 --model yolov8x.pt   # slowest, most accurate
```

### Option B — Custom barbell model (recommended for production)
Fine-tune YOLOv8 on barbell images using Roboflow or your own dataset.
Then pass the custom weights and the `--custom_model` flag:

```bash
python bench_press_tracker.py --video lift.mp4 --model barbell_yolov8.pt --custom_model
```

#### How to get a custom model
1. Go to [Roboflow Universe](https://universe.roboflow.com) and search **"barbell"**
2. Download a dataset in YOLOv8 format
3. Fine-tune:
   ```python
   from ultralytics import YOLO
   model = YOLO("yolov8n.pt")
   model.train(data="barbell_dataset/data.yaml", epochs=50, imgsz=640)
   ```
4. Use the resulting `runs/detect/train/weights/best.pt`

---

## Camera Tips for Best Results

| Tip | Why it helps |
|---|---|
| **Side-on camera angle** | Bar moves purely in vertical axis — easier to track |
| **60+ FPS** | More frames = better timing precision (±16ms at 60fps vs ±33ms at 30fps) |
| **Static camera** | Background subtraction and heuristics work much better |
| **Good contrast** | Metal bar against a non-metallic background improves detection |
| **Fill the frame** | Zoom in so the bar occupies >20% of frame width |

---

## Tuning the Detection

If the bar is being missed or false-positives are appearing, adjust these in the script:

```python
VELOCITY_THRESHOLD = 0.5   # px/frame — raise if spurious phase changes detected
conf_threshold = 0.25      # lower to detect more (but noisier), raise for precision
window = 7                 # smoothing window — raise for noisy trajectories
```

---

## Next Steps / Extensions

- **Real-world speed (m/s)**: Place a reference object of known length in frame,
  measure its pixel length, compute px/cm ratio, then multiply pixel velocity
- **Multi-rep tracking**: Loop the phase detector to find repeated descent/ascent cycles
- **Velocity-based training zones**: Calculate mean concentric velocity and classify
  the rep into VBT zones (e.g. strength <0.5 m/s, power >1.0 m/s)
- **Web UI**: Wrap in a Flask/FastAPI app with drag-and-drop video upload
