# AI Classroom Drowsiness Monitor

A local, real-time classroom monitoring app that measures **visible eye state**
from a webcam and estimates whether each student is **ALERT**, **DROWSY**,
**UNCERTAIN** or **NOT DETECTED**.

- **OpenCV** reads the camera.
- **MediaPipe Face Mesh** finds every face and its eye landmarks.
- **Eye Aspect Ratio (EAR)**, per eye, with a time-based state machine and blink
  analysis per tracked face.
- **Cactus Mirage** (`Cactus-Compute/mirage`) draws every object it recognises
  on sampled frames, with boxes in 0–1000 relative coordinates.
- **YOLO phone detector** (`models/v1/best.pt`, single class `phone`) runs
  alongside it and raises a live phone alert. Neither model decides drowsiness.
- **Streamlit + SQLite + Pandas + Plotly** provide the live view, history,
  charts and CSV exports.

> A webcam cannot see the retina. This system measures eyelid geometry and
> blinking only, and its output is a prompt for human review, never evidence.

## Verified model integration

Checked against the installed `cactus-compute` **4.3.1** wheel and real
inference, not from examples alone:

```python
import cactus

mirage = cactus.Mirage(weights="models/v1/cactus/mirage.cact")
result = mirage.describe(rgb_uint8_array, options={
    "sections": ["scene", "objects"],
    "fields": ["bbox", "score", "position"],
    "conf": 0.35,
    "max_objects": 12,
})
```

- The runtime loads the **`.cact` archive** (21,611,043 bytes,
  SHA-256 `4249a0f7…9f237`, matching the hash pinned by cactus-compute).
- `mirage.safetensors` is the float checkpoint and is **not** used by the
  runtime, so it is not downloaded (it would add ~216 MB for nothing).
- `extract()` fields are `enum`, `count`, `box`, `text`; `{"type": "choice"}`
  is rejected by the engine.
- Measured on this machine: ~9.7 s first load (it also fetches the pinned
  `libcactus` engine), ~0.26 s per `describe`.

Details: [`docs/mirage.md`](docs/mirage.md).

## Two models, two jobs

| Model | File | Output | Used for |
| --- | --- | --- | --- |
| Mirage | `models/v1/cactus/mirage.cact` | scene, every recognised object | cyan boxes on sampled frames |
| Phone detector | `models/v1/best.pt` | `phone` boxes + confidence | red box and a live `📱 PHONE DETECTED` alert |

Mirage boxes arrive in **thousandths of the submitted frame**; `src/detections.py`
converts them to pixels. The phone model is trained on one class only
(`models/v1/registry.json`: mAP50 0.733, precision 0.862, recall 0.649). Drowsiness
still comes from MediaPipe eye geometry; neither detector can change it.

Verified locally: the phone model found a real phone at 0.91 confidence and
returned nothing on a face-only portrait. It costs ~36 ms per 640×480 frame, so
it runs on its own interval (`phone_interval`, default 0.5 s) and keeps the last
boxes between runs.

## Project layout

```
app.py                     Home page
command.txt                Launch commands (activate venv, run Streamlit)
config.py                  Paths, states, thresholds, YAML persistence
pages/
  1_Live_Monitoring.py     Webcam feed, per-student state, live metrics
  2_Dashboard.py           History charts and tables
  3_Reports.py             Session report, drowsy events, CSV exports
  4_Settings.py            Threshold editor, model and camera diagnostics
src/
  camera.py                cv2.VideoCapture wrapper (AVFoundation on macOS)
  face_detector.py         MediaPipe Face Mesh
  eye_landmarks.py         Eye contours, pixel conversion
  ear_calculator.py        EAR maths
  face_tracker.py          Temporary IDs (IoU)
  drowsiness_detector.py   Per-face time-based state machine
  pipeline.py              Frame orchestration and annotation
  mirage_engine.py         Throttled Mirage scene and object boxes
  phone_detector.py        YOLO phone detector (models/v1/best.pt)
  detections.py            Shared object boxes and Mirage coordinate conversion
  database.py              SQLite sessions and observations
  analytics.py             Pandas + Plotly + CSV
models/v1/cactus/          mirage.cact, config.json
configs/drowsiness.yaml    Saved thresholds
outputs/classroom.db       History (no images)
docs/                      Architecture, Mirage notes, privacy
tests/                     Unit and integration tests
legacy_phone_detection/    Preserved earlier YOLO phone app (unused)
```

## Setup (macOS, Apple Silicon)

```bash
cd /Users/adityashinde/ADIII/cell

# 1. Virtual environment (skip if .venv exists)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip

# 2. Dependencies
pip install -r requirements.txt

# MediaPipe 0.10.21 is the last release with mp.solutions for Python 3.9.
# Its metadata pulls jax/jaxlib and makes pip backtrack for minutes, so install
# it and only the modules Face Mesh imports:
pip install --no-deps mediapipe==0.10.21
pip install "protobuf>=4.25.3,<5" absl-py flatbuffers sounddevice sentencepiece
```

The app's virtual environment here is **Python 3.9.6**. MediaPipe 1.x wheels
require a newer Python and no longer ship `mp.solutions`, so 0.10.21 is pinned.

## Model files

`models/v1/cactus/` must contain `mirage.cact` and `config.json`:

```bash
curl -L -o models/v1/cactus/mirage.cact \
  https://huggingface.co/Cactus-Compute/mirage/resolve/main/mirage.cact
curl -L -o models/v1/cactus/config.json \
  https://huggingface.co/Cactus-Compute/mirage/resolve/main/config.json

shasum -a 256 models/v1/cactus/mirage.cact
# 4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237
```

The Settings page can verify the hash and load the model.

## Run

```bash
source .venv/bin/activate
streamlit run app.py
```

The same two commands are kept in [`command.txt`](command.txt), so you can
launch with:

```bash
bash command.txt
```

Streamlit prints a URL (usually <http://localhost:8501>). Open **Live
Monitoring**, press **Start monitoring**, and grant camera permission to the
terminal or IDE that launched Streamlit.

Without activating the environment:

```bash
.venv/bin/python -m streamlit run app.py
```

## Tests

```bash
source .venv/bin/activate
pytest -q
```

Covered: EAR maths, open/closed classification, single blink vs prolonged
closure, repeated slow blinks, multi-face independence, occlusion/UNCERTAIN,
tracking IDs, SQLite sessions and totals, object-history storage, Mirage box
conversion, camera lifecycle, real Mirage loading plus inference against the
local weights, and real phone-model inference (both skipped only if the model
files are absent).

Webcam hardware is not exercised by the tests; the Settings page has a
**Test camera** button for that.

## Configuration

Thresholds are edited on the Settings page and stored in
`configs/drowsiness.yaml`:

| Setting | Default | Meaning |
| --- | --- | --- |
| `ear_threshold` | 0.21 | Below this, the eye counts as closed |
| `ear_smoothing` | 0.5 | EMA weight for new EAR values |
| `closure_seconds` | 1.6 | Closed this long becomes DROWSY |
| `slow_blink_seconds` | 0.35 | A blink at least this long is "slow" |
| `slow_blink_count` | 3 | Slow blinks inside the window for DROWSY |
| `slow_blink_window` | 20 | Window for counting slow blinks (s) |
| `recovery_seconds` | 1.0 | Hysteresis after the eyes reopen |
| `mirage_interval` | 2 | Seconds between Mirage object samples |
| `mirage_conf` | 0.25 | Minimum Mirage object score |
| `mirage_max_objects` | 20 | Objects requested per Mirage frame |
| `phone_enabled` | on | Run the phone detector and alert |
| `phone_conf` | 0.35 | Phone confidence threshold |
| `phone_interval` | 0.5 | Seconds between phone model runs |
| `phone_alert_hold` | 3 | Alert stays visible this long after the phone leaves |
| `object_log_interval` | 3 | Seconds between SQLite object writes |

Environment overrides (optional) are listed in `.env.example`; the only Cactus
ones are the real `CACTUS_LIB_PATH` and `CACTUS_MIRAGE_WEIGHTS`.

## Privacy

Local processing, no stored imagery, no identity recognition, no automatic
penalties. Phone and object detections are stored as labels, scores and boxes
only — no crops and no images. Inform students that monitoring is active and obtain institutional
authorisation and consent. See [`docs/privacy.md`](docs/privacy.md).

## Troubleshooting

- **Camera won't open** — macOS: System Settings → Privacy & Security → Camera;
  allow Terminal/IDE, then restart Streamlit. Try another `camera_index`.
- **`ImportError: mediapipe`** — install it with the two commands above.
- **Mirage status `error` / weights missing** — check the file and hash on the
  Settings page. Drowsiness detection still runs without Mirage.
- **Phone detector unavailable** — confirm `models/v1/best.pt` exists and
  `ultralytics` is installed. Drowsiness and Mirage still run without it.
- **Low FPS** — lower frame width/height in Settings, or raise
  `process_every_n_frames`.
