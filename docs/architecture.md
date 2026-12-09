# Architecture

```
webcam frame (BGR)
      │
      ├── MediaPipe Face Mesh  → face bbox + 478 landmarks
      │        └── eye contours → Eye Aspect Ratio per eye
      │                └── DrowsinessDetector (one state per track ID)
      │                        ALERT / DROWSY / UNCERTAIN
      │
      ├── FaceTracker (IoU, max_age 1.5 s) → temporary IDs
      │
      └── Mirage (sampled every N seconds, background thread)
               scene, setting, people, objects → context panel only
```

## Modules

| File | Responsibility |
| --- | --- |
| `config.py` | Paths, state names/colours, `DetectionSettings`, YAML persistence |
| `src/camera.py` | `cv2.VideoCapture` wrapper, AVFoundation on macOS, release |
| `src/face_detector.py` | MediaPipe Face Mesh wrapper, one `FaceObservation` per face |
| `src/eye_landmarks.py` | Eye contour indices, pixel conversion, face bbox |
| `src/ear_calculator.py` | Pure EAR maths, per-eye combine |
| `src/face_tracker.py` | Greedy IoU tracker with session-local IDs |
| `src/drowsiness_detector.py` | Per-face time-based state machine, blinks, score |
| `src/pipeline.py` | Frame orchestration and annotation |
| `src/mirage_engine.py` | Lazy Mirage loading, throttled analysis, thread |
| `src/database.py` | SQLite sessions and observations |
| `src/analytics.py` | Pandas aggregation, Plotly figures, CSV |
| `pages/1_Live_Monitoring.py` | Live view, metrics, observation writes |
| `pages/2_Dashboard.py` | History charts and tables |
| `pages/3_Reports.py` | Session report and CSV exports |
| `pages/4_Settings.py` | Threshold editor, model and camera diagnostics |

## State machine

For each tracked face, every frame:

1. EAR left/right from six landmark points each; average of the measurable
   eyes.
2. Exponential smoothing: `smoothed = α·ear + (1-α)·smoothed` (`ear_smoothing`).
3. Closed when `smoothed < ear_threshold`.
4. While closed, `closure_seconds` grows from the first closed timestamp.
   On opening, a closure between `blink_min_seconds` and `blink_max_seconds`
   counts as a blink; one at least `slow_blink_seconds` long also counts as a
   slow blink.
5. `score = 0.7·min(1, closure/closure_seconds) + 0.3·min(1, slow_blinks/slow_blink_count)`.
6. DROWSY when closure ≥ `closure_seconds`, slow blinks ≥ `slow_blink_count`
   inside `slow_blink_window`, or score ≥ `drowsy_score_threshold`.
   A short blink alone cannot reach any of those limits.
7. `recovery_seconds` keeps DROWSY set briefly after the eyes reopen so the
   badge does not flicker.

UNCERTAIN is emitted when a face is detected but eye landmarks are missing or
the face is smaller than `min_face_size`. It clears the closure timer, so an
unmeasurable eye is never mistaken for a long closure.

## Performance choices

- Frames are read on demand; there is no capture thread competing for the
  device.
- MediaPipe runs once per processed frame; `process_every_n_frames` and camera
  resolution are configurable for slower laptops.
- Mirage is sampled every `mirage_interval` seconds on a daemon thread, at most
  one analysis at a time, on a frame downscaled to 512 px wide. Its boxes are
  converted from 0-1000 relative coordinates to pixels and drawn in cyan.
- The phone model (`models/v1/best.pt`) runs on the OpenCV frame every
  `phone_interval` seconds (~36 ms on this machine) and keeps its last boxes
  between runs. Phone boxes are drawn in red and raise the live alert.
- SQLite writes are throttled per face to `log_interval` seconds, plus on state
  changes; detected boxes are written every `object_log_interval` seconds.
- Live UI updates every 120 ms via `st.fragment(run_every=0.12)` instead of a
  blocking capture loop, so the Stop button stays responsive.

## Deliberate limits

Mirage is a vision model for scenes, objects and text; Cactus documents that it
does not read faces, gestures or actions. It supplies object boxes and scene
context, and never the drowsiness signal. Phone alerts come from the dedicated
`phone`-class YOLO model, not from Mirage wording. Neither detector is treated
as proof of misconduct: the history stores boxes and scores for human review.
