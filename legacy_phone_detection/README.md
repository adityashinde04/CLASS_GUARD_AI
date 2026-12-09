# Legacy: AI Phone Detection System

This folder is a preserved copy of the YOLO phone-detection Streamlit app that
was in the project root before the classroom drowsiness monitor was built. It
is kept for reference and is not part of the drowsiness app.

Its modules are still imported from the shared `src/` package (`src/config.py`,
`src/detector.py`, `src/db.py`, `src/report.py`, `src/ui.py`, `src/theme.py`),
and they are unchanged.

Run it from the project root, with the project root importable:

```bash
source .venv/bin/activate
PYTHONPATH=. streamlit run legacy_phone_detection/app.py
```

It needs its original dependencies (`ultralytics`, `reportlab`), listed in
`legacy_phone_detection/requirements.txt`. Its weights stay at
`models/v1/best.pt`, and its history stays at `outputs/detections.db`.

The classroom monitor at the project root does not import any of it.
