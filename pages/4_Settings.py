"""Threshold settings and runtime diagnostics."""

import sys
from pathlib import Path

# Allow `streamlit run pages/4_Settings.py` as well as the main app.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hashlib
from dataclasses import asdict

import streamlit as st

import config
from config import (
    CONFIG_FILE,
    MIRAGE_WEIGHTS,
    DetectionSettings,
    load_settings,
    model_files,
    reset_settings,
    save_settings,
)
from src.camera import probe_camera


st.set_page_config(
    page_title="Settings | Classroom Drowsiness",
    page_icon="⚙️",
    layout="wide",
)


st.title("⚙️ Settings")
st.write(
    "Thresholds are saved to `configs/drowsiness.yaml` and applied the next "
    "time a monitoring session starts."
)

settings = load_settings()

with st.form("thresholds"):
    st.subheader("Eye Aspect Ratio")

    ear_threshold = st.slider(
        "EAR threshold (below this the eye counts as closed)",
        min_value=0.10,
        max_value=0.35,
        value=float(settings.ear_threshold),
        step=0.01,
        help="Typical open-eye EAR is 0.25-0.35; closed-eye EAR is 0.10-0.20.",
    )

    ear_smoothing = st.slider(
        "Temporal smoothing (0.05 = heavy, 1.0 = none)",
        min_value=0.05,
        max_value=1.0,
        value=float(settings.ear_smoothing),
        step=0.05,
    )

    st.subheader("Time-based state machine")

    closure_seconds = st.slider(
        "Drowsy after eyes closed for (seconds)",
        min_value=0.5,
        max_value=6.0,
        value=float(settings.closure_seconds),
        step=0.1,
    )

    slow_blink_seconds = st.slider(
        "Slow blink duration (seconds)",
        min_value=0.15,
        max_value=0.8,
        value=float(settings.slow_blink_seconds),
        step=0.05,
    )

    slow_blink_count = st.slider(
        "Slow blinks needed for DROWSY",
        min_value=2,
        max_value=6,
        value=int(settings.slow_blink_count),
        step=1,
    )

    slow_blink_window = st.slider(
        "Slow blink window (seconds)",
        min_value=5.0,
        max_value=60.0,
        value=float(settings.slow_blink_window),
        step=5.0,
    )

    recovery_seconds = st.slider(
        "Recovery hysteresis (seconds)",
        min_value=0.0,
        max_value=4.0,
        value=float(settings.recovery_seconds),
        step=0.1,
    )

    drowsy_score_threshold = st.slider(
        "Drowsiness score threshold",
        min_value=0.3,
        max_value=1.0,
        value=float(settings.drowsy_score_threshold),
        step=0.05,
    )

    st.subheader("Faces")

    max_faces = st.slider(
        "Maximum faces per frame",
        min_value=1,
        max_value=12,
        value=int(settings.max_faces),
        step=1,
    )

    min_face_size = st.slider(
        "Minimum face size (pixels)",
        min_value=30,
        max_value=160,
        value=int(settings.min_face_size),
        step=5,
    )

    min_detection_confidence = st.slider(
        "Face detection confidence",
        min_value=0.3,
        max_value=0.9,
        value=float(settings.min_detection_confidence),
        step=0.05,
    )

    st.subheader("Camera and sampling")

    camera_index = st.number_input(
        "Camera index",
        min_value=0,
        max_value=5,
        value=int(settings.camera_index),
        step=1,
    )

    camera_width = st.number_input(
        "Frame width",
        min_value=320,
        max_value=1920,
        value=int(settings.camera_width),
        step=80,
    )

    camera_height = st.number_input(
        "Frame height",
        min_value=240,
        max_value=1080,
        value=int(settings.camera_height),
        step=60,
    )

    log_interval = st.slider(
        "Observation write interval (seconds)",
        min_value=0.5,
        max_value=10.0,
        value=float(settings.log_interval),
        step=0.5,
        help="Lower values write more rows to SQLite.",
    )

    st.subheader("Mirage scene context")

    mirage_enabled = st.checkbox(
        "Enable Mirage sampling", value=bool(settings.mirage_enabled)
    )

    mirage_interval = st.slider(
        "Sample every (seconds)",
        min_value=0.5,
        max_value=30.0,
        value=float(settings.mirage_interval),
        step=0.5,
        help="Lower values draw more object boxes, but cost more CPU.",
    )

    mirage_conf = st.slider(
        "Mirage detection confidence",
        min_value=0.1,
        max_value=0.9,
        value=float(settings.mirage_conf),
        step=0.05,
    )

    mirage_max_objects = st.slider(
        "Maximum Mirage objects per frame",
        min_value=5,
        max_value=50,
        value=int(settings.mirage_max_objects),
        step=5,
    )

    st.subheader("Phone detection (models/v1/best.pt)")

    phone_enabled = st.checkbox(
        "Detect phones and raise a live alert", value=bool(settings.phone_enabled)
    )

    phone_conf = st.slider(
        "Phone confidence threshold",
        min_value=0.1,
        max_value=0.9,
        value=float(settings.phone_conf),
        step=0.05,
        help="The model is trained on a single class: phone.",
    )

    phone_interval = st.slider(
        "Run the phone model every (seconds)",
        min_value=0.2,
        max_value=5.0,
        value=float(settings.phone_interval),
        step=0.1,
    )

    phone_alert_hold = st.slider(
        "Keep the phone alert visible for (seconds)",
        min_value=1.0,
        max_value=10.0,
        value=float(settings.phone_alert_hold),
        step=0.5,
    )

    object_log_interval = st.slider(
        "Write detected objects to SQLite every (seconds)",
        min_value=1.0,
        max_value=15.0,
        value=float(settings.object_log_interval),
        step=1.0,
    )

    saved = st.form_submit_button("💾 Save settings", type="primary")
    restore = st.form_submit_button("↺ Restore defaults")

if saved:
    current = asdict(settings)
    current.update(
        {
            "ear_threshold": ear_threshold,
            "ear_smoothing": ear_smoothing,
            "closure_seconds": closure_seconds,
            "slow_blink_seconds": slow_blink_seconds,
            "slow_blink_count": slow_blink_count,
            "slow_blink_window": slow_blink_window,
            "recovery_seconds": recovery_seconds,
            "drowsy_score_threshold": drowsy_score_threshold,
            "max_faces": max_faces,
            "min_face_size": min_face_size,
            "min_detection_confidence": min_detection_confidence,
            "min_tracking_confidence": min_detection_confidence,
            "camera_index": int(camera_index),
            "camera_width": int(camera_width),
            "camera_height": int(camera_height),
            "log_interval": log_interval,
            "mirage_enabled": bool(mirage_enabled),
            "mirage_interval": mirage_interval,
            "mirage_conf": mirage_conf,
            "mirage_max_objects": int(mirage_max_objects),
            "phone_enabled": bool(phone_enabled),
            "phone_conf": phone_conf,
            "phone_interval": phone_interval,
            "phone_alert_hold": phone_alert_hold,
            "object_log_interval": object_log_interval,
        }
    )

    path = save_settings(DetectionSettings.merged(config.DEFAULT_SETTINGS, current))
    st.success(f"Saved to {path}")

if restore:
    reset_settings()
    st.success("Defaults restored.")
    st.rerun()

st.divider()

# ------------------------------------------------------------- diagnostics

st.header("Diagnostics")

cactus_version = "not installed"
mediapipe_version = "not installed"
opencv_version = "not installed"

try:
    import cactus

    cactus_version = getattr(cactus, "__version__", "unknown")
except Exception:
    pass

try:
    import mediapipe as mp

    mediapipe_version = mp.__version__
except Exception:
    pass

try:
    import cv2

    opencv_version = cv2.__version__
except Exception:
    pass

versions = st.columns(3)
versions[0].metric("cactus-compute", cactus_version)
versions[1].metric("mediapipe", mediapipe_version)
versions[2].metric("opencv", opencv_version)

st.subheader("Local Mirage model")

files = model_files()

for name, info in files.items():
    size_mb = info["size"] / 1_000_000

    if info["exists"]:
        st.success(f"{name}: {size_mb:.1f} MB at {info['path']}")
    elif info["required"]:
        st.error(f"{name}: missing at {info['path']}")
    else:
        st.warning(f"{name}: missing at {info['path']}")

if st.button("Check mirage.cact SHA-256"):
    if not MIRAGE_WEIGHTS.is_file():
        st.error("mirage.cact is missing.")
    else:
        digest = hashlib.sha256(MIRAGE_WEIGHTS.read_bytes()).hexdigest()
        # Hash pinned by cactus-compute 4.3.1 for Cactus-Compute/mirage.
        expected = "4249a0f7515272ff76b9414bec17d7e7daf84b15b66c7fb4f17fce1e66f9f237"

        if digest == expected:
            st.success(f"SHA-256 matches the pinned Cactus release: {digest}")
        else:
            st.warning(
                f"SHA-256 is {digest}, which differs from the pinned release. "
                "The model may still load, but it is not the verifiable build."
            )

    if CONFIG_FILE.is_file():
        st.caption(f"config.json present ({CONFIG_FILE.stat().st_size} bytes)")

st.subheader("Local phone model")

phone_file = config.PHONE_MODEL

if phone_file.is_file():
    st.success(
        f"best.pt: {phone_file.stat().st_size / 1_000_000:.1f} MB at {phone_file}"
    )
else:
    st.error(f"best.pt missing at {phone_file}")

if st.button("Load phone model now"):
    with st.spinner("Loading best.pt with Ultralytics..."):
        try:
            from ultralytics import YOLO

            model = YOLO(str(phone_file))
            st.success(f"Loaded; classes: {model.names}")
            del model
        except Exception as error:
            st.error(f"Load failed: {type(error).__name__}: {error}")

if st.button("Load Mirage now (first load takes a few seconds)"):
    with st.spinner("Loading Mirage from the local .cact archive..."):
        try:
            import cactus

            model = cactus.Mirage(weights=str(MIRAGE_WEIGHTS))
            st.success("Mirage loaded with the local weights.")
            del model
        except Exception as error:
            st.error(f"Load failed: {type(error).__name__}: {error}")

st.subheader("Camera")

if st.button("Test camera"):
    result = probe_camera(int(settings.camera_index))

    if result["available"]:
        width, height = result["resolution"]
        st.success(
            f"Camera {result['index']} works: {width}×{height} "
            f"(backend {result['backend']})"
        )
    else:
        st.error(result["error"])
        st.caption(
            "macOS: System Settings → Privacy & Security → Camera, and allow "
            "the terminal/IDE that launches Streamlit."
        )

st.divider()
st.caption(
    "Thresholds affect live sessions only. Changing them mid-session does not "
    "rewrite already stored observations."
)
