"""Live webcam monitoring with per-student eye state."""

import sys
from pathlib import Path

# Allow `streamlit run pages/1_Live_Monitoring.py` as well as the main app.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import threading
import time

import pandas as pd
import streamlit as st

from config import (
    ALERT,
    DROWSY,
    NOT_DETECTED,
    PHONE_MODEL,
    STATE_COLORS,
    UNCERTAIN,
    load_settings,
)
from src.camera import CameraError, CameraStream
from src.database import ClassroomDatabase
from src.mirage_engine import MirageEngine
from src.phone_detector import PhoneDetector
from src.pipeline import ClassroomPipeline


st.set_page_config(
    page_title="Live Monitoring | Classroom Drowsiness",
    page_icon="📹",
    layout="wide",
)


settings = load_settings()
SS = st.session_state

SS.setdefault("live", False)
SS.setdefault("camera", None)
SS.setdefault("pipeline", None)
SS.setdefault("mirage", None)
SS.setdefault("session_id", None)
SS.setdefault("frames", 0)
SS.setdefault("camera_error", "")
SS.setdefault("mirage_error", "")
SS.setdefault("last_log", {})
SS.setdefault("last_analysis", None)
SS.setdefault("phone", None)
SS.setdefault("phones", [])
SS.setdefault("phone_at", 0.0)
SS.setdefault("phone_seen_at", 0.0)
SS.setdefault("phone_error", "")
SS.setdefault("phone_alerts", 0)
SS.setdefault("phone_active", False)
SS.setdefault("last_object_log", 0.0)


def badge(state: str) -> str:
    colour = STATE_COLORS.get(state, STATE_COLORS[NOT_DETECTED])
    return (
        f'<span style="background:{colour};color:white;padding:3px 10px;'
        f'border-radius:999px;font-size:12px;font-weight:700">{state}</span>'
    )


def _preload_mirage(engine: MirageEngine) -> None:
    """Warm the engine off the script thread; failures surface via the engine."""

    try:
        engine.load()
    except Exception:
        pass


def _preload_phone(detector: PhoneDetector) -> None:
    try:
        detector.load()
    except Exception as error:
        detector.last_error = f"{type(error).__name__}: {error}"


def start_monitoring() -> None:
    camera = CameraStream(
        index=settings.camera_index,
        width=settings.camera_width,
        height=settings.camera_height,
    )

    try:
        camera.open()
    except CameraError as error:
        SS["camera_error"] = str(error)
        SS["live"] = False
        camera.release()
        return

    pipeline = ClassroomPipeline(settings=settings)
    mirage = MirageEngine(
        enabled=settings.mirage_enabled,
        interval=settings.mirage_interval,
        conf=settings.mirage_conf,
        max_objects=settings.mirage_max_objects,
    )
    phone = PhoneDetector(
        model_path=PHONE_MODEL,
        conf=settings.phone_conf,
        imgsz=settings.phone_imgsz,
        enabled=settings.phone_enabled,
    )

    database = ClassroomDatabase()
    session_id = database.start_session(
        camera_source=f"Webcam {settings.camera_index}",
        model_status="available" if mirage.weights_available else "missing",
        mirage_status="enabled" if settings.mirage_enabled else "disabled",
    )

    SS["camera"] = camera
    SS["pipeline"] = pipeline
    SS["mirage"] = mirage
    SS["phone"] = phone
    SS["phones"] = []
    SS["phone_at"] = 0.0
    SS["phone_seen_at"] = 0.0
    SS["phone_error"] = ""
    SS["phone_alerts"] = 0
    SS["phone_active"] = False
    SS["last_object_log"] = 0.0
    SS["session_id"] = session_id
    SS["frames"] = 0
    SS["last_log"] = {}
    SS["camera_error"] = ""
    SS["mirage_error"] = ""
    SS["live"] = True

    if settings.mirage_enabled and mirage.weights_available:
        threading.Thread(
            target=_preload_mirage, args=(mirage,), daemon=True, name="mirage-preload"
        ).start()

    if phone.enabled and phone.available:
        threading.Thread(
            target=_preload_phone, args=(phone,), daemon=True, name="phone-preload"
        ).start()


def stop_monitoring(notes: str = "") -> None:
    camera = SS.get("camera")
    pipeline = SS.get("pipeline")
    mirage = SS.get("mirage")
    phone = SS.get("phone")
    session_id = SS.get("session_id")

    if camera is not None:
        camera.release()

    if pipeline is not None:
        pipeline.close()

    if mirage is not None:
        mirage.close()

    if phone is not None:
        phone.close()

    if session_id is not None:
        try:
            database = ClassroomDatabase()
            database.finish_session(
                session_id,
                frames_processed=int(SS.get("frames", 0)),
                fps=float(getattr(pipeline, "_fps", 0.0) or 0.0),
                mirage_status=getattr(mirage, "status", ""),
                notes=notes,
            )
        except Exception as error:
            st.session_state["last_stop_error"] = f"{type(error).__name__}: {error}"

    for key in ("camera", "pipeline", "mirage", "phone", "session_id"):
        SS[key] = None

    SS["phones"] = []
    SS["phone_active"] = False
    SS["live"] = False


# ------------------------------------------------------------------ sidebar

with st.sidebar:
    st.header("Session")

    if SS["live"]:
        st.success("Camera running")
        if st.button("⏹ Stop monitoring", width="stretch"):
            stop_monitoring()
            st.rerun()
    else:
        st.info("Camera stopped")
        if st.button("▶️ Start monitoring", type="primary", width="stretch"):
            start_monitoring()
            st.rerun()

    st.divider()
    st.caption("Active thresholds")
    st.write(f"EAR threshold: {settings.ear_threshold:.2f}")
    st.write(f"Closure limit: {settings.closure_seconds:.1f}s")
    st.write(f"Slow blinks: {settings.slow_blink_count} in {settings.slow_blink_window:.0f}s")
    st.write(
        "Mirage sampling: "
        + (
            f"every {settings.mirage_interval:.1f}s"
            if settings.mirage_enabled
            else "off"
        )
    )
    st.write(
        "Phone model: "
        + (
            f"on (conf {settings.phone_conf:.2f})"
            if settings.phone_enabled
            else "off"
        )
    )
    st.caption("Change them on the Settings page.")

    if SS.get("last_stop_error"):
        st.warning(SS["last_stop_error"])

    st.divider()
    st.caption(
        "Local processing only. No frames or face crops are stored; the "
        "database keeps numeric observations."
    )


st.title("📹 Live Monitoring")

st.write(
    "Webcam eye-state monitoring. Each face gets a temporary ID and its own "
    "EAR, closure timer, blink count and state. Nothing is shared between faces."
)

if SS["camera_error"]:
    st.error(SS["camera_error"])
    st.info(
        "On macOS, grant camera permission to the app running Streamlit "
        "(Terminal or your IDE), then restart `streamlit run app.py`. "
        "You can test the camera on the Settings page."
    )

if settings.mirage_enabled and not (SS["mirage"].weights_available if SS["mirage"] else True):
    st.warning(
        "mirage.cact is missing, so scene context is unavailable. "
        "Drowsiness detection still works."
    )


@st.fragment(run_every=0.12)
def live_view() -> None:
    if not SS.get("live"):
        return

    camera = SS.get("camera")
    pipeline = SS.get("pipeline")

    if camera is None or pipeline is None:
        st.info("Camera is not running.")
        return

    try:
        frame = camera.read()
    except CameraError as error:
        SS["camera_error"] = str(error)
        stop_monitoring(notes="camera error")
        st.error(f"Camera stopped: {error}")
        return

    loop_now = time.monotonic()
    phone = SS.get("phone")
    phones = list(SS.get("phones") or [])

    if phone is not None and getattr(phone, "enabled", False):
        if loop_now - float(SS.get("phone_at", 0.0)) >= settings.phone_interval:
            try:
                phones = phone.detect(frame)
                SS["phone_error"] = ""
            except Exception as error:
                phones = []
                SS["phone_error"] = f"{type(error).__name__}: {error}"

            SS["phones"] = phones
            SS["phone_at"] = loop_now

            if phones:
                SS["phone_seen_at"] = loop_now

                if not SS.get("phone_active"):
                    SS["phone_alerts"] = int(SS.get("phone_alerts", 0)) + 1

            SS["phone_active"] = bool(phones)

    mirage = SS.get("mirage")
    mirage_insight = None
    mirage_objects = []

    if mirage is not None:
        mirage.maybe_analyse(frame)
        mirage_insight = mirage.latest

        if mirage_insight is not None and mirage_insight.ready:
            mirage_objects = list(mirage_insight.detections)

    detected = list(phones) + list(mirage_objects)
    analysis = pipeline.process(frame, phones=phones, objects=mirage_objects)
    SS["frames"] = int(SS.get("frames", 0)) + 1
    SS["last_analysis"] = analysis

    video, panel = st.columns([2, 1])

    with video:
        st.image(
            analysis.annotated,
            channels="BGR",
            caption="Live annotated feed",
            width="stretch",
        )

    with panel:
        phone_recent = bool(phones) or (
            loop_now - float(SS.get("phone_seen_at", 0.0)) < settings.phone_alert_hold
        )

        if SS.get("phone_error"):
            st.warning(f"Phone detector: {SS['phone_error']}")
        elif phone is not None and getattr(phone, "enabled", False) and phone_recent:
            st.error(
                "📱 PHONE DETECTED"
                + (
                    f" — confidence {max(item.score for item in phones):.2f}"
                    if phones
                    else " (recent)"
                )
            )
        elif phone is not None and getattr(phone, "enabled", False):
            st.success("No phone detected")

        st.markdown(
            f"Frame state: {badge(analysis.state)}",
            unsafe_allow_html=True,
        )
        st.metric("Faces visible", analysis.face_count)
        st.metric("Phones visible", analysis.phone_count)
        st.metric("Alert / Drowsy / Uncertain", f"{analysis.alert} / {analysis.drowsy} / {analysis.uncertain}")

    metrics = st.columns(4)
    metrics[0].metric("FPS", f"{analysis.fps:.1f}")
    metrics[1].metric("Processing", f"{analysis.inference_ms:.0f} ms")
    metrics[2].metric(
        "Camera",
        f"{camera.resolution[0]}×{camera.resolution[1]}",
    )
    metrics[3].metric("Frames", SS["frames"])

    extra = st.columns(4)
    extra[0].metric("Objects (Mirage)", analysis.object_count)
    extra[1].metric("Phone alerts", int(SS.get("phone_alerts", 0)))
    extra[2].metric(
        "Phone check",
        f"{phone.last_latency_ms:.0f} ms"
        if phone is not None and getattr(phone, "enabled", False)
        else "off",
    )
    extra[3].metric(
        "Mirage inference",
        f"{mirage_insight.latency_ms:.0f} ms"
        if mirage_insight is not None and mirage_insight.ready
        else "-",
    )

    if analysis.faces:
        rows = []

        for face in analysis.faces:
            rows.append(
                {
                    "Student": f"ID {face.track_id}",
                    "State": face.state,
                    "EAR left": None if face.ear_left is None else round(face.ear_left, 3),
                    "EAR right": None if face.ear_right is None else round(face.ear_right, 3),
                    "EAR": None if face.ear is None else round(face.ear, 3),
                    "Closure (s)": round(face.closure_seconds, 2),
                    "Blinks": face.blinks,
                    "Slow blinks": face.slow_blinks,
                    "Score": round(face.score, 2),
                    "Confidence": "-" if face.confidence is None else round(face.confidence, 2),
                    "Note": face.reason,
                }
            )

        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.markdown(
            f"No face detected in this frame. {badge(NOT_DETECTED)}",
            unsafe_allow_html=True,
        )

    if detected:
        with st.expander(
            f"Detected objects ({len(detected)})", expanded=bool(phones)
        ):
            st.dataframe(
                pd.DataFrame(
                    [
                        {
                            "Detector": "phone model" if item.source == "phone" else "Mirage",
                            "Object": item.label,
                            "Score": round(float(item.score), 2),
                            "Position": item.position or "-",
                            "Box": (
                                f"{item.x1:.0f},{item.y1:.0f} → "
                                f"{item.x2:.0f},{item.y2:.0f}"
                            ),
                        }
                        for item in detected
                    ]
                ),
                width="stretch",
                hide_index=True,
            )

    # ---- persist a throttled observation per face
    session_id = SS.get("session_id")
    now = time.monotonic()
    last_log = SS.setdefault("last_log", {})

    if session_id is not None:
        try:
            database = ClassroomDatabase()
            scene = mirage_insight.setting or "" if mirage_insight else ""

            for face in analysis.faces:
                previous = last_log.get(face.track_id, (0.0, ""))
                due = (now - previous[0]) >= settings.log_interval
                changed = previous[1] != face.state

                if not (due or changed):
                    continue

                database.log_observation(
                    session_id,
                    face.track_id,
                    face.state,
                    ear_left=face.ear_left,
                    ear_right=face.ear_right,
                    ear=face.ear,
                    closure_seconds=face.closure_seconds,
                    drowsiness_score=face.score,
                    faces_visible=analysis.face_count,
                    mirage_scene=scene,
                )
                last_log[face.track_id] = (now, face.state)
        except Exception as error:
            st.caption(f"Observation not saved: {type(error).__name__}: {error}")

    # ---- persist detected boxes at their own, slower cadence
    if session_id is not None and detected:
        if now - float(SS.get("last_object_log", 0.0)) >= settings.object_log_interval:
            try:
                ClassroomDatabase().log_objects(session_id, detected)
                SS["last_object_log"] = now
            except Exception as error:
                st.caption(f"Objects not saved: {type(error).__name__}: {error}")

    # ---- Mirage panel
    st.divider()

    with st.container(border=True):
        header = st.columns([3, 1])

        with header[0]:
            st.subheader("🧠 Mirage scene context")

        with header[1]:
            if mirage is None:
                st.caption("off")
            else:
                st.caption(mirage_insight.status if mirage_insight else "not loaded")

        if SS.get("mirage_error"):
            st.warning(f"Mirage unavailable: {SS['mirage_error']}")
        elif mirage_insight is None:
            st.caption("Waiting for the first sampled frame...")
        elif mirage_insight.status == "error":
            st.warning(f"Mirage error: {mirage_insight.error}")
        elif mirage_insight.ready:
            info = st.columns(4)
            info[0].metric("Setting", mirage_insight.setting or "-")
            info[1].metric("People (Mirage)", mirage_insight.person_count)
            info[2].metric("Objects", len(mirage_insight.objects))
            info[3].metric("Inference", f"{mirage_insight.latency_ms:.0f} ms")

            st.caption(mirage_insight.summary)

            if mirage_insight.objects:
                with st.expander("Detected objects"):
                    st.dataframe(
                        pd.DataFrame(
                            [
                                {
                                    "Name": item.get("name"),
                                    "Score": item.get("score"),
                                    "Position": item.get("position"),
                                    "Box": item.get("bbox"),
                                }
                                for item in mirage_insight.objects
                            ]
                        ),
                        width="stretch",
                        hide_index=True,
                    )
        else:
            st.caption(f"Mirage status: {mirage_insight.status}")

        st.caption(
            "Mirage boxes show every object it recognises on the sampled frame "
            "(0–1000 relative coordinates are converted to pixels). Phones are "
            "confirmed by the dedicated models/v1 phone model. Neither changes "
            "the drowsiness state."
        )


if SS["live"]:
    live_view()
else:
    st.info(
        "Press **Start monitoring** in the sidebar. The webcam stays open while "
        "monitoring runs and is released when you stop or leave the page."
    )

st.divider()
st.caption(
    "AI Classroom Drowsiness Monitor · MediaPipe Face Mesh EAR · Cactus Mirage "
    "objects · YOLO phone detector · SQLite history"
)
