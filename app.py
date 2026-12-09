"""AI Classroom Drowsiness Monitor - home page."""

import streamlit as st

import config
from config import (
    ALERT,
    DROWSY,
    MIRAGE_WEIGHTS,
    NOT_DETECTED,
    UNCERTAIN,
    load_settings,
    model_files,
)
from src.analytics import overview
from src.database import ClassroomDatabase


st.set_page_config(
    page_title="AI Classroom Drowsiness Monitor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)


st.markdown(
    """
<style>
.main { padding-top: 1rem; }
.hero {
    padding: 35px;
    border-radius: 18px;
    background: linear-gradient(135deg, #14213d, #243b64);
    color: white;
    margin-bottom: 25px;
}
.hero h1 { font-size: 36px; font-weight: 800; color: white; }
.hero p { font-size: 16px; color: #dce6f5; margin-bottom: 0; }
.feature-card {
    padding: 20px;
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 14px;
    min-height: 150px;
    margin-bottom: 12px;
}
.badge {
    display: inline-block;
    padding: 3px 10px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    color: white;
}
.small-text { color: #8b95a5; font-size: 13px; }
</style>
""",
    unsafe_allow_html=True,
)


settings = load_settings()

with st.sidebar:
    st.title("🎓 Classroom Monitor")
    st.caption("Eye-state based drowsiness detection")

    st.divider()
    st.subheader("System status")

    weights_ok = MIRAGE_WEIGHTS.is_file()
    phone_ok = config.PHONE_MODEL.is_file()
    st.write("Mirage weights:", "✅ available" if weights_ok else "⚠️ missing")
    st.write("Phone model best.pt:", "✅ available" if phone_ok else "⚠️ missing")
    st.write("Miarge scene sampling:", "on" if settings.mirage_enabled else "off")
    st.write("Phone detection:", "on" if settings.phone_enabled else "off")
    st.write(f"EAR threshold: {settings.ear_threshold:.2f}")
    st.write(f"Closure limit: {settings.closure_seconds:.1f}s")

    st.divider()
    st.warning(
        "Privacy: monitoring is processed locally. Inform students that "
        "monitoring is active and obtain institutional authorisation and consent."
    )


st.markdown(
    """
<div class="hero">
    <h1>🎓 AI Classroom Drowsiness Monitor</h1>
    <p>
        Real-time eye-state analysis with MediaPipe Face Mesh and OpenCV,
        Mirage object boxes and a YOLO phone detector. Local processing only.
    </p>
</div>
""",
    unsafe_allow_html=True,
)


# ----------------------------------------------------------------- overview

try:
    database = ClassroomDatabase()
    stats = overview(database)
    database_error = ""
except Exception as error:  # database problems must not blank the home page
    stats = {
        "sessions": 0,
        "observations": 0,
        ALERT: 0,
        DROWSY: 0,
        UNCERTAIN: 0,
        "students_tracked": 0,
        "last_session": None,
        "phone_events": 0,
        "objects_logged": 0,
    }
    database_error = f"{type(error).__name__}: {error}"

if database_error:
    st.error(f"History could not be read: {database_error}")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Monitoring sessions", stats["sessions"])
col2.metric("Face observations", stats["observations"])
col3.metric("Alert observations", stats[ALERT])
col4.metric("Drowsy observations", stats[DROWSY])

st.caption(
    f"Phones detected: {stats['phone_events']} · "
    f"Object boxes logged: {stats['objects_logged']}"
)

st.divider()

# --------------------------------------------------------------- navigation

st.header("Monitoring")

left, right = st.columns(2)

with left:
    st.markdown(
        """
<div class="feature-card">
    <h3>📹 Live monitoring</h3>
    <p>
    Watch the webcam feed with tracked faces, eye landmarks, per-student EAR,
    Mirage object boxes and a red phone alert. Sessions are stored in SQLite.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.page_link(
        "pages/1_Live_Monitoring.py",
        label="Open live monitoring",
        icon="📹",
        width="stretch",
    )

with right:
    st.markdown(
        """
<div class="feature-card">
    <h3>📊 Dashboard</h3>
    <p>
    Review alert, drowsy and uncertain observations per session, with
    state distribution and timeline charts.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.page_link(
        "pages/2_Dashboard.py",
        label="Open dashboard",
        icon="📊",
        width="stretch",
    )

left, right = st.columns(2)

with left:
    st.markdown(
        """
<div class="feature-card">
    <h3>🧾 Reports</h3>
    <p>
    Inspect a session, list its drowsy events and export observations as CSV.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.page_link(
        "pages/3_Reports.py",
        label="Open reports",
        icon="🧾",
        width="stretch",
    )

with right:
    st.markdown(
        """
<div class="feature-card">
    <h3>⚙️ Settings</h3>
    <p>
    Tune the EAR threshold, closure duration, blink rules and camera options,
    and check the Mirage weights and camera.
    </p>
</div>
""",
        unsafe_allow_html=True,
    )
    st.page_link(
        "pages/4_Settings.py",
        label="Open settings",
        icon="⚙️",
        width="stretch",
    )

st.divider()

# ------------------------------------------------------------------ states

st.header("States")

state_columns = st.columns(4)

for column, state, explanation in zip(
    state_columns,
    (ALERT, DROWSY, UNCERTAIN, NOT_DETECTED),
    (
        "Eyes open, no prolonged closure and no run of slow blinks.",
        "Eyes closed longer than the configured duration, or repeated slow blinks.",
        "A face is visible but the eyes cannot be measured reliably.",
        "No face is visible in the frame.",
    ),
):
    colour = {
        ALERT: "#16a34a",
        DROWSY: "#dc2626",
        UNCERTAIN: "#eab308",
        NOT_DETECTED: "#9ca3af",
    }[state]

    with column:
        st.markdown(
            f'<span class="badge" style="background:{colour}">{state}</span>',
            unsafe_allow_html=True,
        )
        st.caption(explanation)

st.divider()

# ------------------------------------------------------------------ limits

st.header("How it works")

step1, step2, step3 = st.columns(3)

with step1:
    st.subheader("1. Faces")
    st.write(
        "OpenCV reads the webcam. MediaPipe Face Mesh finds every face and "
        "its eye landmarks."
    )

with step2:
    st.subheader("2. Eyes")
    st.write(
        "Eye Aspect Ratio is computed per eye, then smoothed over time with a "
        "per-face closure timer, blink counter and drowsiness score."
    )

with step3:
    st.subheader("3. Objects and phones")
    st.write(
        "Mirage draws every object it recognises on sampled frames, and the "
        "local YOLO model raises a phone alert. Neither decides drowsiness."
    )

st.divider()

st.subheader("What this system does not do")

st.markdown(
    """
- It does not look at the retina: a webcam cannot image it. Only visible
  eyelid geometry (EAR) and blinking are measured.
- It does not identify students. Track IDs are temporary session counters.
- It does not penalise or grade anyone. Drowsiness estimates are not
  definitive evidence and must be reviewed by a person.
- It does not store photographs, face crops or biometric templates.
"""
)

files = model_files()
mirage = files["mirage.cact"]

st.caption(
    f"Mirage weights: {'present' if mirage['exists'] else 'missing'} "
    f"({mirage['size'] / 1_000_000:.1f} MB) · "
    f"Mirage provider: Cactus-Compute · model: Cactus-Compute/mirage"
)

st.divider()
st.caption(
    "AI Classroom Drowsiness Monitor · Python, OpenCV, MediaPipe, Cactus Mirage, "
    "Streamlit, SQLite"
)
