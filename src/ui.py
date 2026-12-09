"""Reusable Streamlit UI helpers and session handling."""

import streamlit as st

from src.config import CONFIG, MODEL_PATH
from src.detector import PhoneDetector


# ==========================================
# SESSION STATE KEYS
# ==========================================

SESSION_KEYS = {
    "image_result": "image_result",
    "video_job_id": "video_job_id",
    "live_running": "live_running",
    "detection_history": "detection_history",
}


def initialize_session() -> None:
    """Initialize shared session state values."""

    defaults = {
        "image_result": None,
        "video_job_id": None,
        "live_running": False,
        "detection_history": [],
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


# ==========================================
# MODEL
# ==========================================

def model_available() -> bool:
    return bool(MODEL_PATH and MODEL_PATH.exists())


@st.cache_resource(show_spinner=False)
def load_detector(model_path: str = None) -> PhoneDetector:
    """Load and cache the YOLO detector across reruns."""

    return PhoneDetector(model_path=model_path or MODEL_PATH)


def confidence_slider(key: str = "confidence") -> float:
    """Shared confidence slider used by every detection page."""

    default = float(CONFIG["model"]["confidence"])

    return st.sidebar.slider(
        "Confidence Threshold",
        min_value=0.10,
        max_value=1.00,
        value=default,
        step=0.05,
        key=key,
    )


# ==========================================
# PAGE HEADER
# ==========================================

def page_header(title: str, description: str = None, icon: str = None) -> None:

    heading = f"{icon} {title}" if icon else title

    st.title(heading)

    if description:
        st.write(description)

    st.divider()


# ==========================================
# STATISTICS
# ==========================================

def show_metrics(
    total_detections=0,
    average_confidence=0,
    total_sessions=0,
) -> None:

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Detections", total_detections)
    col2.metric(
        "Average Confidence",
        f"{average_confidence * 100:.2f}%",
    )
    col3.metric("Total Sessions", total_sessions)


# ==========================================
# STATUS MESSAGE
# ==========================================

def show_status(message: str, status: str = "info") -> None:

    status_functions = {
        "success": st.success,
        "error": st.error,
        "warning": st.warning,
        "info": st.info,
    }

    status_functions.get(status, st.info)(message)


# ==========================================
# MODEL STATUS
# ==========================================

def model_status(available: bool) -> None:

    if available:
        st.success("YOLO model is available.")
    else:
        st.warning("YOLO model is not installed.")


# ==========================================
# FOOTER
# ==========================================

def show_footer() -> None:

    st.divider()

    st.caption(
        "AI-Based Phone Detection System | "
        "Powered by Python, Streamlit and YOLO"
    )
