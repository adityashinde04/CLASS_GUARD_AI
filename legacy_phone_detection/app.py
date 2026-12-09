
import streamlit as st

from src.config import CONFIG, MODEL_PATH


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title=CONFIG["app"]["name"],
    page_icon="📱",
    layout="wide",
    initial_sidebar_state="expanded"
)


APP_VERSION = CONFIG["app"]["version"]


# ==========================================
# CUSTOM CSS
# ==========================================

st.markdown("""
<style>

.main {
    padding-top: 1rem;
}

.hero {
    padding: 35px;
    border-radius: 18px;
    background: linear-gradient(135deg, #14213d, #243b64);
    color: white;
    margin-bottom: 25px;
}

.hero h1 {
    font-size: 38px;
    font-weight: 800;
    color: white;
}

.hero p {
    font-size: 17px;
    color: #dce6f5;
}

.feature-card {
    padding: 22px;
    border: 1px solid rgba(128,128,128,0.25);
    border-radius: 14px;
    min-height: 160px;
    margin-bottom: 15px;
}

.feature-card h3 {
    margin-bottom: 10px;
}

.small-text {
    color: #999999;
    font-size: 13px;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# SIDEBAR
# ==========================================

with st.sidebar:

    st.title("📱 Phone Detection")

    st.caption("AI-Based Detection System")

    st.divider()

    st.subheader("Navigation")

    st.page_link(
        "app.py",
        label="Home",
        icon="🏠"
    )

    st.page_link(
        "pages/1_Image.py",
        label="Image Detection",
        icon="🖼️"
    )

    st.page_link(
        "pages/2_Video.py",
        label="Video Detection",
        icon="🎬"
    )

    st.page_link(
        "pages/3_Live.py",
        label="Live Detection",
        icon="📹"
    )

    st.page_link(
        "pages/4_Dashboard.py",
        label="Dashboard",
        icon="📊"
    )

    st.divider()

    st.caption("PROJECT STATUS")

    if MODEL_PATH and MODEL_PATH.exists():
        st.success("YOLO Model Available")
    else:
        st.warning("YOLO Model Not Installed")

    st.caption(f"Version {APP_VERSION}")


# ==========================================
# HOME HEADER
# ==========================================

st.markdown("""
<div class="hero">

    <h1>📱 AI Phone Detection System</h1>

    <p>
        Detect mobile phones in images, videos and live streams
        using Artificial Intelligence and YOLO object detection.
    </p>

</div>
""", unsafe_allow_html=True)


# ==========================================
# WELCOME SECTION
# ==========================================

st.header("Welcome to Phone Detection")

st.write("""
This application uses a trained YOLO deep learning model
to identify mobile phones automatically.

Choose a detection mode below to get started.
""")


# ==========================================
# MODEL STATUS
# ==========================================

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        label="Application",
        value="Active",
        delta="Ready"
    )

with col2:
    st.metric(
        label="Detection Model",
        value="YOLO",
        delta="Object Detection"
    )

with col3:

    if MODEL_PATH and MODEL_PATH.exists():

        st.metric(
            label="Model Status",
            value="Available",
            delta="best.pt found"
        )

    else:

        st.metric(
            label="Model Status",
            value="Not Found",
            delta="Upload best.pt"
        )


st.divider()


# ==========================================
# DETECTION FEATURES
# ==========================================

st.header("Detection Modes")

st.write("Select one of the following detection modes.")


col1, col2 = st.columns(2)

with col1:

    st.markdown("""
    <div class="feature-card">

        <h3>🖼️ Image Detection</h3>

        <p>
        Upload JPG, PNG or WEBP images and detect
        mobile phones with bounding boxes and confidence scores.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.page_link(
        "pages/1_Image.py",
        label="Open Image Detection",
        icon="🔍",
        width="stretch"
    )


with col2:

    st.markdown("""
    <div class="feature-card">

        <h3>🎬 Video Detection</h3>

        <p>
        Upload video files and process video frames
        to identify mobile phones.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.page_link(
        "pages/2_Video.py",
        label="Open Video Detection",
        icon="▶️",
        width="stretch"
    )


col3, col4 = st.columns(2)

with col3:

    st.markdown("""
    <div class="feature-card">

        <h3>📹 Live Detection</h3>

        <p>
        Detect mobile phones through a webcam
        or supported RTSP video stream.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.page_link(
        "pages/3_Live.py",
        label="Open Live Detection",
        icon="📷",
        width="stretch"
    )


with col4:

    st.markdown("""
    <div class="feature-card">

        <h3>📊 Dashboard & Reports</h3>

        <p>
        View detection history, statistics,
        charts and downloadable reports.
        </p>

    </div>
    """, unsafe_allow_html=True)

    st.page_link(
        "pages/4_Dashboard.py",
        label="Open Dashboard",
        icon="📈",
        width="stretch"
    )


# ==========================================
# HOW IT WORKS
# ==========================================

st.divider()

st.header("How It Works")

step1, step2, step3 = st.columns(3)

with step1:

    st.subheader("1. Upload")

    st.write("""
    Upload an image or video,
    or connect a live camera.
    """)

with step2:

    st.subheader("2. AI Detection")

    st.write("""
    The trained YOLO model
    analyzes the input and detects phones.
    """)

with step3:

    st.subheader("3. Results")

    st.write("""
    View bounding boxes, confidence scores
    and detection reports.
    """)


# ==========================================
# MODEL INFORMATION
# ==========================================

st.divider()

st.header("Model Information")

info1, info2 = st.columns(2)

with info1:

    st.write("**Detection Algorithm:** YOLO")

    st.write("**Detection Class:** Mobile Phone")

    st.write("**Model File:** best.pt")

with info2:

    st.write("**Model Location:**")

    st.code("models/v1/best.pt")

    if MODEL_PATH and MODEL_PATH.exists():
        st.success("Trained model file detected.")
    else:
        st.warning(
            "Place your trained best.pt file in models/v1/"
        )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.markdown(
    f"""
    <div style="text-align:center; padding:15px;">

        <p>📱 AI-Based Phone Detection System</p>

        <p class="small-text">
        Built with Python, Streamlit and YOLO
        </p>

        <p class="small-text">
        Version {APP_VERSION}
        </p>

    </div>
    """,
    unsafe_allow_html=True
)