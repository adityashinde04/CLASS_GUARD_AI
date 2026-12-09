import streamlit as st
import cv2
import time

from src.config import MODEL_PATH
from src.db import save_detection
from src.ui import confidence_slider, load_detector, model_available


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Live Detection",
    page_icon="📹",
    layout="wide",
)


# ==========================================
# HEADER
# ==========================================

st.title("📹 Live Phone Detection")

st.write(
    "Detect mobile phones using your webcam "
    "or an RTSP camera stream."
)

st.divider()


# ==========================================
# MODEL CHECK
# ==========================================

if not model_available():

    st.error("YOLO model not found.")
    st.code("models/v1/best.pt")
    st.stop()

try:
    detector = load_detector(str(MODEL_PATH))
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# SETTINGS
# ==========================================

st.sidebar.header("⚙️ Live Detection Settings")

confidence = confidence_slider("live_confidence")

duration = st.sidebar.slider(
    "Detection Duration (seconds)",
    min_value=5,
    max_value=60,
    value=15,
    step=5,
)


# ==========================================
# CAMERA SOURCE
# ==========================================

source_type = st.radio(
    "Select Camera Source",
    ["Webcam", "RTSP Stream"],
    horizontal=True,
)

if source_type == "Webcam":

    camera_index = st.number_input(
        "Camera Index",
        min_value=0,
        max_value=5,
        value=0,
        step=1,
    )

    camera_source = int(camera_index)
    source_name = f"Webcam {camera_index}"

else:

    rtsp_url = st.text_input(
        "RTSP Stream URL",
        placeholder="rtsp://username:password@192.168.1.100:554/stream",
    )

    camera_source = rtsp_url.strip()
    source_name = "RTSP Camera"


# ==========================================
# LIVE DISPLAY
# ==========================================

frame_placeholder = st.empty()
status_placeholder = st.empty()

if st.button(
    "▶️ Start Live Detection",
    type="primary",
    width="stretch",
):

    if source_type == "RTSP Stream" and not camera_source:

        st.error("Please enter a valid RTSP URL.")

    else:

        cap = cv2.VideoCapture(camera_source)

        if not cap.isOpened():

            st.error(
                "Unable to connect to camera. "
                "Check the camera index or RTSP URL."
            )

        else:

            st.success("Camera connected. Detection started!")

            start_time = time.time()
            total_detections = 0
            confidence_scores = []
            processed_frames = 0

            try:

                while time.time() - start_time < duration:

                    success, frame = cap.read()

                    if not success:
                        status_placeholder.warning(
                            "Camera stream ended or frame unavailable."
                        )
                        break

                    result = detector.predict(frame, confidence)

                    if result.annotated_image is not None:

                        frame_placeholder.image(
                            result.annotated_image,
                            caption="Live Phone Detection",
                            width="stretch",
                        )

                    processed_frames += 1

                    for detection in result.detections:
                        total_detections += 1
                        confidence_scores.append(detection.confidence)

                    status_placeholder.info(
                        f"Running... {int(time.time() - start_time)} "
                        f"/ {duration} seconds"
                    )

            except Exception as error:

                st.error(f"Live detection error: {error}")

            finally:

                cap.release()

            average_confidence = (
                sum(confidence_scores) / len(confidence_scores)
                if confidence_scores
                else 0.0
            )

            if processed_frames > 0:

                save_detection(
                    "Live",
                    source_name,
                    total_detections,
                    average_confidence,
                )

                st.success("Live detection session completed!")

                col1, col2, col3 = st.columns(3)

                col1.metric("Total Detections", total_detections)
                col2.metric("Processed Frames", processed_frames)
                col3.metric(
                    "Average Confidence",
                    f"{average_confidence * 100:.2f}%",
                )

            else:
                st.warning("No frames were processed.")


st.divider()

st.caption("AI Phone Detection | Live Camera Detection")
