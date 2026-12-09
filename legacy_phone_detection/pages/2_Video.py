import streamlit as st
import cv2
from pathlib import Path
from uuid import uuid4
from tempfile import NamedTemporaryFile
from concurrent.futures import ThreadPoolExecutor

from src.config import ANNOTATED_DIR, MODEL_PATH, OUTPUT_DIR
from src.db import save_detection
from src.detector import PhoneDetector
from src.ui import confidence_slider, model_available


# ==========================================
# CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Video Detection",
    page_icon="🎬",
    layout="wide",
)


# ==========================================
# BACKGROUND VIDEO PROCESSOR
# ==========================================

def process_video(
    input_path: Path,
    output_path: Path,
    confidence: float,
    source_name: str,
) -> dict:
    """Annotate every frame of a video and save a detection record."""

    detector = PhoneDetector(model_path=MODEL_PATH)

    cap = cv2.VideoCapture(str(input_path))

    if not cap.isOpened():
        cap.release()
        raise RuntimeError("Unable to open uploaded video.")

    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        if fps <= 0:
            fps = 25

        if width <= 0 or height <= 0:
            raise RuntimeError("Invalid video dimensions.")

        writer = cv2.VideoWriter(
            str(output_path),
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height),
        )

        if not writer.isOpened():
            writer.release()
            raise RuntimeError("Unable to create output video.")

        total_detections = 0
        confidence_scores = []
        processed_frames = 0

        try:
            while True:

                success, frame = cap.read()

                if not success:
                    break

                result = detector.predict(frame, confidence)

                if result.annotated_image is not None:
                    # Detector output is RGB; VideoWriter expects BGR.
                    writer.write(
                        cv2.cvtColor(
                            result.annotated_image,
                            cv2.COLOR_RGB2BGR,
                        )
                    )
                else:
                    writer.write(frame)

                processed_frames += 1

                for detection in result.detections:
                    total_detections += 1
                    confidence_scores.append(detection.confidence)

                if frame_count > 0 and processed_frames % 50 == 0:
                    print(
                        f"Processed {processed_frames}/{frame_count} frames"
                    )

        finally:
            writer.release()

    finally:
        cap.release()

    if processed_frames == 0:
        raise RuntimeError("The video did not contain any readable frames.")

    if not output_path.exists() or output_path.stat().st_size == 0:
        raise RuntimeError("Video processing did not produce an output file.")

    average_confidence = (
        sum(confidence_scores) / len(confidence_scores)
        if confidence_scores
        else 0.0
    )

    save_detection(
        "Video",
        source_name,
        total_detections,
        average_confidence,
        output_path,
    )

    return {
        "total": total_detections,
        "average_confidence": average_confidence,
        "frames": processed_frames,
        "output": str(output_path),
    }


def run_video_job(
    input_bytes: bytes,
    suffix: str,
    output_path: Path,
    confidence: float,
    source_name: str,
) -> dict:
    """Save uploads to a temporary file, process them, then clean up."""

    temp_file = NamedTemporaryFile(
        suffix=suffix,
        dir=str(OUTPUT_DIR),
        delete=False,
    )

    input_path = Path(temp_file.name)

    try:
        input_path.write_bytes(input_bytes)
        return process_video(
            input_path,
            output_path,
            confidence,
            source_name,
        )
    finally:
        input_path.unlink(missing_ok=True)


@st.cache_resource
def get_executor() -> ThreadPoolExecutor:
    return ThreadPoolExecutor(max_workers=1)


# ==========================================
# PAGE HEADER
# ==========================================

st.title("🎬 Video Phone Detection")

st.write(
    "Upload a video and let the YOLO model detect "
    "mobile phones frame by frame."
)

st.divider()


# ==========================================
# MODEL CHECK
# ==========================================

if not model_available():

    st.error("YOLO model not found.")
    st.code("models/v1/best.pt")
    st.stop()


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Detection Settings")

confidence = confidence_slider("video_confidence")


# ==========================================
# VIDEO UPLOAD
# ==========================================

uploaded_video = st.file_uploader(
    "Upload video",
    type=["mp4", "avi", "mov", "mkv"],
)

if uploaded_video is not None:

    st.video(uploaded_video)

    if st.button(
        "🚀 Start Video Detection",
        type="primary",
        width="stretch",
    ):

        job_id = uuid4().hex[:10]

        output_path = ANNOTATED_DIR / f"video_{job_id}.mp4"

        future = get_executor().submit(
            run_video_job,
            uploaded_video.getvalue(),
            Path(uploaded_video.name).suffix or ".mp4",
            output_path,
            confidence,
            uploaded_video.name,
        )

        st.session_state["video_job"] = {
            "id": job_id,
            "name": uploaded_video.name,
            "future": future,
            "output": str(output_path),
        }

        st.success("Video detection job started!")


# ==========================================
# JOB STATUS
# ==========================================

job = st.session_state.get("video_job")

if job is not None:

    st.divider()
    st.subheader("Video Processing Status")

    future = job["future"]

    if future.running():

        st.info(f"Job {job['id']} is processing {job['name']} in the background.")
        st.warning("Click Refresh Status to check whether processing is complete.")

        if st.button("🔄 Refresh Status"):
            st.rerun()

    elif future.done():

        try:
            result = future.result()

            st.success("Video processing completed!")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total Detections", result["total"])
            col2.metric("Processed Frames", result["frames"])
            col3.metric(
                "Average Confidence",
                f'{result["average_confidence"] * 100:.2f}%',
            )

            st.subheader("Processed Video")

            st.video(result["output"])

            with open(result["output"], "rb") as video_file:

                st.download_button(
                    "⬇️ Download Processed Video",
                    data=video_file.read(),
                    file_name="phone_detection_result.mp4",
                    mime="video/mp4",
                    type="primary",
                )

        except Exception as error:
            st.error(f"Video processing failed: {error}")

        if st.button("🆕 Start Another Video"):
            st.session_state.pop("video_job", None)
            st.rerun()

    else:
        st.info(f"Job {job['id']} is queued and will start shortly.")

        if st.button("🔄 Refresh Status"):
            st.rerun()


st.divider()

st.caption("AI Phone Detection | Background Video Processing")
