import streamlit as st
import pandas as pd
from PIL import Image, UnidentifiedImageError
from uuid import uuid4

from src.config import ANNOTATED_DIR, MODEL_PATH
from src.db import save_detection
from src.ui import confidence_slider, load_detector, model_available


# ==========================================
# PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Image Detection | Phone Detection",
    page_icon="📱",
    layout="wide",
)


# ==========================================
# PAGE HEADER
# ==========================================

st.title("📱 Phone Detection - Image")

st.write(
    "Upload an image to detect mobile phones "
    "using our trained YOLO AI model."
)

st.divider()


# ==========================================
# CHECK MODEL
# ==========================================

if not model_available():

    st.error("Trained YOLO model not found!")

    st.info("Please place your trained best.pt file inside:")

    st.code("models/v1/best.pt")

    st.stop()

try:
    detector = load_detector(str(MODEL_PATH))
except Exception as error:
    st.error(f"Model loading failed: {error}")
    st.stop()


# ==========================================
# SIDEBAR SETTINGS
# ==========================================

st.sidebar.header("⚙️ Detection Settings")

confidence = confidence_slider("image_confidence")

show_details = st.sidebar.checkbox(
    "Show Detection Details",
    value=True,
)


# ==========================================
# IMAGE UPLOAD
# ==========================================

uploaded_file = st.file_uploader(
    "Upload an image",
    type=["jpg", "jpeg", "png", "webp"],
    help="Upload an image containing one or more mobile phones.",
)


# ==========================================
# IMAGE DETECTION
# ==========================================

if uploaded_file is not None:

    try:
        image = Image.open(uploaded_file).convert("RGB")
    except (UnidentifiedImageError, OSError) as error:
        st.error(f"Could not read the uploaded image: {error}")
        st.stop()

    st.subheader("Uploaded Image")

    st.image(
        image,
        caption=uploaded_file.name,
        width="stretch",
    )

    if st.button(
        "🔍 Detect Phones",
        type="primary",
        width="stretch",
    ):

        with st.spinner("AI is detecting phones..."):

            try:
                result = detector.predict(image, confidence)

                output_path = ""

                if result.annotated_image is not None:
                    output_file = (
                        ANNOTATED_DIR / f"image_{uuid4().hex[:10]}.png"
                    )
                    result.save_annotated(output_file)
                    output_path = str(output_file)

                save_detection(
                    "Image",
                    uploaded_file.name,
                    result.total,
                    result.average_confidence,
                    output_path,
                )

                st.session_state["image_result"] = {
                    "name": uploaded_file.name,
                    "result": result,
                    "output": output_path,
                }

            except Exception as error:
                st.error(f"Detection failed: {error}")


# ==========================================
# DISPLAY DETECTION RESULTS
# ==========================================

saved = st.session_state.get("image_result")

if uploaded_file is not None and saved and saved["name"] == uploaded_file.name:

    result = saved["result"]

    st.divider()

    st.subheader("🎯 Detection Results")

    if result.annotated_image is not None:
        st.image(
            result.annotated_image,
            caption="Detected Phones",
            width="stretch",
        )

    col1, col2 = st.columns(2)

    with col1:
        st.metric("Total Objects Detected", result.total)

    with col2:
        st.metric(
            "Average Confidence",
            f"{result.average_confidence * 100:.2f}%",
        )

    if show_details:

        st.subheader("Detection Details")

        if result.detections:

            detections = [
                {
                    "Object": detection.class_name,
                    "Confidence": round(detection.confidence, 3),
                    "X1": round(detection.x1, 2),
                    "Y1": round(detection.y1, 2),
                    "X2": round(detection.x2, 2),
                    "Y2": round(detection.y2, 2),
                }
                for detection in result.detections
            ]

            st.dataframe(
                pd.DataFrame(detections),
                width="stretch",
                hide_index=True,
            )

        else:
            st.warning("No phones detected in this image.")

    if saved["output"]:

        with open(saved["output"], "rb") as image_file:

            st.download_button(
                label="⬇️ Download Detected Image",
                data=image_file.read(),
                file_name="phone_detection_result.png",
                mime="image/png",
                type="primary",
            )

else:

    st.info(
        "👆 Upload an image and click Detect Phones "
        "to see the AI detection results."
    )


# ==========================================
# FOOTER
# ==========================================

st.divider()

st.caption("AI-Based Phone Detection System | Powered by YOLO")
