from pathlib import Path

import streamlit as st
import torch
from PIL import Image, UnidentifiedImageError

from app.predictor import Predictor

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "models" / "model_10_epoch_gpu.pt"

st.set_page_config(
    page_title="Plant Disease Detection",
    page_icon="🌿",
    layout="centered"
)

@st.cache_resource
def load_predictor():
    return Predictor(
        str(MODEL_PATH),
        device=torch.device("cpu")
    )

st.title("🌿 Plant Disease Detection")
st.write(
    "Upload a plant leaf photograph to identify its plant "
    "and predict whether it is healthy or diseased."
)

if not MODEL_PATH.exists():
    st.error("Trained model file was not found.")
    st.stop()

try:
    with st.spinner("Loading EfficientNet-B0 model..."):
        predictor = load_predictor()
except Exception as e:
    st.error(f"Could not load model: {e}")
    st.stop()

st.caption(
    f"Model: {predictor.info['file']} | "
    f"Device: {predictor.info['device']}"
)

uploaded_file = st.file_uploader(
    "Choose a leaf image",
    type=["jpg", "jpeg", "png"]
)

if uploaded_file is not None:
    try:
        image = Image.open(uploaded_file).convert("RGB")

        st.image(
            image,
            caption="Uploaded leaf image",
            use_container_width=True
        )

        if st.button("Analyze Plant", type="primary"):
            with st.spinner("Analyzing image..."):
                result = predictor.predict(image, topk=3)

            st.subheader("Prediction Results")

            st.metric("Plant", result["plant"])
            st.metric("Disease", result["disease"])
            st.metric(
                "Disease confidence",
                f"{result['disease_confidence'] * 100:.2f}%"
            )

            if result["is_healthy"]:
                st.success("The model classified this leaf as healthy.")
            else:
                st.warning(
                    f"The model detected: {result['disease']}"
                )

            if result["disease_confidence"] < 0.5:
                st.info(
                    "Low confidence: consider uploading a clearer "
                    "leaf photograph."
                )

            st.subheader("Top Predictions")

            for item in result["top"]:
                st.write(
                    f"**{item['plant']} — {item['disease']}**"
                    f": {item['confidence'] * 100:.2f}%"
                )

    except (UnidentifiedImageError, OSError):
        st.error("Please upload a valid JPG or PNG image.")

st.divider()
st.caption("Powered by PyTorch and EfficientNet-B0")
