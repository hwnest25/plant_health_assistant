import streamlit as st
from PIL import Image
import numpy as np

st.set_page_config(
    page_title="Plant Health Assistant",
    page_icon="🌿",
    layout="centered"
)

st.title("Plant Health Assistant")
st.write("Upload a tomato leaf photo to detect disease.")

with st.sidebar:
    st.header("How it works")
    st.markdown("""
1. **Upload** a tomato leaf image
2. **Extract features** using MobileNetV2 (pretrained on ImageNet)
3. **Classify** the leaf with a trained Random Forest classifier
4. **Anomaly check** using Isolation Forest to flag images that look unlike any known class
5. **Result** shows the predicted disease and a confidence score
""")

uploaded_file = st.file_uploader("Choose an image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.image(image, caption="Uploaded image", use_column_width=True)
    st.info("Model not loaded yet. Classification coming soon.")

