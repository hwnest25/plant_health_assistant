import streamlit as st
from PIL import Image
import numpy as np
import joblib
import os

st.set_page_config(
    page_title="Plant Health Assistant",
    page_icon="🌿",
    layout="wide"
)

MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")

CLASS_LABELS = {
    "Early_Blight": "Early Blight",
    "Healthy": "Healthy",
    "Late_Blight": "Late Blight",
    "Leaf_Mold": "Leaf Mold",
    "Septoria_Leaf_Spot": "Septoria Leaf Spot",
}

st.markdown("""
<style>
[data-testid="stAppViewContainer"] {
    background: linear-gradient(135deg, #1a1a2e 0%, #1a3a3a 60%, #0f3460 100%);
    background-attachment: fixed;
}
[data-testid="stHeader"] {
    background: transparent;
}
[data-testid="stSidebar"] {
    background: rgba(255,255,255,0.04);
}
</style>
""", unsafe_allow_html=True)

st.title("Plant Health Assistant")
st.write("Upload a tomato leaf photo to detect disease.")


@st.cache_resource
def load_models():
    import tensorflow as tf
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from tensorflow.keras.models import Model

    base = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
    extractor = Model(inputs=base.input, outputs=base.output)

    rf = joblib.load(os.path.join(MODELS_DIR, "random_forest.pkl"))

    iso_path = os.path.join(MODELS_DIR, "isolation_forest.pkl")
    iso = joblib.load(iso_path) if os.path.exists(iso_path) else None

    return extractor, preprocess_input, rf, iso


def extract_features(image, extractor, preprocess_input):
    img = image.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    return extractor.predict(arr, verbose=0)[0]


with st.sidebar:
    st.header("How it works")
    st.markdown("""
1. **Upload** a tomato leaf image
2. **Extract features** using MobileNetV2 (pretrained on ImageNet)
3. **Classify** the leaf with a trained Random Forest
4. **Anomaly check** using Isolation Forest to flag out-of-distribution images
5. **Result** shows the predicted disease and per-class confidence
""")

uploaded_file = st.file_uploader("Choose a tomato leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Loading models..."):
        extractor, preprocess_input, rf, iso = load_models()

    with st.spinner("Analysing leaf..."):
        features = extract_features(image, extractor, preprocess_input)
        probs = rf.predict_proba([features])[0]
        pred_idx = np.argmax(probs)
        pred_class = rf.classes_[pred_idx]
        confidence = probs[pred_idx]

    col_img, col_results = st.columns([1, 1])

    with col_img:
        st.image(image, caption="Uploaded image", use_container_width=True)

    with col_results:
        label = CLASS_LABELS.get(pred_class, pred_class)
        if pred_class == "Healthy":
            st.success(f"Prediction: **{label}** ({confidence:.0%} confidence)")
        else:
            st.warning(f"Prediction: **{label}** ({confidence:.0%} confidence)")

        st.subheader("Confidence per class")
        import pandas as pd
        import matplotlib.pyplot as plt

        prob_df = pd.DataFrame({
            "Class": [CLASS_LABELS.get(c, c) for c in rf.classes_],
            "Confidence": probs,
        }).sort_values("Confidence", ascending=True)

        fig, ax = plt.subplots(figsize=(6, 3.2))
        bars = ax.barh(prob_df["Class"], prob_df["Confidence"], color="#3eb489", height=0.5)
        ax.set_xlim(0, 1.18)
        ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}" if x <= 1 else ""))
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(left=False)
        for bar, val in zip(bars, prob_df["Confidence"]):
            ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"{val:.0%}", va="center", fontsize=9, color="white")
        fig.patch.set_color("#0e1117")
        ax.set_facecolor("#0e1117")
        ax.tick_params(colors="white", labelsize=9)
        ax.xaxis.label.set_color("white")
        ax.spines["bottom"].set_color("#333")
        plt.tight_layout()
        st.pyplot(fig)

        st.caption(
            "Confidence is the fraction of trees in the Random Forest that voted for each class. "
            "A higher value means more trees agreed on that prediction. "
            "Scores across all classes sum to 100%."
        )

        if iso is not None:
            score = iso.decision_function([features])[0]
            is_anomaly = iso.predict([features])[0] == -1
            st.divider()
            st.subheader("Anomaly check")
            if is_anomaly:
                st.error(
                    f"This image looks unusual compared to the training data "
                    f"(anomaly score: {score:.3f}). The prediction above may be unreliable."
                )
            else:
                st.info(f"Image looks within the expected distribution (anomaly score: {score:.3f}).")
        else:
            st.caption("Anomaly detection model not found. Add models/isolation_forest.pkl to enable it.")
