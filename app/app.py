import streamlit as st
from PIL import Image
import numpy as np
import joblib
import os
import json
import pandas as pd
import matplotlib.pyplot as plt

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
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input
    from xgboost import XGBClassifier

    extractor = MobileNetV2(weights="imagenet", include_top=False, pooling="avg",
                            input_shape=(224, 224, 3))

    # Shared alphabetical class order. Every member outputs its probability
    # columns in this order, so the ensemble averages them positionally.
    with open(os.path.join(MODELS_DIR, "class_names.json")) as fh:
        class_names = json.load(fh)

    lr = joblib.load(os.path.join(MODELS_DIR, "logistic_regression.pkl"))
    svm = joblib.load(os.path.join(MODELS_DIR, "svm.pkl"))
    xgb = XGBClassifier()
    xgb.load_model(os.path.join(MODELS_DIR, "xgboost_model.json"))
    members = [lr, xgb, svm]

    # Guard against a silent class-order mix-up if a model file is ever replaced.
    assert list(lr.classes_) == class_names

    # Two anomaly detectors, each a dict {"pipeline", "threshold"}. A feature
    # vector is anomalous when -pipeline.score_samples(x) > threshold.
    def load_detector(name):
        path = os.path.join(MODELS_DIR, name)
        return joblib.load(path) if os.path.exists(path) else None

    leaf_detector = load_detector("leaf_anomaly_detector.pkl")
    healthy_detector = load_detector("healthy_anomaly_detector.pkl")

    return extractor, preprocess_input, members, class_names, leaf_detector, healthy_detector


def extract_features(image, extractor, preprocess_input):
    img = image.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    # Cast to float64: on the dev setup (scikit-learn 1.9.1, Python 3.13) the
    # Logistic Regression softmax raised a ufunc error on a float32 row. Harmless
    # elsewhere and does not change any prediction.
    return extractor.predict(arr, verbose=0)[0].astype(np.float64)


def ensemble_proba(features, members):
    x = [features]
    return np.mean([m.predict_proba(x)[0] for m in members], axis=0)


def anomaly_score(detector, features):
    return float(-detector["pipeline"].score_samples([features])[0])


with st.sidebar:
    st.header("How it works")
    st.markdown("""
1. **Upload** a tomato leaf image
2. **Extract features** using MobileNetV2 (pretrained on ImageNet)
3. **Classify** with an ensemble of three models (Logistic Regression, XGBoost, SVM)
4. **Safety checks** flag photos that are not a leaf, or a leaf that may have a disease the model was never trained on
5. **Result** shows the predicted disease and per-class confidence
""")

uploaded_file = st.file_uploader("Choose a tomato leaf image", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")

    with st.spinner("Loading models..."):
        extractor, preprocess_input, members, class_names, leaf_detector, healthy_detector = load_models()

    with st.spinner("Analysing leaf..."):
        features = extract_features(image, extractor, preprocess_input)
        probs = ensemble_proba(features, members)
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = probs[pred_idx]

        not_leaf = False
        unknown_disease = False
        if leaf_detector is not None:
            not_leaf = anomaly_score(leaf_detector, features) > leaf_detector["threshold"]
        if healthy_detector is not None and pred_class == "Healthy":
            unknown_disease = anomaly_score(healthy_detector, features) > healthy_detector["threshold"]

    col_img, col_results = st.columns([1, 1])

    with col_img:
        st.image(image, caption="Uploaded image", width="stretch")

    with col_results:
        label = CLASS_LABELS.get(pred_class, pred_class)
        if not_leaf:
            # The image is probably not a leaf, so do not present the class as a
            # real finding. Lead with the warning; show the guess only as muted text.
            st.error(
                "This image does not look like a tomato leaf photo, so the "
                "classifier's answer below is unlikely to be meaningful."
            )
            st.caption(f"Closest class anyway: {label} ({confidence:.0%})")
        elif pred_class == "Healthy":
            st.success(f"Prediction: **{label}** ({confidence:.0%} confidence)")
        else:
            st.warning(f"Prediction: **{label}** ({confidence:.0%} confidence)")

        if not not_leaf and confidence < 0.70:
            st.caption(
                "The model is not very confident here. Compare the per-class "
                "scores below before trusting this result."
            )

        st.subheader("Confidence per class")
        prob_df = pd.DataFrame({
            "Class": [CLASS_LABELS.get(c, c) for c in class_names],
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
            "Confidence is the average probability the three ensemble members "
            "(Logistic Regression, XGBoost, SVM) assign to each class. "
            "Scores across all classes sum to 100%."
        )

        if leaf_detector is not None or healthy_detector is not None:
            st.divider()
            st.subheader("Safety checks")
            if not_leaf:
                st.error(
                    "This image does not look like a tomato leaf photo. "
                    "The prediction above is unlikely to be meaningful."
                )
            elif unknown_disease:
                st.warning(
                    "This leaf was classified as Healthy, but it does not look like the "
                    "healthy leaves the model was trained on. It may have a disease the "
                    "model has never seen. Treat the Healthy result with caution."
                )
            else:
                st.info("No warning signs found: the image looks like a tomato leaf and the prediction is within the expected range.")
        else:
            st.caption("Anomaly detectors not found in models/. Safety checks are disabled.")
