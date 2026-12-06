import streamlit as st
from PIL import Image, ImageOps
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

APP_DIR = os.path.dirname(__file__)
MODELS_DIR = os.path.join(APP_DIR, "..", "models")
FIGURES_DIR = os.path.join(APP_DIR, "..", "reports", "figures")

# Demo images, all from the held-out test set: no model saw them during training.
SAMPLES = {
    "Healthy": "sample_Healthy.jpg",
    "Early Blight": "sample_Early_Blight.jpg",
    "Late Blight": "sample_Late_Blight.jpg",
    "Leaf Mold": "sample_Leaf_Mold.jpg",
    "Septoria Leaf Spot": "sample_Septoria_Leaf_Spot.jpg",
    "Early Blight, the models disagree (1)": "demo_disagreement_EarlyBlight.jpg",
    "Early Blight, the models disagree (2)": "demo_disagreement_EarlyBlight_2.jpg",
}

CLASS_LABELS = {
    "Early_Blight": "Early Blight",
    "Healthy": "Healthy",
    "Late_Blight": "Late Blight",
    "Leaf_Mold": "Leaf Mold",
    "Septoria_Leaf_Spot": "Septoria Leaf Spot",
}

MEMBER_NAMES = ["Logistic Regression", "XGBoost", "SVM"]
MEMBER_NOTES = {
    "Logistic Regression": "Linear baseline. Fast and tiny, draws straight decision boundaries.",
    "XGBoost": "Gradient-boosted trees with balanced class weights. Captures non-linear patterns.",
    "SVM": "RBF-kernel support vector machine on PCA features. Smooth, curved boundaries.",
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
    background: rgba(14, 17, 23, 0.55);
}
.verdict {
    border-radius: 12px;
    padding: 26px 32px;
    margin-bottom: 8px;
    text-align: center;
}
.verdict .big {
    font-size: 40px;
    font-weight: 700;
    letter-spacing: 1px;
    line-height: 1.1;
}
.verdict .sub {
    font-size: 15px;
    margin-top: 6px;
    opacity: 0.9;
}
.verdict-healthy { background: rgba(62, 180, 137, 0.18); border: 1px solid #3eb489; }
.verdict-healthy .big { color: #4ad99b; }
.verdict-unhealthy { background: rgba(230, 126, 34, 0.16); border: 1px solid #e67e22; }
.verdict-unhealthy .big { color: #f0954e; }
.verdict-unknown { background: rgba(120, 130, 150, 0.16); border: 1px solid #8a93a6; }
.verdict-unknown .big { color: #b7c0d0; }
.safety-badge {
    display: block;
    width: 100%;
    text-align: center;
    font-size: 13px;
    padding: 10px 16px;
    border-radius: 10px;
    margin: -2px 0 20px 0;
}
.safety-ok { background: rgba(62, 180, 137, 0.14); border: 1px solid rgba(62, 180, 137, 0.5); color: #9fe3c6; }
.safety-warn { background: rgba(230, 126, 34, 0.14); border: 1px solid rgba(230, 126, 34, 0.5); color: #f0b584; }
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
    # Keyed by name so the per-model tab can show each member separately.
    members = {"Logistic Regression": lr, "XGBoost": xgb, "SVM": svm}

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


def prepare_image(file):
    """Open an image the way the training photos look: upright, RGB and square.

    Phone photos store their rotation in EXIF metadata, which PIL ignores unless asked.
    The training photos are square (256x256), so a 4:3 photo is cropped to its centre
    square instead of being squashed when it is resized to 224x224.
    """
    image = ImageOps.exif_transpose(Image.open(file)).convert("RGB")
    width, height = image.size
    side = min(width, height)
    left, top = (width - side) // 2, (height - side) // 2
    return image.crop((left, top, left + side, top + side))


def extract_features(image, extractor, preprocess_input):
    img = image.resize((224, 224))
    arr = np.array(img, dtype=np.float32)
    arr = preprocess_input(arr)
    arr = np.expand_dims(arr, axis=0)
    # float64 for safety: does not change any prediction or detector flag.
    return extractor.predict(arr, verbose=0)[0].astype(np.float64)


def member_probas(features, members):
    """Per-model probability vectors, keyed by model name."""
    x = [features]
    return {name: model.predict_proba(x)[0] for name, model in members.items()}


def anomaly_score(detector, features):
    return float(-detector["pipeline"].score_samples([features])[0])


def confidence_chart(probs, class_names):
    prob_df = pd.DataFrame({
        "Class": [CLASS_LABELS.get(c, c) for c in class_names],
        "Confidence": probs,
    }).sort_values("Confidence", ascending=True)

    fig, ax = plt.subplots(figsize=(6, 4.0))
    bars = ax.barh(prob_df["Class"], prob_df["Confidence"], color="#3eb489", height=0.75)
    ax.set_xlim(0, 1.18)
    ax.xaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: f"{x:.0%}" if x <= 1 else ""))
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.tick_params(left=False)
    for bar, val in zip(bars, prob_df["Confidence"]):
        ax.text(val + 0.02, bar.get_y() + bar.get_height() / 2,
                f"{val:.0%}", va="center", fontsize=14, fontweight="bold", color="white")
    fig.patch.set_color("#0e1117")
    ax.set_facecolor("#0e1117")
    ax.tick_params(colors="white", labelsize=12)
    ax.set_yticklabels(prob_df["Class"], fontsize=15, color="white")
    ax.xaxis.label.set_color("white")
    ax.spines["bottom"].set_color("#333")
    plt.tight_layout()
    return fig


with st.sidebar:
    st.header("How it works")
    st.markdown("""
1. **Upload** a tomato leaf image, or try one of the samples
2. **Extract features** using MobileNetV2 (pretrained on ImageNet)
3. **Classify** with an ensemble of three models (Logistic Regression, XGBoost, SVM)
4. **Safety checks** flag photos that are not a leaf, or a leaf that may have a disease the model was never trained on
5. **Read the result** across the Diagnosis, Per-model, and Model comparison tabs
""")

source = st.radio("Image source", ["Upload a photo", "Try a sample"], horizontal=True,
                  label_visibility="collapsed")
image = None
if source == "Upload a photo":
    uploaded_file = st.file_uploader("Choose a tomato leaf image", type=["jpg", "jpeg", "png"])
    if uploaded_file is not None:
        image = prepare_image(uploaded_file)
else:
    sample = st.selectbox("Sample leaf (the name is its true class)", list(SAMPLES), key="sample_select")
    st.caption("All samples come from the held-out test set, so no model saw them during training.")
    image = prepare_image(os.path.join(APP_DIR, SAMPLES[sample]))

if image is not None:

    with st.spinner("Loading models..."):
        extractor, preprocess_input, members, class_names, leaf_detector, healthy_detector = load_models()

    with st.spinner("Analysing leaf..."):
        features = extract_features(image, extractor, preprocess_input)
        per_model = member_probas(features, members)
        probs = np.mean([per_model[name] for name in MEMBER_NAMES], axis=0)
        pred_idx = int(np.argmax(probs))
        pred_class = class_names[pred_idx]
        confidence = probs[pred_idx]

        not_leaf = False
        unknown_disease = False
        if leaf_detector is not None:
            not_leaf = anomaly_score(leaf_detector, features) > leaf_detector["threshold"]
        if healthy_detector is not None and pred_class == "Healthy":
            unknown_disease = anomaly_score(healthy_detector, features) > healthy_detector["threshold"]

    label = CLASS_LABELS.get(pred_class, pred_class)
    tab_diagnosis, tab_models, tab_comparison = st.tabs(
        ["Diagnosis", "Per-model", "Model comparison"]
    )

    with tab_diagnosis:
        # Overall health verdict, shown large and first.
        if not_leaf:
            st.markdown(
                '<div class="verdict verdict-unknown">'
                '<div class="big">CANNOT ASSESS</div>'
                '<div class="sub">This does not look like a tomato leaf photo</div>'
                '</div>', unsafe_allow_html=True)
        elif pred_class == "Healthy":
            st.markdown(
                '<div class="verdict verdict-healthy">'
                '<div class="big">HEALTHY</div>'
                '<div class="sub">No disease detected</div>'
                '</div>', unsafe_allow_html=True)
        else:
            st.markdown(
                f'<div class="verdict verdict-unhealthy">'
                f'<div class="big">UNHEALTHY</div>'
                f'<div class="sub">Likely {label}</div>'
                f'</div>', unsafe_allow_html=True)

        # Compact safety-check badge directly under the verdict, so the signal
        # sits with the result instead of hanging at the bottom of the column.
        if leaf_detector is not None or healthy_detector is not None:
            if not_leaf:
                st.markdown(
                    '<div class="safety-badge safety-warn">Safety check failed. This does not '
                    'look like a tomato leaf, so the result is unreliable.</div>',
                    unsafe_allow_html=True)
            elif unknown_disease:
                st.markdown(
                    '<div class="safety-badge safety-warn">Safety check flagged this. Classified Healthy, '
                    'but it does not resemble known healthy leaves. It may have an unseen '
                    'disease. Treat with caution.</div>',
                    unsafe_allow_html=True)
            else:
                st.markdown(
                    '<div class="safety-badge safety-ok">Safety check passed. This looks '
                    'like a tomato leaf photo.</div>',
                    unsafe_allow_html=True)

        col_img, col_results = st.columns([1, 1])

        with col_img:
            st.image(image, caption="Input image (centre square, as the model sees it)", width="stretch")

        with col_results:
            if not_leaf:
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
            st.pyplot(confidence_chart(probs, class_names))
            st.caption(
                "Confidence is the average probability the three ensemble members "
                "(Logistic Regression, XGBoost, SVM) assign to each class. "
                "Scores across all classes sum to 100%."
            )

    with tab_models:
        st.subheader("What each model predicted for this image")
        st.caption(
            "The final diagnosis averages these three. They are different kinds of "
            "model and sometimes disagree, which is exactly why combining them helps."
        )

        member_preds = {}
        cols = st.columns(3)
        for col, name in zip(cols, MEMBER_NAMES):
            p = per_model[name]
            idx = int(np.argmax(p))
            member_preds[name] = class_names[idx]
            with col:
                st.markdown(f"**{name}**")
                st.markdown(f"### {CLASS_LABELS.get(class_names[idx], class_names[idx])}")
                st.markdown(f"{p[idx]:.0%} confidence")
                st.caption(MEMBER_NOTES[name])

        st.divider()
        distinct = set(member_preds.values())
        if len(distinct) == 1:
            st.success(
                f"All three models agree: **{CLASS_LABELS.get(pred_class, pred_class)}**. "
                "A unanimous ensemble is the most reliable case."
            )
        else:
            disagreement = ", ".join(
                f"{name} says {CLASS_LABELS.get(cls, cls)}"
                for name, cls in member_preds.items()
            )
            st.warning(
                f"The models disagree: {disagreement}. The ensemble resolves this by "
                f"averaging their probabilities, giving **{label}**."
            )

    with tab_comparison:
        st.subheader("How the models compare overall")
        st.caption(
            "These results are measured once on the held-out test set of 1,442 images "
            "(leaf-grouped split, no leakage). They do not depend on the image you uploaded."
        )

        comparison = pd.DataFrame([
            {"Model": "Logistic Regression (baseline)", "Test accuracy": "93.9%", "Macro F1": "0.932", "Note": "Strong, tiny, fast"},
            {"Model": "Random Forest", "Test accuracy": "84.6%", "Macro F1": "0.813", "Note": "Overfits; dropped from the ensemble"},
            {"Model": "XGBoost", "Test accuracy": "93.8%", "Macro F1": "0.929", "Note": "Ties the baseline"},
            {"Model": "SVM", "Test accuracy": "95.2%", "Macro F1": "0.946", "Note": "Best single model"},
            {"Model": "Ensemble (LR + XGBoost + SVM)", "Test accuracy": "95.6%", "Macro F1": "0.950", "Note": "Final model"},
        ])
        st.table(comparison.set_index("Model"))
        st.caption(
            "The ensemble is the best overall and beats the baseline significantly "
            "(McNemar p = 0.001). Early Blight is the hardest class for every model."
        )

        figures = [
            ("confusion_matrices_comparison.png", "Confusion matrices side by side"),
            ("roc_curves.png", "ROC curves"),
            ("precision_recall_curves.png", "Precision-recall curves"),
            ("calibration_curves.png", "Calibration: does a confidence of 90% mean 90%?"),
            ("learning_curves.png", "Learning curves (training vs cross-validation score)"),
        ]
        for fname, caption in figures:
            path = os.path.join(FIGURES_DIR, fname)
            if os.path.exists(path):
                st.image(path, caption=caption, width="stretch")
