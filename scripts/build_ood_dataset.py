"""Build the out-of-distribution (OOD) feature set used by the Isolation Forest notebook.

The classifier knows five tomato classes. To test the anomaly detectors we need images
it was never trained on:

  unseen_tomato  five other PlantVillage tomato diseases
  other_crop     PlantVillage potato and bell-pepper leaves
  non_leaf       everyday photos with no leaf at all (Imagenette validation set)

Download the sources first:

  git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git
  curl -LO https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-160.tgz && tar -xzf imagenette2-160.tgz

Then run (needs TensorFlow):

  python scripts/build_ood_dataset.py --plantvillage PlantVillage-Dataset --imagenette imagenette2-160

A fixed random sample of each folder goes through the same MobileNetV2 preprocessing as
the training images (see notebooks/plant_health_eda.ipynb). The result is written to
data/processed/ood_features.parquet.
"""
import argparse
import os

import numpy as np
import pandas as pd
from PIL import Image

PER_CLASS = 200          # images sampled per PlantVillage folder
PER_NON_LEAF_CLASS = 20  # images sampled per Imagenette class (10 classes)
SEED = 42
IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png")

PLANTVILLAGE_FOLDERS = {
    "unseen_tomato": {
        "Bacterial_Spot": "Tomato___Bacterial_spot",
        "Target_Spot": "Tomato___Target_Spot",
        "Mosaic_Virus": "Tomato___Tomato_mosaic_virus",
        "Yellow_Leaf_Curl_Virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
        "Spider_Mites": "Tomato___Spider_mites Two-spotted_spider_mite",
    },
    "other_crop": {
        "Potato_Healthy": "Potato___healthy",
        "Potato_Early_Blight": "Potato___Early_blight",
        "Potato_Late_Blight": "Potato___Late_blight",
        "Pepper_Healthy": "Pepper,_bell___healthy",
        "Pepper_Bacterial_Spot": "Pepper,_bell___Bacterial_spot",
    },
}


def sample_images(folder, n, rng):
    files = sorted(f for f in os.listdir(folder) if f.lower().endswith(IMAGE_EXTENSIONS))
    if len(files) > n:
        files = sorted(rng.choice(files, n, replace=False))
    return [os.path.join(folder, f) for f in files]


def load_and_preprocess(image_path, preprocess_input, target_size=(224, 224)):
    img = Image.open(image_path).convert("RGB").resize(target_size)
    return preprocess_input(np.array(img, dtype=np.float32))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--plantvillage", required=True, help="path to the PlantVillage-Dataset clone")
    parser.add_argument("--imagenette", required=True, help="path to the extracted imagenette2-160 folder")
    parser.add_argument("--out", default="data/processed/ood_features.parquet")
    args = parser.parse_args()

    rng = np.random.default_rng(SEED)
    records = []  # (path, source, label)
    for source, folders in PLANTVILLAGE_FOLDERS.items():
        for label, folder in folders.items():
            for path in sample_images(os.path.join(args.plantvillage, "raw", "color", folder), PER_CLASS, rng):
                records.append((path, source, label))
    val_dir = os.path.join(args.imagenette, "val")
    for wnid in sorted(os.listdir(val_dir)):
        if os.path.isdir(os.path.join(val_dir, wnid)):
            for path in sample_images(os.path.join(val_dir, wnid), PER_NON_LEAF_CLASS, rng):
                records.append((path, "non_leaf", wnid))

    os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
    from tensorflow.keras.applications import MobileNetV2
    from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

    mobilenet = MobileNetV2(weights="imagenet", include_top=False, pooling="avg", input_shape=(224, 224, 3))
    batches = []
    for start in range(0, len(records), 64):
        batch = np.stack([load_and_preprocess(p, preprocess_input) for p, _, _ in records[start:start + 64]])
        batches.append(mobilenet.predict(batch, verbose=0))
    features = np.concatenate(batches).astype(np.float32)

    df = pd.DataFrame({"filename": [os.path.basename(p) for p, _, _ in records],
                       "source": [s for _, s, _ in records],
                       "label": [l for _, _, l in records]})
    df = pd.concat([df, pd.DataFrame(features, columns=[f"f{i}" for i in range(features.shape[1])])], axis=1)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    df.to_parquet(args.out, index=False, compression="zstd")
    print(df.groupby(["source", "label"]).size().to_string())
    print(f"Saved {len(df)} rows to {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
