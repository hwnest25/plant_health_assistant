# Data

## `processed/` (tracked in git)

| File | Rows | Content |
|---|---|---|
| `tomato_features.parquet` | 7,209 | The preprocessed dataset every notebook reads. One row per image: `filename`, `class`, `leaf_id`, `split` (`train`/`test`), and the 1,280 MobileNetV2 features `f0`–`f1279`. Written by `notebooks/plant_health_eda.ipynb`. |
| `ood_features.parquet` | 2,152 | Images from outside the five training classes, used to test the anomaly detectors: `filename`, `source` (`unseen_tomato`, `other_crop`, `non_leaf`), `label`, and the same 1,280 features. Written by `scripts/build_ood_dataset.py`. |

With these two files, all notebooks except the EDA notebook run without the raw images and without TensorFlow.

## Raw images (not tracked, too large)

Needed only to re-run the EDA notebook (feature extraction) or the pixel-intensity plot.

1. Download PlantVillage: `git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset.git`
2. Copy five folders from `raw/color/` into this directory under these names:

| PlantVillage folder | Copy to | Images |
|---|---|---|
| `Tomato___healthy` | `data/Healthy/` | 1,591 |
| `Tomato___Early_blight` | `data/Early_Blight/` | 1,000 |
| `Tomato___Late_blight` | `data/Late_Blight/` | 1,909 |
| `Tomato___Leaf_Mold` | `data/Leaf_Mold/` | 952 |
| `Tomato___Septoria_leaf_spot` | `data/Septoria_Leaf_Spot/` | 1,771 |

The EDA notebook drops 14 exact duplicate files, which leaves 7,209 images.

The out-of-distribution set additionally uses the Imagenette validation images; the download commands are at the top of `scripts/build_ood_dataset.py`.
