# Plant Health Assistant

A tomato leaf disease classifier: upload a photo of a tomato leaf and get the most likely condition out of five classes, with a warning when the image does not look like anything the model was trained on.

**Course:** Data Science Fundamentals, Semester 3 (DHBW Mosbach) · **Lecturer:** Rhythm Bhatia · **Team:** Hope, Tamim, Rodrigo

**Live demo:** _link to be added after deployment_

## Problem

Tomato is one of the most widely grown vegetable crops, and leaf diseases such as early and late blight can destroy a large part of a harvest if they are noticed late. Telling the diseases apart by eye takes experience that hobby gardeners and small growers often lack.

**Goal:** given a photo of a single tomato leaf, predict one of five classes: Healthy, Early Blight, Late Blight, Leaf Mold or Septoria Leaf Spot.

Because the classifier always answers with one of its five classes, a second goal is to **notice when it should not be trusted**: when the photo is not a leaf, or when a leaf called "healthy" does not look like the healthy leaves seen in training.

## Approach

```
leaf photo ──► MobileNetV2 (frozen, ImageNet) ──► 1,280 features ──┬─► classifier ──► class + confidence
   224×224                                                         └─► 2 Isolation Forests ──► warnings
```

1. **Feature extraction.** Each image is resized to 224×224 and passed through MobileNetV2 pretrained on ImageNet, without its classification head. The average-pooled output is a 1,280-number description of the image. The network is not retrained.
2. **Classification.** Classic machine-learning models are trained on these features: Logistic Regression as the baseline, then Random Forest and XGBoost, and finally an ensemble that averages the predictions of three different models.
3. **Anomaly detection.** Two Isolation Forests check whether the image is a leaf photo at all, and whether a "healthy" leaf really looks healthy.

## Dataset and preprocessing

Source: the tomato subset of [PlantVillage](https://github.com/spMohanty/PlantVillage-Dataset), lab photos of single leaves on a plain background.

| Class | Images |
|---|---|
| Late Blight | 1,901 |
| Septoria Leaf Spot | 1,771 |
| Healthy | 1,585 |
| Early Blight | 1,000 |
| Leaf Mold | 952 |
| **Total** | **7,209** |

Preprocessing steps (all in `notebooks/plant_health_eda.ipynb`):

- **Quality checks.** All 7,223 files decode, and all are 256×256 RGB. 14 files are exact duplicates of another file and are dropped.
- **Class imbalance.** The largest class is twice the size of the smallest, so all results are reported as macro F1 (every class counts equally), and the split is stratified.
- **Leak-free split.** PlantVillage contains several photos of the same leaf (324 leaves, 814 images). A leaf is identified from the filename: a trailing shot counter (`Leaf 259.1`) and, in one Late Blight series, a day suffix (`Leaf 2.1 Day 12`, the same leaf photographed on several days) both mark repeat photos. The split keeps all photos of one leaf on the same side: 5,767 training and 1,442 test images, with no leaf in both.
- **Preprocessed dataset.** The features, the leaf ID and the train/test assignment are stored in `data/processed/tomato_features.parquet`, which every notebook reads. See [data/README.md](data/README.md).

## Results

All numbers are measured on the same held-out test set of 1,442 images. With a test set of this size each score is uncertain by roughly ±1–1.5 points (95% bootstrap interval, resampling whole leaves; for the ensemble, macro F1 0.937–0.961), so the close models are compared with a paired test (McNemar) instead.

| Model | Accuracy | Macro F1 | Macro ROC-AUC |
|---|---|---|---|
| Logistic Regression (baseline) | 0.939 | 0.932 | 0.995 |
| Random Forest (grid search) | 0.846 | 0.813 | 0.976 |
| XGBoost (tuned, class-weighted) | 0.938 | 0.929 | 0.994 |
| SVM (RBF kernel, tuned) | 0.952 | 0.946 | 0.990 |
| **Ensemble: Logistic Regression + XGBoost + SVM** | **0.956** | **0.950** | **0.996** |

- **The tuned XGBoost model matches the baseline but does not beat it.** The difference is within chance (McNemar test, p = 0.92). The MobileNetV2 features are already close to linearly separable, so a linear model is hard to improve on.
- **XGBoost is a large step up from the Random Forest**, mainly because it finds Early Blight far more often (recall 0.86 against 0.41).
- **An ensemble of three different models is the best classifier.** Logistic Regression, XGBoost and an SVM are wrong on partly different images, so averaging their predicted probabilities beats each of them. The gain over the baseline and over XGBoost is larger than chance (McNemar test, p = 0.001 and p < 0.001). Over the SVM alone it is not certain (p = 0.46). Adding the weak Random Forest does not help, and stacking is no better than the plain average.
- **Early Blight is the hardest class for every model** (F1 0.56 for the Random Forest, 0.85–0.88 for the other single models and 0.89 for the ensemble; the remaining classes are all at 0.92 or above, except for the Random Forest). It is most often confused with Septoria Leaf Spot and Late Blight.
- For XGBoost, using all 1,280 features works better than selecting 300 of them or compressing them with PCA.
- **Measured by plain distance the classes overlap** (silhouette score 0.06; only Healthy is clearly separated), and k-means clustering does not find the five classes without labels. The classifiers succeed because they learn from the labels which feature directions matter.

Details, confusion matrices, ROC and precision-recall curves, calibration, learning curves and error inspection are in `notebooks/plant_health_model_comparison.ipynb`; the SVM and the ensemble are in `notebooks/plant_health_ensemble.ipynb`.

### Anomaly detection

| Detector | Trained on | Result |
|---|---|---|
| Non-leaf detector | all five classes | Flags 95.5% of non-leaf photos, with 1.5% false alarms on tomato test leaves. Flags only about 7% of potato and pepper leaves. |
| Unseen-disease detector | healthy leaves only | Separates healthy from the known diseases with ROC-AUC 0.91, and from five tomato diseases outside the training set with 0.77. |

Together with the ensemble, as in the app, 6.6% of healthy test leaves and 2.0% of known-disease test leaves get a warning, and no non-leaf photo passes as "Healthy" without one.

Known limitation: tomato diseases with subtle symptoms that the classifier was never trained on (Target Spot, Spider Mites) are called "Healthy" without a warning in roughly a quarter to a third of cases (33% and 27% with the ensemble). All images come from PlantVillage's controlled conditions, so performance on field or phone photos is untested. The non-leaf test photos show ImageNet objects that MobileNetV2 was trained to recognise, so the 95.5% detection rate is probably optimistic for other kinds of images. Details are in `notebooks/plant_health_isolation_forest.ipynb`.

## Repository structure

```
app/                  Streamlit web application
data/processed/       preprocessed datasets (Parquet), tracked in git
data/<Class>/         raw images, not tracked (see data/README.md)
models/               trained models
notebooks/            analysis and training notebooks
reports/figures/      all figures produced by the notebooks
scripts/              build_ood_dataset.py: features for out-of-distribution test images
```

Notebooks, in the order they should be run:

| # | Notebook | Content |
|---|---|---|
| 1 | `plant_health_eda.ipynb` | EDA, quality checks, feature extraction, train/test split |
| 2 | `plant_health_visualisation.ipynb` | t-SNE, pixel intensities, class distances, silhouette score |
| 3 | `plant_health_logistic_regression.ipynb` | baseline model |
| 4 | `plant_health_random_forest.ipynb` | Random Forest with grid search |
| 5 | `plant_health_xgboost.ipynb` | feature selection, tuning, class weights, validation curve |
| 6 | `plant_health_ensemble.ipynb` | SVM, soft voting and stacking of the classifiers |
| 7 | `plant_health_model_comparison.ipynb` | metrics with confidence intervals, curves, calibration, bias-variance, errors, trade-offs |
| 8 | `plant_health_isolation_forest.ipynb` | the two anomaly detectors |

## How to run

Requires Python 3.12 or 3.13.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
jupyter lab notebooks/
```

`requirements.txt` pins exact versions. The `.pkl` models only load reliably under the scikit-learn version that wrote them (1.9.1), so please recreate your environment from this file instead of upgrading single packages.

TensorFlow is chosen per platform by the same file: `tensorflow-cpu` 2.21.0 on Linux and Windows, and the regular `tensorflow` 2.21.0 on macOS, where no CPU-only build exists. The old `tensorflow-macos` and `tensorflow-metal` packages are no longer used. On Python 3.14 the file falls back to the pre-release `tensorflow` 2.22.0rc1, the only build for that Python version; it was used to extract the stored features, and 2.21.0 reproduces them to within 0.00001.

Notebooks 2–8 run directly from the tracked Parquet files; they need neither the raw images nor TensorFlow (two plots that show raw images are skipped when the images are absent). When retraining, run them in this order: notebook 6 writes `models/svm.pkl`, which notebooks 7 and 8 load, and notebook 7 also needs the Random Forest model file that notebook 4 writes (30 MB, not tracked in git). Notebook 1 needs the raw images ([data/README.md](data/README.md)) and TensorFlow.

Run the app locally:

```bash
streamlit run app/app.py
```

### Deployment (Streamlit Community Cloud)

The pinned `requirements.txt` installs on Streamlit Community Cloud (Linux). When creating the app, set the main file to `app/app.py` and choose **Python 3.12 or 3.13** under *Advanced settings*. The app loads only tracked model files (the three ensemble members and the two detectors), so no untracked model is needed to deploy.

## Task split

| Area | Owner |
|---|---|
| EDA, data quality checks, MobileNetV2 feature extraction | Hope |
| Random Forest: grid search, confusion matrix, feature importance | Hope |
| Streamlit app | Hope |
| Presentation deck and figures | Hope |
| Logistic Regression baseline and cross-validation | Tamim |
| Model comparison: metrics, curves, bias-variance, error inspection | Tamim |
| Deployment | Tamim |
| Feature-space visualisation, silhouette analysis | Rodrigo |
| Leaf-grouped split and preprocessed dataset | Rodrigo |
| XGBoost: feature selection, tuning, class weights | Rodrigo |
| SVM and ensemble of classifiers | Rodrigo |
| Isolation Forest anomaly detectors, out-of-distribution test set | Rodrigo |

## Status

- [x] Data pipeline and preprocessed dataset
- [x] Baseline, Random Forest and XGBoost models
- [x] SVM and ensemble of classifiers
- [x] Model comparison and diagnostics
- [x] Anomaly detectors
- [x] Exact package versions pinned; requirements install on Streamlit Community Cloud
- [x] App updated to the final model (ensemble) and the two detectors
- [ ] Deployment to Streamlit Community Cloud
- [ ] Write-up: domain shift (Rodrigo), conclusion and limitations (Tamim), final notebook cleanup (Hope)
