# Plant Health Assistant

A tomato leaf disease classifier built with MobileNetV2 transfer learning features and scikit-learn classifiers.

## Project structure

```
data/          raw images organised by class folder
models/        serialised trained models (.pkl)
notebooks/     Jupyter notebooks
app/           Streamlit web application
```

## Setup

```bash
pip install -r requirements.txt
```

## Progress

**Feature Extraction (Hope)**
- [x] Image preprocessing function
- [x] MobileNetV2 feature extraction
- [x] Leaf-group train/test split

**Visualisation (Rodrigo)**
- [x] t-SNE feature space plot
- [x] Pixel intensity distribution
- [x] Intra vs inter-class distance boxplot

**Logistic Regression (Tamim)**
- [ ] Train baseline model
- [ ] Confusion matrix
- [ ] 5-fold cross-validation

**Random Forest (Hope)**
- [ ] Train and tune with GridSearchCV
- [ ] Confusion matrix and per-class F1
- [ ] Feature importance chart

**Isolation Forest (Rodrigo)**
- [ ] Train on healthy class features
- [ ] Anomaly score distributions
- [ ] Decision threshold and FPR

**Model Comparison (Tamim)**
- [ ] Accuracy and F1 table: LR vs RF
- [ ] Overlaid confusion matrices
- [ ] Bias-variance analysis

**Streamlit App (Hope)**
- [ ] App skeleton: uploader and preprocessing
- [ ] Feature extraction and classifier wired up
- [ ] Anomaly detection warning

**Deployment (Rodrigo)**
- [ ] Serialise models with joblib
- [ ] Local end-to-end test
- [ ] Deploy to Streamlit Community Cloud

**Write-up**
- [ ] Domain shift evaluation (Rodrigo)
- [ ] Conclusion and limitations (Tamim)
- [ ] Final notebook cleanup (Hope)
