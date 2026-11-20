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

| Task                                       | Assignee | Done |
| ------------------------------------------ | -------- | ---- |
| **Feature Extraction**               |          |      |
| Image preprocessing function               | Hope     | [x]  |
| MobileNetV2 feature extraction             | Hope     | [x]  |
| Leaf-group train/test split                | Hope     | [x]  |
| **Visualisation**                    |          |      |
| t-SNE feature space plot                   | Rodrigo  | [ ]  |
| Pixel intensity distribution               | Rodrigo  | [ ]  |
| Intra vs inter-class distance boxplot      | Rodrigo  | [ ]  |
| **Logistic Regression**              |          |      |
| Train baseline model                       | Tamim    | [ ]  |
| Confusion matrix                           | Tamim    | [ ]  |
| 5-fold cross-validation                    | Tamim    | [ ]  |
| **Random Forest**                    |          |      |
| Train and tune with GridSearchCV           | Hope     | [ ]  |
| Confusion matrix and per-class F1          | Hope     | [ ]  |
| Feature importance chart                   | Hope     | [ ]  |
| **Isolation Forest**                 |          |      |
| Train on healthy class features            | Rodrigo  | [ ]  |
| Anomaly score distributions                | Rodrigo  | [ ]  |
| Decision threshold and FPR                 | Rodrigo  | [ ]  |
| **Model Comparison**                 |          |      |
| Accuracy and F1 table: LR vs RF            | Tamim    | [ ]  |
| Overlaid confusion matrices                | Tamim    | [ ]  |
| Bias-variance analysis                     | Tamim    | [ ]  |
| **Streamlit App**                    |          |      |
| App skeleton: uploader and preprocessing   | Hope     | [ ]  |
| Feature extraction and classifier wired up | Hope     | [ ]  |
| Anomaly detection warning                  | Hope     | [ ]  |
| **Deployment**                       |          |      |
| Serialise models with joblib               | Rodrigo  | [ ]  |
| Local end-to-end test                      | Rodrigo  | [ ]  |
| Deploy to Streamlit Community Cloud        | Rodrigo  | [ ]  |
| **Write-up**                         |          |      |
| Domain shift evaluation                    | Rodrigo  | [ ]  |
| Conclusion and limitations                 | Tamim    | [ ]  |
| Final notebook cleanup                     | Hope     | [ ]  |
