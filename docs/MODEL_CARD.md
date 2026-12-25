# Model Card — HeartRiskClassifier

## Model Details
- **Model Name**: Logistic Regression (`C=0.5`, `solver='lbfgs'`, `max_iter=1000`)
- **Artifact**: `models/heart_risk_pipeline.joblib` (scikit-learn `Pipeline` with `ColumnTransformer` preprocessing + `LogisticRegression`)
- **Task**: Binary classification (`0` = No disease indicator, `1` = Disease indicator present from UCI `num` 1–4)
- **Random Seed**: `42`
- **Selection Criterion**: Primary 5-fold Stratified CV ROC-AUC (tie-breaker: CV Macro-F1, Test ROC-AUC)

## Intended Use
- **Intended**: Educational machine-learning portfolio demonstration showing tabular classification, leak-free preprocessing, model comparison, and local Linear SHAP attribution.
- **Out of Scope**: Any clinical diagnosis, medical screening, treatment decision, or personal health prediction.

## Training & Evaluation Data
- **Dataset**: UCI Heart Disease — Cleveland Subset (`n=303`, 13 features, CC BY 4.0)
- **Split**: Stratified 80/20 split (`242` train / `61` test, positive rate ~`45.9%`)
- **Preprocessing (fit on training data only)**:
  - Numerical/Ordinal (`age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca`): `SimpleImputer(strategy="median")` + `StandardScaler()`
  - Binary (`sex`, `fbs`, `exang`): `SimpleImputer(strategy="most_frequent")`
  - Categorical (`cp`, `restecg`, `slope`, `thal`): `SimpleImputer(strategy="most_frequent")` + `OneHotEncoder(handle_unknown="ignore")`

## Quantitative Evaluation Results

### 5-Fold Stratified Cross-Validation (Training Split, n=242)

| Model | CV ROC-AUC (mean ± std) | CV Macro F1 | CV Accuracy | CV Precision | CV Recall |
| --- | --- | --- | --- | --- | --- |
| **Logistic Regression (Selected)** | **0.9079 ± 0.0165** | **0.8435** | **0.8469** | **0.8864** | **0.7743** |
| Random Forest Classifier | 0.9026 ± 0.0255 | 0.8401 | 0.8428 | 0.8514 | 0.8008 |
| Gradient Boosting Classifier | 0.8853 ± 0.0232 | 0.8142 | 0.8179 | 0.8355 | 0.7644 |

### Held-Out Test Set Performance (n=61)

| Model | Accuracy | Precision | Recall | F1-Score | Macro F1 | ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression (Selected)** | **0.8689** | **0.8125** | **0.9286** | **0.8667** | **0.8688** | **0.9600** |
| Random Forest Classifier | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.8851 | 0.9513 |
| Gradient Boosting Classifier | 0.8689 | 0.8333 | 0.8929 | 0.8621 | 0.8685 | 0.9481 |

- **Selected Model Confusion Matrix (n=61)**: `TN = 27`, `FP = 6`, `FN = 2`, `TP = 26`.

## Explainability & Limitations
- **Global & Permutation Importance**: `cp`, `thal`, `ca`, `sex`, and `slope` show the strongest statistical associations in this sample. Associations do **not** establish causation.
- **Local Explanation**: Exact Linear SHAP (`w · (z − E[z])` summed to original features).
- **Key Limitations**: Small historical sample (303 records from 1988), demographic skew (~68% male), uncalibrated probabilities for clinical thresholds, and no external prospective validation.
