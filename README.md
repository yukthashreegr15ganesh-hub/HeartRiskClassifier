# HeartRiskClassifier — Heart Risk Classification Demo

An educational end-to-end machine-learning web application (AIML Portfolio Project #40) demonstrating binary classification, leak-free preprocessing, model comparison, and local explainability on the official **UCI Heart Disease (Cleveland)** dataset.

> **Educational Use Notice**
>
> This application is an educational machine-learning demonstration trained on a small historical public dataset. It is not a medical device, diagnostic tool, or substitute for professional medical advice. Predictions must not be used to make healthcare decisions.

---

## Architecture

```text
HeartRiskClassifier/
├── backend/                 # FastAPI API, Pydantic validation, startup model loading, local SHAP
├── frontend/                # React + TypeScript + Vite + Tailwind CSS (light healthcare UI)
├── data/
│   ├── raw/                 # Official UCI Heart Disease Cleveland files + attribution
│   └── processed/           # Validated CSV, EDA summary JSON, and EDA PNG charts
├── models/                  # Serialized sklearn Pipeline (.joblib), metrics, metadata, charts
├── notebooks/               # Walkthrough notebook for EDA and evaluation
├── scripts/                 # Reproducible data download, EDA, and ML training scripts
├── docs/                    # Model Card, Dataset Documentation, Responsible AI, Deployment
└── tests/                   # ML pipeline & FastAPI integration test suites
```

---

## Dataset Attribution

- **Source**: [UCI Machine Learning Repository — Heart Disease (ID 45)](https://archive.ics.uci.edu/dataset/45/heart+disease)
- **Subset**: Cleveland (`processed.cleveland.data`, 303 records, 13 features)
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Citation**: Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1988). *Heart Disease* [Dataset]. UCI Machine Learning Repository. DOI: `10.24432/C52P4X`.
- **Target Mapping**: Original `num` values `0` → `0` (No disease indicator, 164 rows) and `1–4` → `1` (Disease indicator present, 139 rows).

---

## Installation

### Python Environment
```bash
pip install -r requirements.txt
```

### Frontend Environment
```bash
cd frontend
npm install
```

---

## Reproducible Data Preparation & Training

```bash
# 1. Download official UCI Cleveland dataset and attribution metadata
python scripts/download_data.py

# 2. Validate schema, check duplicates/missing values, generate EDA summary & plots
python scripts/preprocess_eda.py

# 3. Train Logistic Regression, Random Forest, and Gradient Boosting with leak-free Pipelines
python scripts/train_models.py
```

---

## Evaluation Results

All preprocessing (`SimpleImputer`, `StandardScaler`, `OneHotEncoder`) is fit exclusively inside training folds (`StratifiedKFold(n_splits=5, random_state=42)` on `n=242` train rows) and evaluated on a held-out stratified test split (`n=61`).

| Model | CV ROC-AUC | Test Accuracy | Test Precision | Test Recall | Test F1 | Test Macro F1 | Test ROC-AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **Logistic Regression (Selected)** | **0.9079** | 0.8689 | 0.8125 | 0.9286 | 0.8667 | 0.8688 | **0.9600** |
| Random Forest Classifier | 0.9026 | 0.8852 | 0.8387 | 0.9286 | 0.8814 | 0.8851 | 0.9513 |
| Gradient Boosting Classifier | 0.8853 | 0.8689 | 0.8333 | 0.8929 | 0.8621 | 0.8685 | 0.9481 |

See [docs/MODEL_CARD.md](docs/MODEL_CARD.md) for full classification reports, confusion matrix (`TN=27, FP=6, FN=2, TP=26`), and explainability notes.

---

## Running Locally

### 1. Start FastAPI Backend
```bash
cd backend
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API root: `http://127.0.0.1:8000/`
- Health check: `http://127.0.0.1:8000/health`
- Interactive OpenAPI docs: `http://127.0.0.1:8000/docs`

### 2. Start React Frontend
```bash
cd frontend
npm run dev
```
- Web UI: `http://localhost:5173`

---

## Testing

```bash
# Backend & ML pipeline tests
python -m pytest tests -v

# Frontend TypeScript check, Vitest unit tests, and Vite production build
cd frontend
npm run typecheck
npm run test
npm run build
```

---

## Visual Overview & Screenshots

- **Target Balance & Original `num` Distribution**: `data/processed/charts/target_balance.png`
- **Feature Distributions**: `data/processed/charts/feature_distributions.png`
- **Correlation Heatmap**: `data/processed/charts/correlation_heatmap.png`
- **Confusion Matrix**: `models/charts/confusion_matrix.png`
- **Global & Permutation Feature Importance**: `models/charts/feature_importance.png`
- **ROC Comparison**: `models/charts/roc_comparison.png`

---

## Limitations

- Trained on only **303 historical records** collected in 1988; does not represent modern or diverse clinical populations.
- Retrospective test metrics do **not** establish clinical validity or real-world safety.
- Feature importance and local SHAP attributions show statistical associations inside the sample, **not causation**.
- Submitted demo inputs are processed in memory and are never logged or stored. See [docs/RESPONSIBLE_AI.md](docs/RESPONSIBLE_AI.md) for full details.
