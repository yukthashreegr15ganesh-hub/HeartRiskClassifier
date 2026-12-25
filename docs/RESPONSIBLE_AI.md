# Responsible AI & Limitations Statement

> **Prominent Educational Notice**
>
> This application is an educational machine-learning demonstration trained on a small historical public dataset. It is not a medical device, diagnostic tool, or substitute for professional medical advice. Predictions must not be used to make healthcare decisions.

## 1. Intended Use & Out-of-Scope Uses
- **Intended Use**: Educational demonstration of end-to-end tabular ML engineering (reproducible data ingestion, leak-free `ColumnTransformer` pipelines, stratified cross-validation, model selection, explainability, FastAPI serving, and React UI integration).
- **Strictly Out of Scope**: Clinical diagnosis, patient triage, preventive screening, treatment planning, insurance underwriting, or estimating any real person's actual health status or future medical outcomes.

## 2. Dataset Size, Age & Representativeness
- **Small Sample Size**: The Cleveland dataset contains only **303 records** (242 training, 61 test). Small-sample classifiers exhibit high variance across splits and limited statistical power.
- **Historical Vintage (1988)**: Data was collected in the late 1980s. Diagnostic equipment, clinical definitions, population health baselines, and therapeutic standards have evolved dramatically since 1988.
- **Demographic Skew**: Approximately 68% of records (`206 / 303`) are coded `sex=1` (male), and ages center around middle-to-older adulthood (mean 54.4 years). Performance and associations cannot be assumed to generalize across underrepresented sexes, age groups, geographies, or ethnic populations.

## 3. Missing Values & Preprocessing Choices
- Six records contain missing values (`4` in `ca`, `2` in `thal`).
- Imputing missing values with training-fold median/mode avoids data leakage and preserves all 303 rows, but introduces a small assumption that missingness is non-informative.

## 4. Model Uncertainty & Calibration Limitations
- Probability outputs from `predict_proba` on a 242-sample training set are **not clinically calibrated** and carry substantial confidence-interval uncertainty.
- A high or low probability score reflects similarity to historical Cleveland training examples, **not** an individual's true probability of disease or future cardiovascular events.

## 5. Why Test Metrics Do Not Establish Clinical Validity
- Evaluating on a 61-record held-out retrospective split from the same 1988 single-center cohort measures internal statistical discrimination only.
- Clinical validity requires prospective multi-center trials, external validation on modern diverse cohorts, calibration audits, regulatory review, and clinician workflow integration—none of which apply to this educational demo.

## 6. Causation & Privacy Safeguards
- **Association ≠ Causation**: Global coefficients, permutation importance, and local SHAP attributions quantify statistical associations within this dataset; they do not prove causal biological effects.
- **No PHI Storage or Logging**: The FastAPI service processes inputs ephemerally in memory and does not persist or log prediction payloads.
