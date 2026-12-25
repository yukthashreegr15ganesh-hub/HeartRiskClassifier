# Dataset Documentation — UCI Heart Disease (Cleveland Subset)

## 1. Provenance & Licensing
- **Dataset**: Heart Disease (UCI Machine Learning Repository, ID 45)
- **Subset Used**: Cleveland (`processed.cleveland.data`)
- **Source URL**: https://archive.ics.uci.edu/dataset/45/heart+disease
- **DOI**: `10.24432/C52P4X`
- **License**: Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Creators**:
  - Andras Janosi, M.D. (Hungarian Institute of Cardiology, Budapest)
  - William Steinbrunn, M.D. (University Hospital, Zurich, Switzerland)
  - Matthias Pfisterer, M.D. (University Hospital, Basel, Switzerland)
  - Robert Detrano, M.D., Ph.D. (V.A. Medical Center, Long Beach & Cleveland Clinic Foundation)

## 2. Dataset Characteristics
- **Total Records**: 303
- **Input Features**: 13
- **Original Target (`num`)**: Integer 0–4 representing angiographic diameter narrowing categories in the 1988 dataset (`0` = 164, `1` = 55, `2` = 36, `3` = 35, `4` = 13).
- **Binary Classification Target (`target`)**:
  - `0` = No disease indicator (`num == 0`, 164 records, 54.13%)
  - `1` = Disease indicator present (`num in {1, 2, 3, 4}`, 139 records, 45.87%)

## 3. Feature Schema

| Feature | Type | Allowed Range / Categories | Missing Count | Description |
| --- | --- | --- | --- | --- |
| `age` | Continuous | 29–77 (validated 18–110) | 0 | Age in years |
| `sex` | Binary | `0` = female, `1` = male | 0 | Sex indicator in UCI coding |
| `cp` | Categorical | `1`–`4` | 0 | Chest pain type (1=typical, 2=atypical, 3=non-anginal, 4=asymptomatic) |
| `trestbps` | Continuous | 94–200 mm Hg | 0 | Resting blood pressure on admission |
| `chol` | Continuous | 126–564 mg/dl | 0 | Serum cholesterol |
| `fbs` | Binary | `0` = false, `1` = true | 0 | Fasting blood sugar > 120 mg/dl |
| `restecg` | Categorical | `0`, `1`, `2` | 0 | Resting electrocardiographic results |
| `thalach` | Continuous | 71–202 bpm | 0 | Maximum heart rate achieved |
| `exang` | Binary | `0` = no, `1` = yes | 0 | Exercise-induced angina |
| `oldpeak` | Continuous | 0.0–6.2 | 0 | ST depression induced by exercise relative to rest |
| `slope` | Categorical | `1`, `2`, `3` | 0 | Slope of peak exercise ST segment |
| `ca` | Discrete/Ordinal | `0`–`3` | 4 | Number of major vessels colored by fluoroscopy |
| `thal` | Categorical | `3` (normal), `6` (fixed), `7` (reversable) | 2 | Thalassemia stress test coding |

## 4. Data Quality & Preprocessing Strategy
- **Missing Values**: 6 missing cells (`?` in raw CSV) across 6 distinct rows (`ca`: 4, `thal`: 2; row indices 87, 166, 192, 266, 287, 302).
- **Duplicates**: 0 exact duplicate rows; 0 feature-only duplicate rows.
- **No Synthetic Inflation**: All 303 original Cleveland records are preserved without oversampling, SMOTE, or synthetic record generation.
- **Leak-Free Imputation**: Missing values are preserved as `NaN` in `data/processed/cleveland_clean.csv` and imputed exclusively inside scikit-learn `ColumnTransformer` pipelines fitted only on training data (`median` for numerical/ordinal features, `most_frequent` for binary and categorical features).
