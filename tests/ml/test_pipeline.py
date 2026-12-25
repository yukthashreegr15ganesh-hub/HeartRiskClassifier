"""Tests for dataset loading, preprocessing, training pipeline, and model serialization."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from scripts.preprocess_eda import (  # noqa: E402
    COLUMNS,
    FEATURE_COLUMNS,
    load_raw_cleveland,
    preprocess_cleveland,
    validate_dataset,
)
from scripts.train_models import ALL_FEATURES, build_preprocessor  # noqa: E402


def test_raw_dataset_loads_with_expected_shape():
    df = load_raw_cleveland()
    assert df.shape == (303, 14)
    assert list(df.columns) == COLUMNS


def test_dataset_validation_detects_known_missing_values_and_zero_duplicates():
    df = load_raw_cleveland()
    report = validate_dataset(df)
    assert report["validation_passed"] is True
    assert report["total_records"] == 303
    assert report["missing_values_by_column"]["ca"] == 4
    assert report["missing_values_by_column"]["thal"] == 2
    assert report["exact_duplicate_rows"] == 0


def test_binary_target_conversion():
    raw = load_raw_cleveland()
    clean = preprocess_cleveland(raw)
    assert set(clean["target"].unique()) == {0, 1}
    assert int((clean["target"] == 0).sum()) == 164
    assert int((clean["target"] == 1).sum()) == 139


def test_preprocessor_handles_missing_values_without_nan_output():
    df = pd.read_csv(ROOT_DIR / "data" / "processed" / "cleveland_clean.csv")
    X = df[ALL_FEATURES]
    preprocessor = build_preprocessor()
    X_trans = preprocessor.fit_transform(X)
    assert not np.isnan(X_trans).any()
    assert X_trans.shape[0] == 303
    assert X_trans.shape[1] > len(ALL_FEATURES)


def test_saved_model_and_artifacts_exist_and_predict():
    model_path = ROOT_DIR / "models" / "heart_risk_pipeline.joblib"
    metadata_path = ROOT_DIR / "models" / "model_metadata.json"
    metrics_path = ROOT_DIR / "models" / "evaluation_metrics.json"
    fi_path = ROOT_DIR / "models" / "feature_importance.json"

    assert model_path.exists()
    assert metadata_path.exists()
    assert metrics_path.exists()
    assert fi_path.exists()

    pipeline = joblib.load(model_path)
    sample = pd.DataFrame(
        [
            {
                "age": 54,
                "trestbps": 130,
                "chol": 246,
                "thalach": 152,
                "oldpeak": 1.0,
                "ca": 0,
                "sex": 1,
                "fbs": 0,
                "exang": 0,
                "cp": 3,
                "restecg": 0,
                "slope": 2,
                "thal": 3,
            }
        ],
        columns=ALL_FEATURES,
    )
    pred = pipeline.predict(sample)
    proba = pipeline.predict_proba(sample)
    assert pred[0] in (0, 1)
    assert proba.shape == (1, 2)
    assert pytest.approx(float(proba.sum()), rel=1e-5) == 1.0

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    assert metadata["dataset"]["total_records"] == 303
    assert set(FEATURE_COLUMNS).issubset(set(metadata["dataset"]["features"]))
