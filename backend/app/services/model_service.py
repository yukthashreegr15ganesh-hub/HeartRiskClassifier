"""Model and artifact loading service with graceful missing-artifact handling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.config import Settings
from app.schemas.prediction import PredictionInput, PredictionResponse
from app.services.explainer import compute_local_explanation

FEATURE_COLUMNS = [
    "age",
    "trestbps",
    "chol",
    "thalach",
    "oldpeak",
    "ca",
    "sex",
    "fbs",
    "exang",
    "cp",
    "restecg",
    "slope",
    "thal",
]


class ArtifactNotReadyError(RuntimeError):
    """Raised when required ML model or metadata artifacts are missing or unloaded."""


class ModelService:
    """Manages trained sklearn pipeline and evaluation/explainability JSON artifacts."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.pipeline: Pipeline | None = None
        self.metadata: dict[str, Any] | None = None
        self.metrics: dict[str, Any] | None = None
        self.feature_importance: dict[str, Any] | None = None
        self.explainer_context: dict[str, Any] | None = None
        self.eda_summary: dict[str, Any] | None = None
        self.load_error: str | None = None

    @property
    def is_loaded(self) -> bool:
        return self.pipeline is not None and self.metadata is not None

    def load_artifacts(self) -> None:
        """Load trained pipeline and JSON artifacts from configured directories."""
        model_dir = self.settings.model_path
        data_dir = self.settings.data_path

        self.pipeline = None
        self.metadata = None
        self.metrics = None
        self.feature_importance = None
        self.explainer_context = None
        self.eda_summary = None
        self.load_error = None

        pipeline_file = model_dir / "heart_risk_pipeline.joblib"
        if not pipeline_file.exists():
            self.load_error = f"Trained model artifact not found at {pipeline_file}"
            return

        try:
            self.pipeline = joblib.load(pipeline_file)
            self.metadata = self._read_json(model_dir / "model_metadata.json")
            self.metrics = self._read_json(model_dir / "evaluation_metrics.json")
            self.feature_importance = self._read_json(model_dir / "feature_importance.json")
            self.explainer_context = self._read_json(model_dir / "explainer_context.json")
            eda_file = data_dir / "eda_summary.json"
            if eda_file.exists():
                self.eda_summary = self._read_json(eda_file)
        except Exception as exc:
            self.pipeline = None
            self.load_error = f"Failed to load model artifacts: {exc}"

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Required artifact not found: {path}")
        return json.loads(path.read_text(encoding="utf-8"))

    def require_loaded(self) -> None:
        if not self.is_loaded:
            raise ArtifactNotReadyError(self.load_error or "Model artifacts are not loaded.")

    def get_chart_path(self, filename: str) -> Path:
        """Resolve allowed chart PNG files from models/charts or data/processed/charts."""
        allowed = {
            "confusion-matrix.png": self.settings.model_path / "charts" / "confusion_matrix.png",
            "feature-importance.png": self.settings.model_path / "charts" / "feature_importance.png",
            "roc-comparison.png": self.settings.model_path / "charts" / "roc_comparison.png",
            "target-balance.png": self.settings.data_path / "charts" / "target_balance.png",
            "feature-distributions.png": self.settings.data_path / "charts" / "feature_distributions.png",
            "correlation-heatmap.png": self.settings.data_path / "charts" / "correlation_heatmap.png",
        }
        if filename not in allowed:
            raise FileNotFoundError(f"Unknown chart requested: {filename}")
        chart_path = allowed[filename]
        if not chart_path.exists():
            raise FileNotFoundError(f"Chart file missing on disk: {chart_path}")
        return chart_path

    def predict(self, payload: PredictionInput) -> PredictionResponse:
        """Run in-memory classification and local explanation without storing or logging inputs."""
        self.require_loaded()
        assert self.pipeline is not None
        assert self.metadata is not None
        assert self.explainer_context is not None

        row = {col: getattr(payload, col) for col in FEATURE_COLUMNS}
        input_df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

        pred_class = int(self.pipeline.predict(input_df)[0])
        if hasattr(self.pipeline, "predict_proba"):
            probs = self.pipeline.predict_proba(input_df)[0]
            prob_no = float(probs[0])
            prob_yes = float(probs[1])
        else:
            prob_yes = float(pred_class)
            prob_no = 1.0 - prob_yes

        if prob_yes >= 0.70:
            band = "Higher Pattern Match (>= 70%)"
        elif prob_yes >= 0.40:
            band = "Borderline / Moderate Pattern Match (40%–69%)"
        else:
            band = "Lower Pattern Match (< 40%)"

        label = (
            "Disease Indicator Pattern Present (Class 1)"
            if pred_class == 1
            else "No Disease Indicator Pattern (Class 0)"
        )

        explanation = compute_local_explanation(
            pipeline=self.pipeline,
            input_df=input_df,
            explainer_context=self.explainer_context,
            predicted_probability=prob_yes,
        )

        return PredictionResponse(
            predicted_class=pred_class,
            predicted_label=label,
            probability_indicator_present=round(prob_yes, 4),
            probability_no_indicator=round(prob_no, 4),
            confidence_band=band,
            model_name=str(self.metadata.get("selected_model_name", "Unknown")),
            explanation=explanation,
        )
