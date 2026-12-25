"""Local explainability computation for individual predictions."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.schemas.prediction import FeatureContribution, LocalExplanation

FEATURE_DISPLAY_NAMES = {
    "age": "Age (years)",
    "sex": "Sex (dataset coding)",
    "cp": "Chest Pain Type",
    "trestbps": "Resting Blood Pressure",
    "chol": "Serum Cholesterol",
    "fbs": "Fasting Blood Sugar > 120",
    "restecg": "Resting ECG",
    "thalach": "Max Heart Rate Achieved",
    "exang": "Exercise Induced Angina",
    "oldpeak": "ST Depression (oldpeak)",
    "slope": "Peak Exercise ST Slope",
    "ca": "Major Vessels Colored (ca)",
    "thal": "Thalassemia Stress Result",
}

CAUSATION_NOTICE = (
    "Local feature contributions indicate statistical associations learned from the "
    "historical UCI Cleveland dataset (n=303) and do not establish medical causation."
)


def _direction_label(value: float, tol: float = 1e-4) -> str:
    if value > tol:
        return "toward_indicator_present"
    if value < -tol:
        return "toward_no_indicator"
    return "neutral"


def compute_local_explanation(
    pipeline: Pipeline,
    input_df: pd.DataFrame,
    explainer_context: dict[str, Any],
    predicted_probability: float,
) -> LocalExplanation:
    """Compute local feature attributions for a single validated prediction row."""
    method = explainer_context.get("explanation_method", "linear_shap_exact")
    raw_baseline = explainer_context["raw_training_baseline"]
    base_prob = float(explainer_context["training_mean_predicted_probability"])
    feature_order = list(input_df.columns)
    row_values = input_df.iloc[0].to_dict()

    agg_contribs: dict[str, float] = {feat: 0.0 for feat in feature_order}

    if method == "linear_shap_exact":
        preprocessor = pipeline.named_steps["preprocessor"]
        encoded_names: list[str] = explainer_context["encoded_feature_names"]
        encoded_to_raw: dict[str, str] = explainer_context["encoded_to_raw"]
        train_enc_mean = np.array(explainer_context["train_encoded_mean"], dtype=float)
        coefs = np.array(explainer_context["coefficients"], dtype=float)

        z = preprocessor.transform(input_df)[0]
        shap_encoded = (z - train_enc_mean) * coefs
        for enc_name, contrib_val in zip(encoded_names, shap_encoded):
            raw_feat = encoded_to_raw.get(enc_name, enc_name)
            if raw_feat in agg_contribs:
                agg_contribs[raw_feat] += float(contrib_val)
        method_label = "Exact Linear SHAP (log-odds contribution vs. training mean)"
    else:
        bg_records = explainer_context.get("background_records", [])
        if bg_records:
            bg_df = pd.DataFrame(bg_records)[feature_order]
            for feat in feature_order:
                perturbed = bg_df.copy()
                perturbed[feat] = row_values[feat]
                probs = pipeline.predict_proba(perturbed)[:, 1]
                agg_contribs[feat] = float(np.mean(probs) - base_prob)
        method_label = "Interventional Marginal SHAP (probability shift vs. training background)"

    contributions: list[FeatureContribution] = []
    for feat in feature_order:
        val = round(float(agg_contribs[feat]), 4)
        contributions.append(
            FeatureContribution(
                feature=feat,
                display_name=FEATURE_DISPLAY_NAMES.get(feat, feat),
                input_value=float(row_values[feat]),
                baseline_value=float(raw_baseline.get(feat, 0.0)),
                contribution=val,
                abs_contribution=round(abs(val), 4),
                direction=_direction_label(val),
            )
        )

    contributions.sort(key=lambda item: item.abs_contribution, reverse=True)

    return LocalExplanation(
        method=method_label,
        base_probability=round(base_prob, 4),
        predicted_probability=round(float(predicted_probability), 4),
        top_contributions=contributions[:6],
        all_contributions=contributions,
        causation_notice=CAUSATION_NOTICE,
    )
