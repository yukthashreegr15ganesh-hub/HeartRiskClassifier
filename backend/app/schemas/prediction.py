"""Pydantic schemas for prediction requests, responses, and API metadata."""

from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


EDUCATIONAL_DISCLAIMER = (
    "This application is an educational machine-learning demonstration trained on a small "
    "historical public dataset. It is not a medical device, diagnostic tool, or substitute "
    "for professional medical advice. Predictions must not be used to make healthcare decisions."
)


class PredictionInput(BaseModel):
    """Validated input schema matching the 13 UCI Cleveland Heart Disease features."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "age": 54,
                "sex": 1,
                "cp": 3,
                "trestbps": 130,
                "chol": 246,
                "fbs": 0,
                "restecg": 0,
                "thalach": 152,
                "exang": 0,
                "oldpeak": 1.0,
                "slope": 2,
                "ca": 0,
                "thal": 3,
            }
        }
    )

    age: float = Field(..., ge=18, le=110, description="Age in years (18–110)")
    sex: int = Field(..., ge=0, le=1, description="Sex indicator in dataset (1=male, 0=female)")
    cp: int = Field(
        ...,
        ge=1,
        le=4,
        description="Chest pain category (1=typical angina, 2=atypical angina, 3=non-anginal, 4=asymptomatic)",
    )
    trestbps: float = Field(..., ge=60, le=240, description="Resting blood pressure in mm Hg (60–240)")
    chol: float = Field(..., ge=80, le=650, description="Serum cholesterol in mg/dl (80–650)")
    fbs: int = Field(..., ge=0, le=1, description="Fasting blood sugar > 120 mg/dl (1=true, 0=false)")
    restecg: int = Field(
        ...,
        ge=0,
        le=2,
        description="Resting ECG category (0=normal, 1=ST-T abnormality, 2=LV hypertrophy)",
    )
    thalach: float = Field(..., ge=50, le=230, description="Maximum heart rate achieved (50–230)")
    exang: int = Field(..., ge=0, le=1, description="Exercise-induced angina (1=yes, 0=no)")
    oldpeak: float = Field(
        ..., ge=0.0, le=10.0, description="ST depression induced by exercise relative to rest (0.0–10.0)"
    )
    slope: int = Field(..., ge=1, le=3, description="Slope of peak exercise ST segment (1=upsloping, 2=flat, 3=downsloping)")
    ca: int = Field(..., ge=0, le=3, description="Number of major vessels colored by fluoroscopy (0–3)")
    thal: int = Field(..., description="Thalassemia test category in UCI coding (3=normal, 6=fixed defect, 7=reversable defect)")

    @field_validator("thal")
    @classmethod
    def validate_thal(cls, v: int) -> int:
        if v not in {3, 6, 7}:
            raise ValueError("thal must be one of {3, 6, 7} per UCI Cleveland dataset coding.")
        return v


class FeatureContribution(BaseModel):
    """Local explanation entry for a single input feature."""

    feature: str
    display_name: str
    input_value: float
    baseline_value: float
    contribution: float
    abs_contribution: float
    direction: Literal["toward_indicator_present", "toward_no_indicator", "neutral"]


class LocalExplanation(BaseModel):
    """Local additive feature explanation for a single classification output."""

    method: str
    base_probability: float
    predicted_probability: float
    top_contributions: list[FeatureContribution]
    all_contributions: list[FeatureContribution]
    causation_notice: str


class PredictionResponse(BaseModel):
    """Educational ML classification response (non-diagnostic)."""

    predicted_class: int = Field(..., description="Binary class (0=No disease indicator pattern, 1=Disease indicator pattern present)")
    predicted_label: str
    probability_indicator_present: float
    probability_no_indicator: float
    confidence_band: str
    model_name: str
    explanation: LocalExplanation
    disclaimer: str = EDUCATIONAL_DISCLAIMER
    privacy_notice: str = "Input values are processed in-memory for this demo response and are neither logged nor stored."


class HealthResponse(BaseModel):
    """API health status response."""

    status: Literal["ok", "degraded"]
    model_loaded: bool
    model_name: str | None = None
    environment: str
    version: str
