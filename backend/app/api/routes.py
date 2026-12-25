"""FastAPI route definitions for HeartRiskClassifier."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from app.schemas.prediction import (
    EDUCATIONAL_DISCLAIMER,
    HealthResponse,
    PredictionInput,
    PredictionResponse,
)
from app.services.model_service import ArtifactNotReadyError, ModelService

router = APIRouter()


def _get_service(request: Request) -> ModelService:
    return request.app.state.model_service


@router.get("/", tags=["System"])
def root(request: Request) -> dict:
    service = _get_service(request)
    return {
        "project": "HeartRiskClassifier",
        "title": "Heart Risk Classification Demo",
        "version": service.settings.app_version,
        "status": "running",
        "model_loaded": service.is_loaded,
        "disclaimer": EDUCATIONAL_DISCLAIMER,
        "endpoints": [
            "/health",
            "/model-info",
            "/api/metrics",
            "/api/feature-importance",
            "/api/eda",
            "/api/charts/confusion-matrix.png",
            "/api/charts/feature-importance.png",
            "/api/charts/roc-comparison.png",
            "/api/predict",
        ],
    }


@router.get("/health", response_model=HealthResponse, tags=["System"])
def health(request: Request) -> HealthResponse:
    service = _get_service(request)
    model_name = (
        service.metadata.get("selected_model_name")
        if service.is_loaded and service.metadata
        else None
    )
    return HealthResponse(
        status="ok" if service.is_loaded else "degraded",
        model_loaded=service.is_loaded,
        model_name=model_name,
        environment=service.settings.environment,
        version=service.settings.app_version,
    )


@router.get("/model-info", tags=["Model"])
def get_model_info(request: Request) -> dict:
    service = _get_service(request)
    try:
        service.require_loaded()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    return service.metadata or {}


@router.get("/api/metrics", tags=["Model"])
def get_metrics(request: Request) -> dict:
    service = _get_service(request)
    try:
        service.require_loaded()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    if service.metrics is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Evaluation metrics unavailable.")
    return service.metrics


@router.get("/api/feature-importance", tags=["Explainability"])
def get_feature_importance(request: Request) -> dict:
    service = _get_service(request)
    try:
        service.require_loaded()
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
    if service.feature_importance is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Feature importance unavailable.")
    return service.feature_importance


@router.get("/api/eda", tags=["Dataset"])
def get_eda_summary(request: Request) -> dict:
    service = _get_service(request)
    if service.eda_summary is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="EDA summary unavailable.")
    return service.eda_summary


@router.get("/api/charts/{chart_name}", tags=["Charts"])
def get_chart(chart_name: str, request: Request) -> FileResponse:
    service = _get_service(request)
    try:
        chart_path = service.get_chart_path(chart_name)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc))
    return FileResponse(path=chart_path, media_type="image/png")


@router.post("/api/predict", response_model=PredictionResponse, tags=["Prediction"])
def predict(payload: PredictionInput, request: Request) -> PredictionResponse:
    service = _get_service(request)
    try:
        return service.predict(payload)
    except ArtifactNotReadyError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))
