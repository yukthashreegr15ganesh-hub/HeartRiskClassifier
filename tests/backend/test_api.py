"""FastAPI endpoint, validation, CORS, and missing-model tests."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parents[2]
BACKEND_DIR = ROOT_DIR / "backend"
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402

VALID_PAYLOAD = {
    "age": 58,
    "sex": 1,
    "cp": 4,
    "trestbps": 140,
    "chol": 265,
    "fbs": 0,
    "restecg": 2,
    "thalach": 132,
    "exang": 1,
    "oldpeak": 2.2,
    "slope": 2,
    "ca": 2,
    "thal": 7,
}


@pytest.fixture()
def client() -> TestClient:
    app = create_app()
    with TestClient(app) as test_client:
        yield test_client


def test_root_and_health_endpoints(client: TestClient):
    root_resp = client.get("/")
    assert root_resp.status_code == 200
    root_data = root_resp.json()
    assert root_data["project"] == "HeartRiskClassifier"
    assert root_data["model_loaded"] is True
    assert "educational" in root_data["disclaimer"].lower()

    health_resp = client.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "ok"
    assert health_data["model_loaded"] is True


def test_model_info_metrics_feature_importance_and_eda(client: TestClient):
    info_resp = client.get("/model-info")
    assert info_resp.status_code == 200
    assert "selected_model_name" in info_resp.json()

    metrics_resp = client.get("/api/metrics")
    assert metrics_resp.status_code == 200
    metrics = metrics_resp.json()
    assert set(metrics["models"].keys()) == {
        "logistic_regression",
        "random_forest",
        "gradient_boosting",
    }

    fi_resp = client.get("/api/feature-importance")
    assert fi_resp.status_code == 200
    fi = fi_resp.json()
    assert len(fi["global_importance"]) == 13
    assert len(fi["permutation_importance"]) == 13
    assert "causation" in fi["causation_notice"].lower()

    eda_resp = client.get("/api/eda")
    assert eda_resp.status_code == 200
    assert eda_resp.json()["dataset"]["records"] == 303


def test_chart_endpoints_return_png(client: TestClient):
    for chart in [
        "confusion-matrix.png",
        "feature-importance.png",
        "roc-comparison.png",
        "target-balance.png",
        "feature-distributions.png",
        "correlation-heatmap.png",
    ]:
        resp = client.get(f"/api/charts/{chart}")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert resp.content[:8] == b"\x89PNG\r\n\x1a\n"

    missing_resp = client.get("/api/charts/nonexistent.png")
    assert missing_resp.status_code == 404


def test_predict_valid_input_returns_probability_and_local_explanation(client: TestClient, caplog):
    with caplog.at_level(logging.INFO):
        resp = client.post("/api/predict", json=VALID_PAYLOAD)

    assert resp.status_code == 200
    data = resp.json()
    assert data["predicted_class"] in (0, 1)
    assert 0.0 <= data["probability_indicator_present"] <= 1.0
    assert pytest.approx(
        data["probability_indicator_present"] + data["probability_no_indicator"], abs=1e-3
    ) == 1.0
    assert len(data["explanation"]["top_contributions"]) == 6
    assert len(data["explanation"]["all_contributions"]) == 13
    assert "not a medical device" in data["disclaimer"].lower()

    # Ensure sensitive prediction inputs are never logged
    log_text = caplog.text
    assert "265" not in log_text
    assert "trestbps" not in log_text


def test_predict_invalid_inputs_return_422(client: TestClient):
    bad_payload = dict(VALID_PAYLOAD)
    bad_payload["age"] = 5  # out of range
    bad_payload["thal"] = 5  # invalid UCI category (only 3, 6, 7 allowed)
    resp = client.post("/api/predict", json=bad_payload)
    assert resp.status_code == 422
    err = resp.json()
    assert "errors" in err
    fields = {e["field"] for e in err["errors"]}
    assert "age" in fields
    assert "thal" in fields


def test_cors_configuration_from_env():
    custom_settings = Settings(cors_origins="https://demo.example.com,http://localhost:5173")
    app = create_app(custom_settings)
    with TestClient(app) as c:
        preflight = c.options(
            "/api/predict",
            headers={
                "Origin": "https://demo.example.com",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert preflight.status_code == 200
        assert preflight.headers.get("access-control-allow-origin") == "https://demo.example.com"

        disallowed = c.options(
            "/api/predict",
            headers={
                "Origin": "https://evil.example.org",
                "Access-Control-Request-Method": "POST",
            },
        )
        assert "access-control-allow-origin" not in disallowed.headers


def test_missing_model_handling_returns_degraded_and_503(tmp_path: Path):
    empty_models = tmp_path / "empty_models"
    empty_models.mkdir()
    settings = Settings(model_dir=str(empty_models), data_dir=str(tmp_path))
    app = create_app(settings)
    with TestClient(app) as c:
        health = c.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "degraded"
        assert health.json()["model_loaded"] is False

        pred = c.post("/api/predict", json=VALID_PAYLOAD)
        assert pred.status_code == 503

        metrics = c.get("/api/metrics")
        assert metrics.status_code == 503
