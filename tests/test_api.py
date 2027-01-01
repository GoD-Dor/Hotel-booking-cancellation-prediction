import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.model_loader import ModelService

MANIFEST = json.loads(Path("release_manifest.json").read_text(encoding="utf-8"))
FIXTURE = MANIFEST["fixture"]


@pytest.fixture
def client():
    with TestClient(app) as c:
        yield c


def test_health_endpoint(client):
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_ready_endpoint(client):
    resp = client.get("/ready")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ready"
    assert resp.json()["model_version"] == MANIFEST["model_version"]


def test_predict_matches_golden_fixture(client):
    resp = client.post("/predict", json=FIXTURE["input"])
    assert resp.status_code == 200
    body = resp.json()
    assert body["cancellation_probability"] == pytest.approx(
        FIXTURE["probability"], abs=FIXTURE["tolerance"]
    )
    assert body["predicted_class"] == FIXTURE["class"]
    assert body["threshold"] == round(MANIFEST["threshold"], 3)
    assert body["model_version"] == MANIFEST["model_version"]


def test_predict_missing_required_field_returns_422(client):
    payload = dict(FIXTURE["input"])
    payload.pop("lead_time")
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_invalid_values_return_422(client):
    # Negative lead_time
    bad_neg = {**FIXTURE["input"], "lead_time": -5}
    assert client.post("/predict", json=bad_neg).status_code == 422

    # String instead of integer (strict type check)
    bad_type = {**FIXTURE["input"], "lead_time": "120"}
    assert client.post("/predict", json=bad_type).status_code == 422

    # Invalid hotel category
    bad_hotel = {**FIXTURE["input"], "hotel": "Luxury Hotel"}
    assert client.post("/predict", json=bad_hotel).status_code == 422


def test_predict_extra_leakage_field_returns_422(client):
    payload = {**FIXTURE["input"], "is_canceled": 1}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 422


def test_predict_unseen_category_succeeds(client):
    payload = {**FIXTURE["input"], "meal": "NEW_MEAL", "country": "UNKNOWN_XYZ"}
    resp = client.post("/predict", json=payload)
    assert resp.status_code == 200
    assert 0.0 <= resp.json()["cancellation_probability"] <= 1.0


def test_metrics_endpoint(client):
    client.get("/health")
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "http_requests_total" in resp.text


def test_missing_model_returns_503(monkeypatch):
    broken_service = ModelService(
        manifest_path="release_manifest.json",
        model_dir="non_existent_model_dir",
    )
    monkeypatch.setattr("app.main.model_service", broken_service)
    with TestClient(app) as broken_client:
        assert broken_client.get("/ready").status_code == 503
        assert broken_client.post("/predict", json=FIXTURE["input"]).status_code == 503
