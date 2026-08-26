"""Smoke tests for the active FastAPI surface."""

from fastapi.testclient import TestClient

from serving.api.main import app


def test_health():
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_ready():
    client = TestClient(app)
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["ready"] is True
