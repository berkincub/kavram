import pytest

fastapi = pytest.importorskip("fastapi")
pytest.importorskip("sse_starlette")

from fastapi.testclient import TestClient
from kavram.core.config import mas_cfg


def test_cors_allowed_origin(monkeypatch):
    monkeypatch.setenv(
        "FRONTEND_HOST",
        "http://127.0.0.1:8000,http://localhost:8000",
    )

    from kavram.web.server import app

    client = TestClient(app)
    response = client.get(
        "/api/health",
        headers={"Origin": "http://127.0.0.1:8000"},
    )

    assert response.headers.get("access-control-allow-origin") == (
        "http://127.0.0.1:8000"
    )


def test_cors_disallows_unconfigured_origin(monkeypatch):
    monkeypatch.setenv(
        "FRONTEND_HOST",
        "http://127.0.0.1:8000,http://localhost:8000",
    )

    from kavram.web.server import app

    client = TestClient(app)
    response = client.get(
        "/api/health",
        headers={"Origin": "https://attacker.example.test"},
    )

    assert "access-control-allow-origin" not in response.headers


def test_ticket_action_requires_bearer_token(monkeypatch):
    monkeypatch.setattr(mas_cfg.app, "api_bearer_token", "test-secret")

    from kavram.web.server import app

    response = TestClient(app).post(
        "/api/tickets/TKT-123/action",
        json={"action": "APPROVE", "node_id": "node-1"},
    )

    assert response.status_code == 401


def test_max_pressure_requires_bearer_token(monkeypatch):
    monkeypatch.setattr(mas_cfg.app, "api_bearer_token", "test-secret")

    from kavram.web.server import app

    response = TestClient(app).post(
        "/api/max_pressure",
        json={"confirmation": "CONFIRM_MAXIMUM_PRESSURE"},
    )

    assert response.status_code == 401
