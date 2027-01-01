import os

from kavram.core.config import AppConfig


def test_frontend_hosts_default(monkeypatch):
    monkeypatch.delenv("FRONTEND_HOST", raising=False)

    assert AppConfig().frontend_hosts == [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
    ]


def test_frontend_hosts_support_comma_separated_origins(monkeypatch):
    monkeypatch.setenv(
        "FRONTEND_HOST",
        " https://dashboard.example.test , http://localhost:8000 ",
    )

    assert AppConfig().frontend_hosts == [
        "https://dashboard.example.test",
        "http://localhost:8000",
    ]


def test_frontend_hosts_reject_wildcard(monkeypatch):
    monkeypatch.setenv("FRONTEND_HOST", "http://localhost:8000,*")

    try:
        AppConfig()
    except ValueError as error:
        assert "FRONTEND_HOST" in str(error)
    else:
        raise AssertionError("Wildcard CORS origin was accepted")


def test_safe_mode_defaults_to_true(monkeypatch):
    monkeypatch.delenv("SAFE_MODE", raising=False)
    assert AppConfig().safe_mode is True


def test_api_bearer_token_defaults_to_empty(monkeypatch):
    monkeypatch.delenv("API_BEARER_TOKEN", raising=False)
    assert AppConfig().api_bearer_token == ""
