from __future__ import annotations

import httpx
from fastapi.testclient import TestClient

from kavram.web.server import app


def test_web_core_routes_with_isolated_db(temp_db_path):
    client = TestClient(app)
    assert client.get("/").status_code == 200
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["database"] == "OK"
    assert client.get("/api/spaces").json() == []
    assert client.get("/api/edges").json() == []
    assert client.get("/api/tickets").json() == []
    assert client.get("/api/audit_logs").status_code == 200
    assert client.get("/api/lockout").status_code == 200


def test_web_inject_lifecycle(temp_db_path):
    client = TestClient(app)
    res = client.post("/api/inject", json={"node_id": "N_WEB_1", "anomaly_type": "spike", "duration": 60})
    assert res.status_code == 200
    assert "N_WEB_1" in client.get("/api/inject").json()
    del_res = client.delete("/api/inject/N_WEB_1")
    assert del_res.status_code == 200
    assert "N_WEB_1" not in client.get("/api/inject").json()


def test_web_chat_offline_ollama_graceful(temp_db_path, monkeypatch):
    class _OfflineAsyncClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            raise httpx.ConnectError("Ollama down")

    monkeypatch.setattr(httpx, "AsyncClient", _OfflineAsyncClient)
    client = TestClient(app)
    res = client.post("/api/chat", json={"prompt": "Status?"})
    assert res.status_code == 200
    assert "Ollama not reachable" in res.json()["response"]


def test_web_manual_inject_mock_mqtt(temp_db_path, monkeypatch):
    import paho.mqtt.publish as publish

    sent = []
    monkeypatch.setattr(publish, "single", lambda topic, payload, **kw: sent.append((topic, payload)))
    client = TestClient(app)
    res = client.post("/api/manual_inject", json={"node_id": "N1", "mode": "spike"})
    assert res.status_code == 200
    assert res.json()["status"] == "ok"
    assert sent and sent[0][0] == "facility/manual_inject"
