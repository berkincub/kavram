import importlib
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

from kavram.core.config import mas_cfg


def _reset_db(db_module, db_path):
    db_module.DB_PATH = db_path
    if hasattr(db_module._local, "conn"):
        db_module._local.conn = None
    db_module.DB_PATH.parent.mkdir(parents=True, exist_ok=True)


@pytest.fixture
def temp_db(monkeypatch, tmp_path):
    from kavram.defender.backend import db

    db_path = tmp_path / "facility.db"
    _reset_db(db, db_path)
    db.initialize_schema()
    yield db
    if hasattr(db._local, "conn") and db._local.conn is not None:
        db._local.conn.close()
        db._local.conn = None


def test_mutating_routes_reject_missing_and_invalid_auth(temp_db):
    from fastapi.testclient import TestClient
    from kavram.web.server import app

    client = TestClient(app)
    mas_cfg.app.api_bearer_token = "test-secret"

    routes = [
        ("POST", "/api/tickets/TKT-123/action", {"action": "APPROVE"}),
        ("POST", "/api/inject", {"node_id": "node-1"}),
        ("POST", "/api/manual_inject", {"node_id": "node-1"}),
        ("DELETE", "/api/inject/node-1", None),
        ("POST", "/api/safe_mode", {"active": True}),
        ("POST", "/api/max_pressure", {"confirmation": "CONFIRM_MAXIMUM_PRESSURE"}),
    ]

    for method, path, body in routes:
        kwargs = {"json": body} if body is not None else {}
        response = getattr(client, method.lower())(path, **kwargs)
        assert response.status_code == 401

        kwargs["headers"] = {"Authorization": "Bearer wrong-secret"}
        response = getattr(client, method.lower())(path, **kwargs)
        assert response.status_code == 401

    mas_cfg.app.api_bearer_token = ""
    for method, path, body in routes:
        kwargs = {"json": body} if body is not None else {}
        response = getattr(client, method.lower())(path, **kwargs)
        assert response.status_code == 503


def test_authorized_ticket_and_max_pressure_succeed(temp_db):
    from fastapi.testclient import TestClient
    from kavram.web.server import app

    temp_db.create_ticket(
        "node-1",
        "HIGH",
        "Test ticket",
        "Test description",
    )
    mas_cfg.app.api_bearer_token = "test-secret"
    client = TestClient(app)
    headers = {"Authorization": "Bearer test-secret"}

    ticket = client.post(
        "/api/tickets/TKT-123/action",
        json={"action": "APPROVE", "node_id": "node-1"},
        headers=headers,
    )
    assert ticket.status_code in (200, 400)
    if ticket.status_code == 400:
        assert "Invalid" not in ticket.json().get("error", "")

    max_pressure = client.post(
        "/api/max_pressure",
        json={"confirmation": "CONFIRM_MAXIMUM_PRESSURE"},
        headers=headers,
    )
    assert max_pressure.status_code == 200


def test_authorized_ticket_action_success_with_valid_ticket(temp_db):
    from fastapi.testclient import TestClient
    from kavram.web.server import app

    ticket_ref = temp_db.create_ticket(
        "node-1",
        "HIGH",
        "Test ticket",
        "Test description",
    )
    mas_cfg.app.api_bearer_token = "test-secret"
    client = TestClient(app)
    response = client.post(
        f"/api/tickets/{ticket_ref}/action",
        json={"action": "APPROVE", "node_id": "node-1"},
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 200


def test_safe_mode_resolves_missing_corrupt_and_db_error(temp_db, monkeypatch):
    conn = temp_db.get_connection()
    conn.execute("DELETE FROM system_flags WHERE flag_name='safe_mode'")
    conn.commit()
    assert temp_db.resolve_safe_mode() is True

    conn.execute(
        "INSERT INTO system_flags (flag_name, flag_value) VALUES ('safe_mode', 'corrupt')"
    )
    conn.commit()
    assert temp_db.resolve_safe_mode() is True

    def raise_db_error():
        raise sqlite3.OperationalError("simulated DB read failure")

    monkeypatch.setattr(temp_db, "get_connection", raise_db_error)
    assert temp_db.resolve_safe_mode() is True


def test_physical_mitigator_suppresses_when_safe(temp_db):
    from kavram.core.protocol import AlertPacket, Severity, ThreatVector
    from kavram.inference.mitigator import PhysicalMitigator

    temp_db.set_system_flag("safe_mode", 1)

    class MqttMock:
        def __init__(self):
            self.published = []

        def publish(self, topic, payload, qos=0):
            self.published.append((topic, payload, qos))

    mqtt = MqttMock()
    mitigator = PhysicalMitigator(mqtt_client=mqtt)
    packet = AlertPacket(
        scenario_id="test",
        node_id="node-1",
        space_name="Test",
        floor="Level_1",
        anomaly_score=0.95,
        severity=Severity.CRITICAL,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        sensor_snapshot={"temperature": 40},
        gcn_embeddings=[1.0],
    )

    assert mitigator.mitigate(packet) is None
    assert mqtt.published == []


def test_db_baseline_and_flush_old_logs(temp_db):
    conn = temp_db.get_connection()
    conn.execute(
        "INSERT INTO sensor_readings (node_id, timestamp, temperature) "
        "VALUES ('node-1', datetime('now', '-2 hours'), 30.0)"
    )
    conn.commit()

    temp_db.flush_old_logs(minutes=5)
    row = conn.execute(
        "SELECT COUNT(*) FROM sensor_readings WHERE node_id='node-1'"
    ).fetchone()
    assert row[0] == 0


def test_db_migrates_legacy_safe_mode_default_but_preserves_new_setting(monkeypatch, tmp_path):
    from kavram.defender.backend import db

    db_path = tmp_path / "legacy.db"
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE system_flags (flag_name TEXT PRIMARY KEY, flag_value INTEGER, "
        "updated_at DATETIME DEFAULT CURRENT_TIMESTAMP)"
    )
    conn.execute(
        "INSERT INTO system_flags (flag_name, flag_value) VALUES ('safe_mode', 0)"
    )
    conn.commit()
    conn.close()
    _reset_db(db, db_path)
    monkeypatch.setattr(mas_cfg.app, "safe_mode", True)
    monkeypatch.setattr(mas_cfg.mocker, "mqtt_broker", "127.0.0.1")

    db.initialize_schema()
    assert db.resolve_safe_mode() is True

    db.set_system_flag("safe_mode", 0)
    db.initialize_schema()
    assert db.resolve_safe_mode() is False

    db.get_connection().close()
    db._local.conn = None


def test_mqtt_boundary_blocks_remote_without_auth(monkeypatch):
    from kavram.core.config import mqtt_actuation_allowed

    mas_cfg.app.allow_insecure_local_mqtt = False
    mas_cfg.app.mqtt_username = ""
    mas_cfg.app.mqtt_password = ""
    assert mqtt_actuation_allowed("192.0.2.10") is False

    mas_cfg.app.allow_insecure_local_mqtt = True
    assert mqtt_actuation_allowed("192.0.2.10") is True


def test_safe_mode_toggle_and_mitigator_block_remote_mqtt(temp_db):
    from fastapi.testclient import TestClient
    from kavram.core.protocol import AlertPacket, Severity, ThreatVector
    from kavram.inference.mitigator import PhysicalMitigator
    from kavram.web.server import app

    temp_db.set_system_flag("safe_mode", 1)
    mas_cfg.app.api_bearer_token = "test-secret"
    mas_cfg.app.allow_insecure_local_mqtt = False
    mas_cfg.app.mqtt_username = ""
    mas_cfg.app.mqtt_password = ""
    mas_cfg.mocker.mqtt_broker = "192.0.2.10"

    client = TestClient(app)
    response = client.post(
        "/api/safe_mode",
        json={"active": False},
        headers={"Authorization": "Bearer test-secret"},
    )
    assert response.status_code == 503
    assert temp_db.resolve_safe_mode() is True

    conn = temp_db.get_connection()
    conn.execute("UPDATE system_flags SET flag_value=0 WHERE flag_name='safe_mode'")
    conn.commit()
    assert temp_db.resolve_safe_mode() is True

    class MqttMock:
        published = []

        def publish(self, topic, payload, qos=0):
            self.published.append((topic, payload, qos))

    mqtt = MqttMock()
    mitigator = PhysicalMitigator(mqtt_client=mqtt)
    packet = AlertPacket(
        scenario_id="test",
        node_id="node-1",
        space_name="Test",
        floor="Level_1",
        anomaly_score=0.95,
        severity=Severity.CRITICAL,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        sensor_snapshot={"temperature": 40},
        gcn_embeddings=[1.0],
    )
    assert mitigator.mitigate(packet) is None
    assert mqtt.published == []


def test_clean_install_import_without_crewai(monkeypatch):
    script = r'''
import sys
import importlib.abc

class BlockCrewAI(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "crewai" or fullname.startswith("crewai."):
            raise ModuleNotFoundError("CrewAI intentionally unavailable")
        return None

sys.meta_path.insert(0, BlockCrewAI())
import kavram.core.config
import kavram.web.server
import kavram.inference.mitigator
print("clean imports passed")
'''
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=Path(__file__).resolve().parents[1],
        env={**__import__("os").environ, "PYTHONPATH": "src"},
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
