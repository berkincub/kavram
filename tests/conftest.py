from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pytest


@pytest.fixture
def isolated_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Path]:
    """Isolate runtime output, log, and database paths to tmp_path."""
    out_dir = tmp_path / "outputs"
    logs_dir = tmp_path / "logs"
    db_path = tmp_path / "facility.db"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    monkeypatch.setenv("KAVRAM_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("KAVRAM_LOGS_DIR", str(logs_dir))
    monkeypatch.setenv("KAVRAM_DB_PATH", str(db_path))
    monkeypatch.setenv("NOTION_ENABLED", "false")
    monkeypatch.setenv("POWERBI_LIVE_ENABLED", "false")
    monkeypatch.setenv("USE_CUDA", "false")
    monkeypatch.setenv("OPENAI_API_KEY", "")
    return {"outputs": out_dir, "logs": logs_dir, "db": db_path}


@pytest.fixture
def temp_db_path(isolated_env: dict[str, Path]):
    """Provide an initialized temporary SQLite database and reset connection on teardown."""
    from kavram.defender.backend import db

    if hasattr(db, "reset_connection"):
        db.reset_connection()
    db.initialize_schema()
    yield isolated_env["db"]
    if hasattr(db, "reset_connection"):
        db.reset_connection()


@pytest.fixture
def sample_sensor_readings() -> dict[str, float]:
    return {
        "temp": 22.5,
        "co2": 450.0,
        "humidity": 42.0,
        "vibration": 0.02,
        "power": 1.4,
        "pressure": 101.3,
        "occupancy": 3.0,
        "airflow": 0.85,
    }


@pytest.fixture
def sample_alert_packet():
    from kavram.core.protocol import AlertPacket, Severity, ThreatVector

    return AlertPacket(
        scenario_id="SCN-TEST-001",
        node_id="Z1_ROOM_101",
        space_name="Operating Room 1",
        floor="Level_1",
        anomaly_score=0.92,
        severity=Severity.CRITICAL,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        sensor_snapshot={"temperature": 48.0, "CO2": 1800.0, "vibration": 0.4},
        gcn_embeddings=[0.1, 0.2, 0.3],
        timestamp="2026-12-31T12:00:00",
    )
