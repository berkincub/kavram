from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from kavram.core.protocol import AlertPacket, SemanticReport, Severity, ThreatVector


def test_config_env_override_uses_tmp_dir(tmp_path: Path, monkeypatch):
    from kavram.core import config

    out_dir = tmp_path / "custom_out"
    logs_dir = tmp_path / "custom_logs"
    monkeypatch.setenv("KAVRAM_OUTPUT_DIR", str(out_dir))
    monkeypatch.setenv("KAVRAM_LOGS_DIR", str(logs_dir))

    paths = config.get_runtime_paths()
    assert paths["outputs"] == out_dir
    assert paths["logs"] == logs_dir

    ensured_out, ensured_logs = config.ensure_runtime_dirs()
    assert ensured_out == out_dir and out_dir.is_dir()
    assert ensured_logs == logs_dir and logs_dir.is_dir()


def test_db_env_override_and_schema_init(temp_db_path: Path):
    assert temp_db_path.exists()
    conn = sqlite3.connect(str(temp_db_path))
    tables = {
        row[0]
        for row in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()
    }
    conn.close()
    assert {"spaces", "space_edges", "maintenance_tickets", "sensor_readings"}.issubset(tables)


def test_alert_packet_defaults_preserve_reflex_fields():
    pkt = AlertPacket(
        scenario_id="SCN-1",
        node_id="N1",
        space_name="Room 101",
        floor="Level_1",
        anomaly_score=0.5,
        severity=Severity.MEDIUM,
        threat_vector=ThreatVector.SENSOR_DRIFT,
        sensor_snapshot={"temperature": 23.0},
        gcn_embeddings=[0.0, 0.1],
    )
    assert pkt.mitigation_triggered is False
    assert pkt.mitigation_action is None
    assert pkt.reflex_latency_ms is None
    assert pkt.physics_locked is False


def test_semantic_report_backward_compatible_defaults():
    rpt = SemanticReport(
        scenario_id="SCN-1",
        threat_vector="UNKNOWN",
        impact_magnitude=0.2,
        root_cause_inference="Sensor drift",
        counterfactual="None",
        affected_nodes=["N1"],
        propagation_path=["N1"],
        recommended_actions=["Inspect sensor"],
        llm_narrative="Nominal check",
        knowledge_graph_snapshot={},
    )
    assert rpt.reflex_mitigation_triggered is False
    assert rpt.reflex_action_taken == "Yok / Tetiklenmedi"
    assert rpt.reflex_latency_ms == 0.0
    assert rpt.propagation_topology == "LINEAR"
