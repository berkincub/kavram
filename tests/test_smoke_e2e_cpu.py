from __future__ import annotations

import asyncio

from fastapi.testclient import TestClient

from kavram.core.protocol import AlertPacket, SemanticReport, Severity, ThreatVector
from kavram.defender.backend.db import append_audit_log
from kavram.inference.engine import _heuristic_score, enrich_with_cps_context
from kavram.inference.mitigator import PhysicalMitigator
from kavram.orchestrator import AkashicMemoryStore, AutonomicMapekLoop
from kavram.web.server import app


def test_end_to_end_cpu_pipeline_without_external_services(temp_db_path, isolated_env):
    readings = {
        "temperature": 58.0,
        "humidity": 30.0,
        "CO2": 2100.0,
        "energy_consumption": 11.0,
        "vibration": 0.45,
        "pressure": 105.0,
        "air_quality_index": 210.0,
    }
    score = _heuristic_score(readings)
    assert score > 0.85

    enriched = enrich_with_cps_context(readings, enable_cps_safety=True, enable_regime_mjls=True)
    assert "lyapunov_energy" in enriched and "regime_id" in enriched

    alert = AlertPacket(
        scenario_id="SCN-E2E-1",
        node_id="Z1_OR_1",
        space_name="Operating Room 1",
        floor="Level_1",
        anomaly_score=score,
        severity=Severity.CRITICAL,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        sensor_snapshot=readings,
        gcn_embeddings=[0.2, 0.4, 0.6],
        physics_locked=True,
    )

    mitigator = PhysicalMitigator(cooldown_sec=0.0)
    cmd = mitigator.mitigate(alert)
    assert cmd is not None

    async def _run_mapek():
        mem = AkashicMemoryStore(isolated_env["outputs"] / "e2e_mem.json")
        loop = AutonomicMapekLoop(memory=mem)
        return await loop.step({"node_id": alert.node_id, **readings})

    mapek_out = asyncio.run(_run_mapek())
    assert mapek_out["action"] == "PREEMPTIVE_MITIGATION"

    report = SemanticReport(
        scenario_id=alert.scenario_id,
        threat_vector=alert.threat_vector.value,
        impact_magnitude=score,
        root_cause_inference="Offline deterministic fallback",
        counterfactual="Thermal escalation if unmitigated",
        affected_nodes=[alert.node_id],
        propagation_path=[alert.node_id],
        recommended_actions=[cmd.action],
        llm_narrative="E2E CPU smoke test report",
        knowledge_graph_snapshot={},
        reflex_mitigation_triggered=True,
        reflex_action_taken=cmd.action,
        physics_locked=True,
    )
    assert report.to_dict()["reflex_mitigation_triggered"] is True

    append_audit_log("E2E_TEST", f"Mitigated {alert.node_id} via {cmd.action}")
    client = TestClient(app)
    assert client.get("/api/health").json()["database"] == "OK"
    logs = client.get("/api/audit_logs").json()
    assert any("E2E_TEST" in str(entry) for entry in logs)
