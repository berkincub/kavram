from __future__ import annotations

from kavram.core.protocol import AlertPacket, Severity, ThreatVector
from kavram.inference.mitigator import PhysicalMitigator


def _make_alert(
    node_id: str = "N1",
    severity: Severity = Severity.HIGH,
    threat_vector: ThreatVector = ThreatVector.SENSOR_DRIFT,
    score: float = 0.75,
    physics_locked: bool = False,
) -> AlertPacket:
    return AlertPacket(
        scenario_id="SCN-MIT-1",
        node_id=node_id,
        space_name="Lab 1",
        floor="Level_1",
        anomaly_score=score,
        severity=severity,
        threat_vector=threat_vector,
        sensor_snapshot={"temperature": 31.0},
        gcn_embeddings=[0.1, 0.2],
        physics_locked=physics_locked,
    )


def test_mitigator_respects_cooldown_window(temp_db_path):
    mit = PhysicalMitigator(cooldown_sec=30.0)
    alert = _make_alert(node_id="N_COOL", severity=Severity.HIGH)
    cmd1 = mit.mitigate(alert)
    assert cmd1 is not None
    # Second trigger within cooldown should be suppressed
    cmd2 = mit.mitigate(alert)
    assert cmd2 is None


def test_mitigator_blocks_low_score_and_low_severity(temp_db_path):
    mit = PhysicalMitigator(cooldown_sec=30.0)
    alert = _make_alert(severity=Severity.LOW, score=0.15)
    assert mit.mitigate(alert) is None


def test_mitigator_respects_safe_mode_flag(temp_db_path):
    from kavram.defender.backend.db import set_system_flag

    set_system_flag("safe_mode", 1)
    mit = PhysicalMitigator(cooldown_sec=0.0)
    alert = _make_alert(severity=Severity.CRITICAL, threat_vector=ThreatVector.THERMAL_RUNAWAY, score=0.95)
    assert mit.mitigate(alert) is None
    set_system_flag("safe_mode", 0)


def test_mitigator_does_not_mutate_physics_locked_severity(temp_db_path):
    mit = PhysicalMitigator(cooldown_sec=0.0)
    alert = _make_alert(
        severity=Severity.CRITICAL,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        score=0.96,
        physics_locked=True,
    )
    cmd = mit.mitigate(alert)
    assert cmd is not None
    assert alert.physics_locked is True
    assert alert.severity == Severity.CRITICAL
