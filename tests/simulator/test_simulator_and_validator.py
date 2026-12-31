from __future__ import annotations

import numpy as np

from kavram.core.protocol import AlertPacket, Severity, ThreatVector
from kavram.defender.validator_process import ValidationSuite
from kavram.simulator.fdia_engine import JacobianFDIA
from kavram.simulator.mocker_process import StorytellerEngine
from kavram.simulator.stpa_engine import (
    MAX_PROPAGATION_STEPS,
    PropagationTopology,
    UCA_LIBRARY,
)


class _DummyMQTT:
    def __init__(self):
        self.published: list[tuple[str, str]] = []

    def publish(self, topic: str, payload: str, qos: int = 0):
        self.published.append((topic, payload))


def test_stpa_library_and_propagation_bound():
    assert len(UCA_LIBRARY) >= 1
    assert MAX_PROPAGATION_STEPS == 10
    assert {t.value for t in PropagationTopology} >= {
        "LINEAR",
        "DIVERGENT",
        "CONVERGENT",
        "CYCLIC",
        "SKIP_HOP",
    }


def test_fdia_attack_injection_modifies_vector():
    fdia = JacobianFDIA(n_sensors=7)
    base = np.array([22.0, 45.0, 450.0, 3.5, 0.03, 101.3, 70.0], dtype=np.float64)
    attacked = fdia.generate_stealthy_attack(base, target_deviation=2.5)
    assert attacked.shape == base.shape
    assert np.all(np.isfinite(attacked))
    assert not np.allclose(attacked, base)


def test_storyteller_engine_steps_without_real_mqtt():
    mqtt = _DummyMQTT()
    engine = StorytellerEngine(mqtt_client=mqtt)
    engine.step()
    assert len(mqtt.published) > 0


def test_validation_suite_evaluates_nominal_and_anomaly_packets():
    suite = ValidationSuite()
    pkt = AlertPacket(
        scenario_id="SCN-VAL-1",
        node_id="N1",
        space_name="Room 1",
        floor="Level_1",
        anomaly_score=0.88,
        severity=Severity.CRITICAL,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        sensor_snapshot={"temperature": 55.0, "CO2": 1900.0, "vibration": 0.5},
        gcn_embeddings=[0.2, 0.3],
        physics_locked=True,
    )
    res = suite.validate_packet(pkt)
    assert isinstance(res, dict)
