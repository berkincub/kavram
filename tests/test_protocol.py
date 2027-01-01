from kavram.core.protocol import (
    AlertPacket,
    MitigationCmd,
    Severity,
    ThreatVector,
)


def test_alert_packet_dataclass_instantiation():
    packet = AlertPacket(
        scenario_id="scenario-1",
        node_id="node-1",
        space_name="Test Space",
        floor="Level_1",
        anomaly_score=0.75,
        severity=Severity.HIGH,
        threat_vector=ThreatVector.UNSPECIFIED_DRIFT,
        sensor_snapshot={"temperature": 21.5},
        gcn_embeddings=[0.1, 0.2],
    )

    payload = packet.to_dict()
    assert payload["scenario_id"] == "scenario-1"
    assert payload["severity"] == "HIGH"
    assert payload["threat_vector"] == "UNSPECIFIED_DRIFT"


def test_mitigation_command_dataclass_instantiation():
    command = MitigationCmd(
        node_id="node-1",
        action="SUPPRESS",
        system="HVAC",
        severity=Severity.CRITICAL,
        reason="test",
    )

    payload = command.to_dict()
    assert payload["node_id"] == "node-1"
    assert payload["severity"] == "CRITICAL"
