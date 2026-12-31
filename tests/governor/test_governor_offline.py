from __future__ import annotations

import requests

from kavram.core.protocol import AlertPacket, Severity, ThreatVector
from kavram.governor import governor


def _pkt(node_id: str, severity: Severity, score: float, topo: str = "LINEAR") -> AlertPacket:
    return AlertPacket(
        scenario_id="SCN-GOV-1",
        node_id=node_id,
        space_name=f"Space {node_id}",
        floor="Level_1",
        anomaly_score=score,
        severity=severity,
        threat_vector=ThreatVector.THERMAL_RUNAWAY,
        sensor_snapshot={"temperature": 38.0, "CO2": 900.0},
        gcn_embeddings=[0.1, 0.2],
        propagation_topology=topo,
    )


def test_deduplicate_batch_collapses_same_node_keeps_highest_severity():
    batch = [
        _pkt("N1", Severity.LOW, 0.3),
        _pkt("N1", Severity.CRITICAL, 0.95),
        _pkt("N2", Severity.HIGH, 0.7),
    ]
    deduped = governor._deduplicate_batch(batch)
    by_node = {p.node_id: p for p in deduped}
    assert set(by_node.keys()) == {"N1", "N2"}
    assert by_node["N1"].severity == Severity.CRITICAL


def test_extract_batch_topology_returns_valid_taxonomy():
    batch = [_pkt("N1", Severity.HIGH, 0.8, topo="CONVERGENT"), _pkt("N2", Severity.MEDIUM, 0.5)]
    topo = governor._extract_batch_topology(batch)
    assert topo in {"LINEAR", "CONVERGENT", "DIVERGENT", "CYCLIC", "SKIP_HOP"}


def test_parse_llm_response_handles_valid_json_markdown_fence_and_garbage():
    valid = governor._parse_llm_response('{"root_cause": "Valve stuck", "confidence": 0.9}')
    assert isinstance(valid, dict)
    assert valid.get("root_cause") == "Valve stuck"

    fenced = governor._parse_llm_response('```json\n{"root_cause": "Fenced"}\n```')
    assert isinstance(fenced, dict)

    garbage = governor._parse_llm_response("not json at all <<<>>>")
    assert isinstance(garbage, dict)


def test_parse_confidence_clamps_to_unit_interval():
    c_high = governor._parse_confidence("Confidence: 150%")
    c_mid = governor._parse_confidence("Confidence: 0.75")
    assert 0.0 <= c_high <= 1.0
    assert 0.0 <= c_mid <= 1.0


def test_check_ollama_health_offline_returns_false_without_raising(monkeypatch):
    def _fail_get(*args, **kwargs):
        raise requests.exceptions.ConnectionError("Ollama offline")

    monkeypatch.setattr(governor.requests, "get", _fail_get)
    assert governor.check_ollama_health(force=True) is False
