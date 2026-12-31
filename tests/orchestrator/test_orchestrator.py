from __future__ import annotations

import asyncio
from pathlib import Path

from kavram.orchestrator import (
    AkashicMemoryStore,
    AsyncEventHorizon,
    AutonomicMapekLoop,
    PredictiveZeroLatencyMitigator,
)


def test_event_bus_fifo_and_backpressure_evicts_oldest():
    async def _run():
        bus = AsyncEventHorizon(max_size=2)
        await bus.publish("ch", {"seq": 1})
        await bus.publish("ch", {"seq": 2})
        await bus.publish("ch", {"seq": 3})
        assert bus.qsize() == 2
        first = await bus.consume()
        second = await bus.consume()
        assert first["payload"]["seq"] == 2
        assert second["payload"]["seq"] == 3

    asyncio.run(_run())


def test_event_bus_dlq_records_failures():
    async def _run():
        bus = AsyncEventHorizon(max_size=5)
        await bus.push_dlq({"node": "N1"}, "bad payload")
        assert bus.dlq_size() == 1

    asyncio.run(_run())


def test_predictive_mitigator_stable_vs_rising_and_nan():
    mit = PredictiveZeroLatencyMitigator(window_size=5, preemption_threshold=0.85)
    for _ in range(5):
        pred, preempt = mit.update("N1", 0.2)
        assert preempt is False
        assert 0.0 <= pred <= 1.0

    for val in [0.5, 0.7, 0.82, 0.9, 0.95]:
        pred, preempt = mit.update("N2", val)
    assert preempt is True

    pred_nan, preempt_nan = mit.update("N2", float("nan"))
    assert preempt_nan is False
    assert 0.0 <= pred_nan <= 1.0


def test_memory_persists_as_json_roundtrip_and_protects_entities(tmp_path: Path):
    store_path = tmp_path / "akashic.json"
    store = AkashicMemoryStore(store_path)
    store.upsert_entity("room_101", "space", {"floor": "Level_1", "name": "Operating Room"})
    store.upsert_entity("hvac_vav_1", "device", {"zone": "Level_1"})
    store.upsert_entity("inc_1", "incident", {"desc": "thermal spike in Operating Room"})
    store.link_entities("inc_1", "room_101", relation="affects")
    store.save()

    assert store_path.exists()
    reloaded = AkashicMemoryStore(store_path)
    assert reloaded.delete_entity("room_101") is False
    assert reloaded.delete_entity("hvac_vav_1") is False
    assert reloaded.delete_entity("inc_1") is True

    hits = reloaded.query_similar("Operating Room", top_k=2)
    assert hits and hits[0]["id"] == "room_101"


def test_mapek_loop_nominal_mitigation_and_physics_locked(tmp_path: Path):
    async def _run():
        mem = AkashicMemoryStore(tmp_path / "mapek_mem.json")
        loop = AutonomicMapekLoop(memory=mem, mahalanobis_threshold=3.5)

        nom = await loop.step({"node_id": "N1", "temperature": 22.0, "vibration": 0.03, "CO2": 450.0})
        assert nom["action"] == "NOMINAL"

        locked = await loop.step(
            {"node_id": "N2", "temperature": 75.0, "vibration": 0.9, "CO2": 2500.0, "physics_locked": True}
        )
        assert locked["action"] == "LOCKED_OBSERVE"

        crit = await loop.step({"node_id": "N3", "temperature": 75.0, "vibration": 0.9, "CO2": 2500.0})
        assert crit["action"] == "PREEMPTIVE_MITIGATION"
        assert "incident_N3" in mem.graph

    asyncio.run(_run())
