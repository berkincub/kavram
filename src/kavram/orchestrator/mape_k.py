from __future__ import annotations

import math
from typing import Any

import numpy as np

from .event_bus import AsyncEventHorizon
from .memory import AkashicMemoryStore
from .predictive_mitigator import PredictiveZeroLatencyMitigator


class AutonomicMapekLoop:
    """Async MAPE-K (Monitor, Analyze, Plan, Execute, Knowledge) orchestrator loop."""

    def __init__(
        self,
        event_bus: AsyncEventHorizon | None = None,
        mitigator: PredictiveZeroLatencyMitigator | None = None,
        memory: AkashicMemoryStore | None = None,
        mahalanobis_threshold: float = 3.5,
    ):
        self.event_bus = event_bus or AsyncEventHorizon()
        self.mitigator = mitigator or PredictiveZeroLatencyMitigator()
        self.memory = memory
        self.mahalanobis_threshold = mahalanobis_threshold
        self.mean_vector = np.array([22.0, 0.03, 450.0], dtype=np.float64)
        self.scale_vector = np.array([3.0, 0.05, 100.0], dtype=np.float64)

    def _analyze_distance(self, sensor_event: dict[str, Any]) -> float:
        vec = np.array(
            [
                float(sensor_event.get("temperature", 22.0)),
                float(sensor_event.get("vibration", 0.03)),
                float(sensor_event.get("CO2", 450.0)),
            ],
            dtype=np.float64,
        )
        if not np.all(np.isfinite(vec)):
            return 0.0
        z = (vec - self.mean_vector) / self.scale_vector
        return float(np.sqrt(np.sum(z ** 2)))

    async def step(self, sensor_event: dict[str, Any]) -> dict[str, Any]:
        node_id = str(sensor_event.get("node_id", "unknown"))
        physics_locked = bool(sensor_event.get("physics_locked", False))

        # 1. Monitor
        await self.event_bus.publish("telemetry", sensor_event)

        # 2. Analyze
        dist = self._analyze_distance(sensor_event)
        norm_score = float(1.0 - math.exp(-0.5 * (dist / max(self.mahalanobis_threshold, 1e-6)) ** 2))
        predicted_score, should_preempt = self.mitigator.update(node_id, norm_score)

        # 3. Plan & 4. Execute
        if physics_locked:
            action = "LOCKED_OBSERVE"
        elif dist >= self.mahalanobis_threshold or should_preempt:
            action = "PREEMPTIVE_MITIGATION"
        else:
            action = "NOMINAL"

        # 5. Knowledge
        if self.memory is not None and action == "PREEMPTIVE_MITIGATION":
            self.memory.upsert_entity(
                f"incident_{node_id}",
                "incident",
                {"node_id": node_id, "distance": round(dist, 3), "action": action},
            )

        return {
            "node_id": node_id,
            "mahalanobis_distance": dist,
            "predicted_score": predicted_score,
            "action": action,
            "physics_locked": physics_locked,
        }
