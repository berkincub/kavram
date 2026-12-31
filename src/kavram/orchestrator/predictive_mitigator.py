from __future__ import annotations

import math
from collections import deque
from typing import Deque


class PredictiveZeroLatencyMitigator:
    """Per-node 1D Kalman filter + EMA trend predictor for proactive mitigation."""

    def __init__(
        self,
        window_size: int = 15,
        preemption_threshold: float = 0.85,
        process_noise: float = 1e-5,
        measurement_noise: float = 0.01,
    ):
        self.window_size = window_size
        self.preemption_threshold = preemption_threshold
        self.Q = process_noise
        self.R = measurement_noise
        self.history: dict[str, Deque[float]] = {}
        self.kf_state: dict[str, dict[str, float]] = {}

    def update(self, node_id: str, score: float) -> tuple[float, bool]:
        if not math.isfinite(score):
            state = self.kf_state.get(node_id)
            return (state["x"] if state else 0.0), False

        hist = self.history.setdefault(node_id, deque(maxlen=self.window_size))
        hist.append(float(score))

        state = self.kf_state.get(node_id)
        if state is None:
            state = {"x": float(score), "p": 1.0, "ema": float(score)}
            self.kf_state[node_id] = state
        else:
            x_pred = state["x"]
            p_pred = state["p"] + self.Q
            k = p_pred / (p_pred + self.R)
            state["x"] = x_pred + k * (score - x_pred)
            state["p"] = (1.0 - k) * p_pred
            alpha = 2.0 / (min(len(hist), self.window_size) + 1.0)
            state["ema"] = alpha * score + (1.0 - alpha) * state["ema"]

        trend = 0.0
        if len(hist) >= 3:
            trend = (hist[-1] - hist[0]) / max(len(hist) - 1, 1)

        predicted = max(0.0, min(1.0, state["x"] + max(0.0, trend)))
        should_preempt = predicted >= self.preemption_threshold
        return float(predicted), bool(should_preempt)
