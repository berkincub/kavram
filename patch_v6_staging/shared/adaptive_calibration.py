"""
Adaptive statistical calibration for semantic reports.

Goal:
- Keep impact scores stable and comparable over time.
- Prevent heavy CRITICAL concentration that collapses severity entropy.
- Use empirical CDF mapping so calibrated impacts are less skewed.
"""
from __future__ import annotations

from bisect import bisect_right, insort
from collections import deque
from dataclasses import dataclass
from typing import Deque, List

import numpy as np


@dataclass
class SeverityThresholds:
    critical: float
    high: float
    medium: float


class AdaptiveImpactCalibrator:
    """
    Rolling empirical calibrator.

    - Keeps a rolling history of raw impact values.
    - Converts each raw value to percentile rank (empirical CDF).
    - Maps percentile into [1, 10] impact range.
    - Produces dynamic severity thresholds from recent calibrated distribution.
    """

    def __init__(self, history_size: int = 500, warmup_size: int = 40):
        self.history_size = history_size
        self.warmup_size = warmup_size
        self._raw_history: Deque[float] = deque(maxlen=history_size)
        self._calibrated_history: Deque[float] = deque(maxlen=history_size)
        self._raw_sorted: List[float] = []
        self._thresholds = SeverityThresholds(critical=8.5, high=6.5, medium=4.5)

    def _rebuild_sorted(self) -> None:
        self._raw_sorted = sorted(self._raw_history)

    def _register_raw(self, raw_score: float) -> None:
        if len(self._raw_history) == self.history_size:
            # deque drops one item automatically; rebuild sorted to stay exact
            self._raw_history.append(raw_score)
            self._rebuild_sorted()
            return
        self._raw_history.append(raw_score)
        insort(self._raw_sorted, raw_score)

    def _register_calibrated(self, calibrated: float) -> None:
        self._calibrated_history.append(calibrated)

    def _percentile_rank(self, value: float) -> float:
        n = len(self._raw_sorted)
        if n == 0:
            return 0.5
        rank = bisect_right(self._raw_sorted, value)
        # keep tails open so we do not saturate to exact 1.0/10.0
        p = rank / (n + 1.0)
        return float(np.clip(p, 0.02, 0.98))

    def calibrate(self, raw_score: float) -> float:
        raw_score = float(raw_score)
        self._register_raw(raw_score)

        if len(self._raw_history) < self.warmup_size:
            # Warmup fallback: conservative linearized score to avoid early spikes.
            calibrated = 1.0 + 9.0 * float(np.clip(raw_score / 10.0, 0.0, 1.0))
        else:
            p = self._percentile_rank(raw_score)
            calibrated = 1.0 + 9.0 * p

        calibrated = float(np.clip(calibrated, 1.0, 10.0))
        self._register_calibrated(calibrated)
        self._refresh_thresholds()
        return calibrated

    def _refresh_thresholds(self) -> None:
        if len(self._calibrated_history) < self.warmup_size:
            return
        arr = np.array(self._calibrated_history, dtype=float)
        self._thresholds = SeverityThresholds(
            critical=float(np.quantile(arr, 0.85)),
            high=float(np.quantile(arr, 0.60)),
            medium=float(np.quantile(arr, 0.30)),
        )

    def classify_severity(self, impact_value: float) -> str:
        v = float(impact_value)
        t = self._thresholds
        if v >= t.critical:
            return "CRITICAL"
        if v >= t.high:
            return "HIGH"
        if v >= t.medium:
            return "MEDIUM"
        return "LOW"


# Process-level singleton calibrator for SEMANTIC_GOVERNOR runtime.
impact_calibrator = AdaptiveImpactCalibrator()

