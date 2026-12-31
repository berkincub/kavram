"""
data/sensor_simulator.py — Realistic Multi-Channel Sensor Simulator
====================================================================
Generates synthetic time-series sensor data for building facility management.

Sensor channels (sensor_dim=8):
    0  temperature        [°C]      18–28 °C baseline with day/night swing
    1  humidity           [%RH]     35–65 % baseline
    2  CO2                [ppm]     400–1200 ppm occupancy-driven
    3  energy_consumption [kWh]     peaks during business hours
    4  occupancy          [0–1]     binary-ish probability
    5  air_quality_index  [0–500]   lower is better
    6  vibration          [m/s²]    machinery / structural noise
    7  pressure           [Pa]      differential building pressure

Anomaly types:
    "spike"    — sudden, short-duration spike/drop in one or more channels
    "drift"    — slow monotonic drift that accumulates over the sequence
    "flatline" — sensor freezes at a constant value (stuck sensor)

Dependencies: numpy, torch  (no other third-party libs)
"""

from __future__ import annotations

import numpy as np
import torch
from typing import List, Literal, Optional

# ---------------------------------------------------------------------------
# Channel metadata (index, name, baseline_mean, baseline_std, daily_amp)
# ---------------------------------------------------------------------------
CHANNEL_SPECS = [
    # idx  name                   mean    std   daily_amplitude
    (0,   "temperature",          22.0,   1.5,   3.0),   # warmer during day
    (1,   "humidity",             50.0,   5.0,   5.0),   # drier during occupancy
    (2,   "CO2",                 600.0,  80.0, 300.0),   # CO2 spikes with occupancy
    (3,   "energy_consumption",   5.0,   1.0,   3.5),    # usage peaks 9–17h
    (4,   "occupancy",            0.35,  0.15,  0.4),    # probability ∈ [0,1]
    (5,   "air_quality_index",   80.0,  15.0,  40.0),   # AQI rises with occupancy
    (6,   "vibration",            0.02,  0.005, 0.01),   # subtle machinery hum
    (7,   "pressure",             0.0,   1.0,   0.5),    # differential Pa
]

AnomalyType = Literal["spike", "drift", "flatline", "MAXIMUM_PRESSURE"]


class SensorSimulator:
    """
    Generates realistic multi-channel sensor time-series for building nodes.

    Parameters
    ----------
    num_nodes : int
        Number of building nodes (rooms, zones, equipment items).
    seq_len : int
        Number of time-steps in the sequence (e.g. 24 = 24 hours).
    sensor_dim : int
        Number of sensor channels. Must be 8 (hardcoded specs above).
    seed : int | None
        Random seed for reproducibility.
    """

    SENSOR_DIM = 8

    def __init__(
        self,
        num_nodes: int,
        seq_len: int,
        sensor_dim: int = 8,
        seed: Optional[int] = None,
    ) -> None:
        if sensor_dim != self.SENSOR_DIM:
            raise ValueError(
                f"sensor_dim must be {self.SENSOR_DIM}; got {sensor_dim}."
            )
        self.num_nodes = num_nodes
        self.seq_len   = seq_len
        self.sensor_dim = sensor_dim

        self._rng = np.random.default_rng(seed)

        # Pre-build base signal (shared across nodes, with per-node jitter)
        self._base: np.ndarray = self._build_base_signal()   # [seq_len, 8]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def generate(self) -> torch.Tensor:
        """
        Return clean sensor data with NO anomalies injected.

        Returns
        -------
        torch.Tensor  shape [num_nodes, seq_len, 8]
        """
        data = self._build_node_data()
        return torch.from_numpy(data).float()

    def inject_anomalies(
        self,
        node_indices: List[int],
        anomaly_type: AnomalyType,
    ) -> torch.Tensor:
        """
        Generate sensor data and inject anomalies into the specified nodes.

        Parameters
        ----------
        node_indices : list[int]
            Which nodes (0-indexed) should receive anomalies.
        anomaly_type : "spike" | "drift" | "flatline"
            Pattern to inject.

        Returns
        -------
        torch.Tensor  shape [num_nodes, seq_len, 8]
        """
        data = self._build_node_data()                       # [N, T, 8]

        for idx in node_indices:
            if not (0 <= idx < self.num_nodes):
                raise IndexError(
                    f"node_index {idx} is out of range [0, {self.num_nodes})."
                )
            data[idx] = self._apply_anomaly(data[idx], anomaly_type)

        return torch.from_numpy(data).float()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_base_signal(self) -> np.ndarray:
        """Build a single [seq_len, 8] base signal with daily periodicity."""
        t = np.linspace(0, 2 * np.pi, self.seq_len, endpoint=False)  # one day

        signal = np.zeros((self.seq_len, self.SENSOR_DIM))
        for idx, name, mean, std, amp in CHANNEL_SPECS:
            # Primary sine — peaks at solar noon (t = π)
            primary   = amp * np.sin(t - np.pi / 2)           # peak at noon
            # Subtle harmonic for realism
            harmonic  = (amp * 0.15) * np.sin(2 * t + 0.5)
            # Clip occupancy-like channels to [0, 1]
            raw = mean + primary + harmonic
            if name == "occupancy":
                raw = np.clip(raw, 0.0, 1.0)
            signal[:, idx] = raw

        return signal                                         # [T, 8]

    def _build_node_data(self) -> np.ndarray:
        """
        Build per-node signals by adding independent Gaussian noise to the
        base signal.  Also applies mild per-node scaling to simulate
        different room sizes / equipment types.

        Returns [num_nodes, seq_len, 8]
        """
        # Node-specific scale factors (simulate diversity across the building)
        node_scales = self._rng.uniform(0.85, 1.15, size=(self.num_nodes, 1, self.SENSOR_DIM))

        # Per-step Gaussian noise at each channel's natural std
        stds = np.array([s for *_, s, _ in CHANNEL_SPECS])   # [8]
        noise = self._rng.normal(
            loc=0.0,
            scale=stds[np.newaxis, np.newaxis, :],            # broadcast
            size=(self.num_nodes, self.seq_len, self.SENSOR_DIM),
        )

        # Broadcast base signal across nodes
        data = self._base[np.newaxis, :, :] * node_scales + noise  # [N, T, 8]

        # Hard-clip occupancy to [0, 1]
        data[:, :, 4] = np.clip(data[:, :, 4], 0.0, 1.0)

        return data

    def _apply_anomaly(
        self,
        node_data: np.ndarray,
        anomaly_type: AnomalyType,
    ) -> np.ndarray:
        """
        Apply anomaly pattern to a single node's data in-place.

        Parameters
        ----------
        node_data : np.ndarray  shape [seq_len, 8]
        anomaly_type : str

        Returns
        -------
        np.ndarray  shape [seq_len, 8]  (modified copy)
        """
        data = node_data.copy()
        T    = self.seq_len

        # Pick a random subset of channels to corrupt (at least 1, up to 3)
        n_channels = self._rng.integers(1, 4)
        channels   = self._rng.choice(self.SENSOR_DIM, size=n_channels, replace=False)

        if anomaly_type == "spike":
            # ── Sudden spike ─────────────────────────────────────────────
            # Spike duration: 1–3 time-steps; magnitude: 4–8× local std
            spike_start = self._rng.integers(T // 4, 3 * T // 4)
            spike_len   = int(self._rng.integers(1, min(4, T // 4) + 1))
            spike_end   = min(spike_start + spike_len, T)

            for ch in channels:
                _, _, mean, std, _ = CHANNEL_SPECS[ch]
                direction = self._rng.choice([-1, 1])
                magnitude = float(self._rng.uniform(4.0, 8.0)) * std
                data[spike_start:spike_end, ch] += direction * magnitude

        elif anomaly_type == "drift":
            # ── Slow monotonic drift ──────────────────────────────────────
            # Drift accumulates linearly across the full sequence
            for ch in channels:
                _, _, mean, std, _ = CHANNEL_SPECS[ch]
                direction       = self._rng.choice([-1, 1])
                total_drift     = float(self._rng.uniform(3.0, 6.0)) * std
                drift_signal    = np.linspace(0, direction * total_drift, T)
                data[:, ch]    += drift_signal

        elif anomaly_type == "flatline":
            # ── Stuck sensor (flatline) ───────────────────────────────────
            # Sensor freezes at a constant value from a random start point
            flatline_start = self._rng.integers(0, T // 3)
            for ch in channels:
                frozen_value       = data[flatline_start, ch]
                data[flatline_start:, ch] = frozen_value
                # Add tiny jitter so it's not perfectly flat (realistic ADC noise)
                tiny_noise = self._rng.normal(0, 1e-4, size=T - flatline_start)
                data[flatline_start:, ch] += tiny_noise

        elif anomaly_type == "MAXIMUM_PRESSURE":
            # ── Agresif FDIA (Maximum Pressure) ───────────────────────────
            # Overwrite values for the segment to trigger critical thresholds
            for t in range(T):
                data[t, 0] = self._rng.uniform(35.0, 45.0)   # temperature: 35.0-45.0
                data[t, 2] = self._rng.uniform(1500.0, 2500.0) # CO2: 1500-2500
                data[t, 5] = self._rng.uniform(150.0, 300.0)  # air_quality_index: 150-300
                data[t, 6] = self._rng.uniform(0.15, 0.30)   # vibration: 0.15-0.30

        else:
            raise ValueError(
                f"Unknown anomaly_type '{anomaly_type}'. "
                "Choose from: 'spike', 'drift', 'flatline'."
            )

        return data
