"""
data/mock_sensor_data.py — 30-Day Mock Sensor CSV Generator
============================================================
Generates a realistic CSV of hourly sensor readings for every building node
over 30 days (720 time-steps per node).

CSV columns
-----------
timestamp            ISO-8601 UTC, hourly from 2024-01-01T00:00:00Z
node_id              Integer index (or GlobalId string if merged with BIM data)
temperature          °C
humidity             %RH
co2                  ppm
energy_consumption   kWh
occupancy            0.0 – 1.0 probability
air_quality_index    AQI (lower = better)
vibration            m/s²
pressure             Pa differential
anomaly_label        0 = normal, 1 = injected anomaly window

Strategy
--------
• 30 daily 24-step segments are generated with SensorSimulator and
  concatenated, so the sine-wave daily periodicity repeats every 24 h.
• 10 % of nodes are chosen as anomaly nodes.
• Each anomaly node receives 1–3 independent random windows (12–72 h each)
  with a randomly chosen anomaly type (spike | drift | flatline).
• anomaly_label = 1 for every timestep inside an injected window.

Dependencies: numpy, torch (via SensorSimulator), csv, datetime  (stdlib).

Run:
    python data/mock_sensor_data.py              # 80 nodes (default)
    python data/mock_sensor_data.py --nodes 200  # custom node count
    python data/mock_sensor_data.py --seed 7     # reproducible run
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sys

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import numpy as np

# ── Make importable from project root or from data/ ───────────────────────────
sys.path.insert(0, str(Path(__file__).parent.parent))

from data.sensor_simulator import SensorSimulator, CHANNEL_SPECS

# ── Constants ─────────────────────────────────────────────────────────────────
OUTPUT_DIR  = Path(__file__).parent.parent / "outputs"
OUTPUT_FILE = OUTPUT_DIR / "mock_sensors.csv"

DAYS           = 30
HOURS_PER_DAY  = 24
SEQ_LEN        = DAYS * HOURS_PER_DAY          # 720 timesteps per node
ANOMALY_FRAC   = 0.10                          # 10 % of nodes get anomalies
START_DATE     = datetime(2024, 1, 1, tzinfo=timezone.utc)
ANOMALY_TYPES  = ("spike", "drift", "flatline", "MAXIMUM_PRESSURE")

# Column names derived from CHANNEL_SPECS so they stay in sync with the simulator
_CHANNEL_NAMES = [spec[1] for spec in CHANNEL_SPECS]   # e.g. "temperature", …

HEADER = ["timestamp", "node_id"] + _CHANNEL_NAMES + ["anomaly_label"]


# ── Core logic ────────────────────────────────────────────────────────────────

def _build_clean_data(num_nodes: int, seed: int) -> np.ndarray:
    """
    Generate 30 days of clean sensor data by concatenating 30 daily
    SensorSimulator runs (each seq_len=24), keeping the daily sine-wave
    cycle intact.

    Returns
    -------
    np.ndarray  shape [num_nodes, 720, 8]
    """
    segments = []
    for day in range(DAYS):
        sim = SensorSimulator(
            num_nodes=num_nodes,
            seq_len=HOURS_PER_DAY,
            seed=seed + day,          # small daily seed variation → realistic drift
        )
        segments.append(sim.generate().numpy())   # [N, 24, 8]

    return np.concatenate(segments, axis=1)       # [N, 720, 8]


def _inject_anomalies(
    clean_data: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, list[int]]:
    """
    Randomly select 10 % of nodes, then inject 1–3 random anomaly windows
    (each 12–72 h long) into each selected node.

    Parameters
    ----------
    clean_data : np.ndarray  [N, 720, 8]
    seed : int

    Returns
    -------
    data         : np.ndarray [N, 720, 8]  – modified in anomaly windows
    labels       : np.ndarray [N, 720]     – 0 normal, 1 anomaly
    anomaly_nodes: list[int]               – indices of anomaly nodes
    """
    rng = np.random.default_rng(seed + 9999)   # distinct from clean-data seed

    num_nodes = clean_data.shape[0]
    data      = clean_data.copy()
    labels    = np.zeros((num_nodes, SEQ_LEN), dtype=np.int8)

    n_anomaly  = max(1, round(num_nodes * ANOMALY_FRAC))
    anomaly_nodes = sorted(
        rng.choice(num_nodes, size=n_anomaly, replace=False).tolist()
    )

    for node_idx in anomaly_nodes:
        n_windows = int(rng.integers(1, 4))      # 1, 2, or 3 windows

        used: list[tuple[int, int]] = []          # track to avoid overlap

        for _ in range(n_windows):
            # Pick a non-overlapping window (up to 10 tries)
            for _attempt in range(10):
                win_len   = int(rng.integers(12, 73))        # 12–72 h window
                win_start = int(rng.integers(0, SEQ_LEN - win_len))
                win_end   = win_start + win_len
                if not any(s < win_end and win_start < e for s, e in used):
                    break
            else:
                continue   # couldn't find a non-overlapping slot — skip

            used.append((win_start, win_end))

            # Use a fresh SensorSimulator for the window length so the
            # anomaly internal timing is self-consistent
            anomaly_type = rng.choice(ANOMALY_TYPES)
            win_seed     = int(rng.integers(0, 2**31))
            sim = SensorSimulator(
                num_nodes=1,
                seq_len=win_len,
                seed=win_seed,
            )
            anomalous_seg = sim.inject_anomalies(
                node_indices=[0],
                anomaly_type=anomaly_type,
            ).numpy()                             # [1, win_len, 8]

            data[node_idx, win_start:win_end, :] = anomalous_seg[0]
            labels[node_idx, win_start:win_end]  = 1

    # Inject a dedicated CONVERGENT scenario: 3-4 nodes experiencing MAXIMUM_PRESSURE simultaneously
    if len(anomaly_nodes) >= 3:
        convergent_targets = rng.choice(anomaly_nodes, size=min(4, len(anomaly_nodes)), replace=False)
        # Shared window in the second half of the sequence
        win_len = int(rng.integers(24, 48))
        win_start = int(rng.integers(SEQ_LEN // 2, SEQ_LEN - win_len))
        win_end = win_start + win_len
        
        for node_idx in convergent_targets:
            sim = SensorSimulator(
                num_nodes=1,
                seq_len=win_len,
                seed=int(rng.integers(0, 2**31)),
            )
            anomalous_seg = sim.inject_anomalies(
                node_indices=[0],
                anomaly_type="MAXIMUM_PRESSURE",
            ).numpy()
            data[node_idx, win_start:win_end, :] = anomalous_seg[0]
            labels[node_idx, win_start:win_end]  = 1

    return data, labels, anomaly_nodes


def _write_csv(
    data: np.ndarray,
    labels: np.ndarray,
    num_nodes: int,
) -> None:
    """Write the [num_nodes, 720, 8] array + labels to outputs/mock_sensors.csv."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    with OUTPUT_FILE.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(HEADER)

        for node_idx in range(num_nodes):
            node_id_str = f"SPACE_{node_idx:03d}"
            for t in range(SEQ_LEN):
                ts  = (START_DATE + timedelta(hours=t)).strftime("%Y-%m-%dT%H:%M:%SZ")
                row = [ts, node_id_str]
                row += [f"{data[node_idx, t, ch]:.4f}" for ch in range(8)]
                row.append(str(int(labels[node_idx, t])))
                writer.writerow(row)


def _print_summary(num_nodes: int, labels: np.ndarray, anomaly_nodes: list[int]) -> None:
    total_rows    = num_nodes * SEQ_LEN
    anomaly_rows  = int(labels.sum())
    anomaly_ratio = anomaly_rows / total_rows if total_rows > 0 else 0.0

    sep = "-" * 52
    print(sep)
    print(f"  Output file      : {OUTPUT_FILE.resolve()}")
    print(f"  Nodes            : {num_nodes}")
    print(f"  Time steps/node  : {SEQ_LEN}  (30 days x 24 h)")
    print(f"  Total rows       : {total_rows:,}")
    print(sep)
    print(f"  Anomaly nodes    : {len(anomaly_nodes)}  "
          f"({len(anomaly_nodes)/num_nodes*100:.1f} % of nodes)")
    print(f"  Anomaly rows     : {anomaly_rows:,}  "
          f"({anomaly_ratio*100:.2f} % of timesteps)")
    print(f"  Normal rows      : {total_rows - anomaly_rows:,}")
    print(sep)


# ── Public API ────────────────────────────────────────────────────────────────

def generate_and_save(num_nodes: int = 270, seed: int = 42) -> Path:
    """
    Full pipeline: generate -> inject anomalies -> write CSV -> print summary.

    Parameters
    ----------
    num_nodes : int   Number of building nodes / rooms to simulate.
    seed : int        Master random seed for reproducibility.

    Returns
    -------
    Path  Absolute path to the written CSV file.
    """
    print(f"[1/3] Generating {DAYS}-day clean sensor data for {num_nodes} nodes ...")
    clean_data = _build_clean_data(num_nodes, seed)

    print(f"[2/3] Injecting anomalies (~{ANOMALY_FRAC*100:.0f} % of nodes) ...")
    data, labels, anomaly_nodes = _inject_anomalies(clean_data, seed)

    print(f"[3/3] Writing CSV -> {OUTPUT_FILE} ...")
    _write_csv(data, labels, num_nodes)

    _print_summary(num_nodes, labels, anomaly_nodes)
    return OUTPUT_FILE.resolve()


# ── CLI entry-point ───────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Generate 30-day mock hospital sensor CSV for BiRNN training."
    )
    parser.add_argument(
        "--nodes", type=int, default=270,
        help="Number of building nodes to simulate (default: 270)",
    )
    parser.add_argument(
        "--seed", type=int, default=42,
        help="Master random seed for reproducibility (default: 42)",
    )
    args = parser.parse_args()

    generate_and_save(num_nodes=args.nodes, seed=args.seed)
