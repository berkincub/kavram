"""
data/dataset.py — Sliding-Window Sensor Dataset
================================================
Reads outputs/mock_sensors.csv, builds 24-hour sliding windows per node,
and returns PyTorch DataLoader objects for train / val splits.

Window conventions
------------------
  X  : float32 tensor  [24, 8]   — 8 sensor channels over 24 hours
  y  : float32 tensor  [1]       — 1 if any anomaly_label==1 in window, else 0

Split strategy
--------------
  Temporal (NOT random): the last 20% of unique timestamps form the val set.
  This avoids data leakage across the time axis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler

# ── Paths ──────────────────────────────────────────────────────────────────────
_ROOT      = Path(__file__).parent.parent
_CSV_PATH  = _ROOT / "outputs" / "mock_sensors.csv"

# Sensor feature columns (same order as the CSV)
SENSOR_COLS = [
    "temperature", "humidity", "CO2", "energy_consumption",
    "occupancy", "air_quality_index", "vibration", "pressure",
]

# ── Dataset ────────────────────────────────────────────────────────────────────

class SensorWindowDataset(Dataset):
    """
    Yields (X, y) pairs for a flat list of pre-built windows.

    Parameters
    ----------
    windows : np.ndarray  [W, 24, 8]   — pre-sliced sensor windows
    labels  : np.ndarray  [W]          — binary anomaly label per window
    """

    def __init__(self, windows: np.ndarray, labels: np.ndarray):
        self.X = torch.from_numpy(windows.astype(np.float32))   # [W, 24, 8]
        self.y = torch.from_numpy(labels.astype(np.float32))    # [W]

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.X[idx], self.y[idx].unsqueeze(0)   # X:[24,8], y:[1]


# ── Core builder ───────────────────────────────────────────────────────────────

def build_dataloaders(
    csv_path: str | Path = _CSV_PATH,
    seq_len:    int   = 24,
    stride:     int   = 1,
    val_frac:   float = 0.20,
    batch_size: int   = 64,
    num_workers: int  = 0,
    seed:       int   = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    Full pipeline: CSV → sliding windows → train/val DataLoaders.

    Parameters
    ----------
    csv_path    : path to mock_sensors.csv
    seq_len     : window length in time steps (default 24 h)
    stride      : sliding stride in time steps (default 1)
    val_frac    : fraction of *timestamps* to hold out for validation
    batch_size  : DataLoader batch size
    num_workers : DataLoader worker count (0 = main process only on Windows)
    seed        : random seed for DataLoader shuffling

    Returns
    -------
    (train_loader, val_loader)
    """
    csv_path = Path(csv_path)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Sensor CSV not found: {csv_path}\n"
            "Run:  python data/mock_sensor_data.py"
        )

    # ── 1. Load CSV ────────────────────────────────────────────────────────────
    df = pd.read_csv(csv_path)
    df["timestamp"] = pd.to_datetime(df["timestamp"]).dt.tz_localize(None)
    df.sort_values(["node_id", "timestamp"], inplace=True)
    df.reset_index(drop=True, inplace=True)

    # ── 2. Temporal split boundary ─────────────────────────────────────────────
    unique_ts  = df["timestamp"].sort_values().unique()
    n_ts       = len(unique_ts)
    split_idx  = int(n_ts * (1.0 - val_frac))
    train_cutoff = unique_ts[split_idx]          # first timestamp in val set

    # ── 3. Build windows per node ──────────────────────────────────────────────
    train_windows, train_labels = [], []
    val_windows,   val_labels   = [], []

    node_groups = df.groupby("node_id", sort=True)

    for _, node_df in node_groups:
        node_df = node_df.sort_values("timestamp").reset_index(drop=True)
        feats   = node_df[SENSOR_COLS].values          # [T, 8]
        lbls    = node_df["anomaly_label"].values      # [T]
        ts_arr  = node_df["timestamp"].values          # [T]

        T = len(node_df)
        for start in range(0, T - seq_len + 1, stride):
            end     = start + seq_len
            window  = feats[start:end]                 # [24, 8]
            win_lbl = int(lbls[start:end].any())       # 1 if any anomaly
            win_ts  = ts_arr[start]                    # anchor = first timestamp

            if win_ts < train_cutoff:
                train_windows.append(window)
                train_labels.append(win_lbl)
            else:
                val_windows.append(window)
                val_labels.append(win_lbl)

    train_X = np.stack(train_windows)  # [W_tr, 24, 8]
    val_X   = np.stack(val_windows)    # [W_val, 24, 8]
    train_y = np.array(train_labels)
    val_y   = np.array(val_labels)

    # ── 4. Datasets ────────────────────────────────────────────────────────────
    train_ds = SensorWindowDataset(train_X, train_y)
    val_ds   = SensorWindowDataset(val_X,   val_y)

    g = torch.Generator()
    g.manual_seed(seed)

    # Class-balanced sampler to oversample anomaly windows
    pos_count = int(train_y.sum())
    neg_count = len(train_y) - pos_count
    w_neg = 1.0 / neg_count if neg_count > 0 else 0.0
    w_pos = 1.0 / pos_count if pos_count > 0 else 0.0
    sample_weights = [w_pos if y == 1 else w_neg for y in train_y]

    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(train_y),
        replacement=True,
        generator=g
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=False,
    )

    # ── 5. Summary ─────────────────────────────────────────────────────────────
    total_w     = len(train_y) + len(val_y)
    pos_all     = int(train_y.sum() + val_y.sum())
    pos_ratio   = pos_all / total_w if total_w else 0.0
    tr_pos      = train_y.mean() if len(train_y) else 0.0
    val_pos     = val_y.mean()   if len(val_y)   else 0.0

    sep = "─" * 56
    print(sep)
    print("  Dataset Summary")
    print(sep)
    print(f"  Total windows     : {total_w:,}")
    print(f"  Positive ratio    : {pos_ratio*100:.2f} %  (any anomaly in window)")
    print(f"  Train windows     : {len(train_y):,}  "
          f"(pos: {tr_pos*100:.2f} %)")
    print(f"  Val   windows     : {len(val_y):,}  "
          f"(pos: {val_pos*100:.2f} %)")
    print(f"  Window shape      : [{seq_len}, {len(SENSOR_COLS)}]")
    print(f"  Batch size        : {batch_size}")
    print(sep)

    return train_loader, val_loader


# ── CLI smoke-test ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    tr, va = build_dataloaders()
    xb, yb = next(iter(tr))
    print(f"\nFirst train batch — X: {xb.shape}, y: {yb.shape}")
