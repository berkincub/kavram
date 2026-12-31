"""
kavram.defender.data.lbnl_dataset
===================================
Converts LBNL Field RTU benchmark datasets (Site1 & Site2) into the exact
11-column format of mock_sensors.csv for joint BiRNN-GCN training.

Input:
    All 4 Field RTU CSVs from:
    LBNL_FDD_Data_Sets_RTU_all_3/Field RTU/

Output Schema (identical to mock_sensors.csv):
    ['timestamp', 'node_id', 'temperature', 'humidity', 'CO2',
     'energy_consumption', 'occupancy', 'air_quality_index',
     'vibration', 'pressure', 'anomaly_label']

Output Location:
    kavram/defender/outputs/lbnl_sensors.csv
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd

# ── Paths ──────────────────────────────────────────────────────────────────────
_PACKAGE_ROOT = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = Path(__file__).resolve().parents[4]
_LBNL_DIR = _PROJECT_ROOT / "data" / "raw" / "LBNL_FDD_Data_Sets_RTU_all_3" / "Field RTU"
_OUTPUT_CSV = _PACKAGE_ROOT / "defender" / "outputs" / "lbnl_sensors.csv"
_HOLDOUT_CSV = _PACKAGE_ROOT / "defender" / "outputs" / "lbnl_holdout.csv"

# ── Per-Site Normalization Parameters ─────────────────────────────────────────
SITE_NORMALIZATION = {
    "Site1": {
        "pressure_baseline_bar": 9.086,
        "pressure_std_scale": 1.236,
    },
    "Site2": {
        "pressure_baseline_bar": 8.165,
        "pressure_std_scale": 1.060,
    },
}

# ── 3 Field RTU Dataset Configurations (Site1 Staging Fault excluded) ──────────
DATASET_CONFIGS = [
    {
        "filename": "Site1_Unfaulted.csv",
        "node_id": "LBNL_SITE1",
        "anomaly_label": 0,
        "site": "Site1",
    },
    {
        "filename": "Site2_Undercharged40.csv",
        "node_id": "LBNL_SITE2",
        "anomaly_label": 1,
        "site": "Site2",
    },
    {
        "filename": "Site2_Unfaulted.csv",
        "node_id": "LBNL_SITE2",
        "anomaly_label": 0,
        "site": "Site2",
    },
]


def process_lbnl_file(cfg: Dict[str, Any], lbnl_dir: Path) -> pd.DataFrame:
    """Reads and maps a single LBNL Field RTU CSV into standard schema."""
    file_path = lbnl_dir / cfg["filename"]
    if not file_path.exists():
        raise FileNotFoundError(f"LBNL file not found: {file_path}")

    print(f"  -> Reading {cfg['filename']} (node_id={cfg['node_id']}, label={cfg['anomaly_label']})...")
    df = pd.read_csv(file_path)

    # 1. Timestamp: Convert Datetime to ISO 8601 string (matching mock_sensors.csv)
    ts_series = pd.to_datetime(df["Datetime"])
    timestamps = ts_series.dt.strftime("%Y-%m-%dT%H:%M:%SZ")

    # 2. Temperature (°C): ZA_TEMP primary, fallback RTU_RA_TEMP, then nominal 22.0
    za_temp = pd.to_numeric(df.get("ZA_TEMP"), errors="coerce")
    ra_temp = pd.to_numeric(df.get("RTU_RA_TEMP"), errors="coerce")
    temperature = za_temp.fillna(ra_temp).ffill().bfill().fillna(22.0).round(4)

    # 3. Humidity (%):
    #    Site 2: ZA_HUM is uncalibrated/disconnected (-14.8%) -> use RTU_RA_HUM directly
    #    Site 1: use ZA_HUM if > 0.0, else fallback to RTU_RA_HUM
    ra_hum = pd.to_numeric(df.get("RTU_RA_HUM"), errors="coerce")
    if cfg["site"] == "Site1":
        za_hum = pd.to_numeric(df.get("ZA_HUM"), errors="coerce")
        hum_raw = np.where(za_hum > 0.0, za_hum, ra_hum)
        humidity = pd.Series(hum_raw, index=df.index).ffill().bfill().fillna(45.0).round(4)
    else:
        humidity = ra_hum.ffill().bfill().fillna(45.0).round(4)

    # 4. Energy Consumption (kW): RTU_TOT_WATT (W -> kW)
    tot_watt = pd.to_numeric(df.get("RTU_TOT_WATT"), errors="coerce")
    energy_consumption = (tot_watt / 1000.0).ffill().bfill().fillna(0.0).round(4)

    # 5. Pressure: Real refrigerant pressure with site-specific baselines
    site_cfg = SITE_NORMALIZATION[cfg["site"]]
    pres_cols = [
        "RTU_REFG_SUCT_PRES_1", "RTU_REFG_SUCT_PRES_2",
        "RTU_REFG_DISC_PRES_1", "RTU_REFG_DISC_PRES_2"
    ]
    p_df = df[pres_cols].apply(pd.to_numeric, errors="coerce").replace(0, np.nan)
    mean_refg = p_df.mean(axis=1).ffill().bfill().fillna(site_cfg["pressure_baseline_bar"])
    pressure = ((mean_refg - site_cfg["pressure_baseline_bar"]) / site_cfg["pressure_std_scale"]).round(4)

    # 6. Nominal channel fills
    co2 = pd.Series(450.0, index=df.index)
    occupancy = pd.Series(0.0, index=df.index)
    air_quality_index = pd.Series(70.0, index=df.index)
    vibration = pd.Series(0.01, index=df.index)

    # 7. Metadata and Label
    node_id = pd.Series(cfg["node_id"], index=df.index)
    anomaly_label = pd.Series(cfg["anomaly_label"], index=df.index, dtype=int)

    # Assemble into exact 11-column order
    return pd.DataFrame({
        "timestamp": timestamps,
        "node_id": node_id,
        "temperature": temperature,
        "humidity": humidity,
        "CO2": co2,
        "energy_consumption": energy_consumption,
        "occupancy": occupancy,
        "air_quality_index": air_quality_index,
        "vibration": vibration,
        "pressure": pressure,
        "anomaly_label": anomaly_label,
    })


def build_lbnl_dataset(
    lbnl_dir: Path = _LBNL_DIR,
    output_csv: Path = _OUTPUT_CSV,
    holdout_csv: Path = _HOLDOUT_CSV,
    split_mode: bool = True,
    holdout_frac: float = 0.20,
) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Processes Field RTU CSVs, splits fault holdout if requested, and writes to disk."""
    print("=" * 65)
    print("LBNL FIELD RTU DATASET BUILDER")
    print("=" * 65)
    print(f"Source Directory : {lbnl_dir}")
    print(f"Target CSV       : {output_csv}")
    if split_mode:
        print(f"Holdout CSV      : {holdout_csv} (frac={holdout_frac:.2f})")

    dfs: List[pd.DataFrame] = []
    df_holdout: pd.DataFrame | None = None

    for cfg in DATASET_CONFIGS:
        df_processed = process_lbnl_file(cfg, lbnl_dir)
        if split_mode and cfg["filename"] == "Site2_Undercharged40.csv":
            split_idx = int(len(df_processed) * (1.0 - holdout_frac))
            df_train = df_processed.iloc[:split_idx].copy()
            df_holdout = df_processed.iloc[split_idx:].copy()
            print(f"  [HOLDOUT SPLIT] {cfg['filename']}: {len(df_train):,} train rows ({(1.0-holdout_frac)*100:.0f}%), {len(df_holdout):,} holdout rows ({holdout_frac*100:.0f}%)")
            dfs.append(df_train)
        else:
            dfs.append(df_processed)

    combined = pd.concat(dfs, ignore_index=True)

    # Ensure output directory exists and write
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    combined.to_csv(output_csv, index=False)
    print(f"\n[LBNL_BUILDER] Successfully wrote {len(combined):,} rows to:\n  {output_csv}\n")

    if df_holdout is not None:
        holdout_csv.parent.mkdir(parents=True, exist_ok=True)
        df_holdout.to_csv(holdout_csv, index=False)
        print(f"[LBNL_BUILDER] Successfully wrote holdout set ({len(df_holdout):,} rows) to:\n  {holdout_csv}\n")

    # ── Post-Conversion Verifications ──────────────────────────────────────────
    print("=" * 65)
    print("DATASET VERIFICATION & SUMMARY STATISTICS")
    print("=" * 65)
    print(f"Total Rows (Train): {len(combined):,}")
    if df_holdout is not None:
        print(f"Total Rows (Holdout): {len(df_holdout):,}")

    print("\nAnomaly Distribution (Train):")
    dist = combined["anomaly_label"].value_counts().to_dict()
    for lbl, count in sorted(dist.items()):
        pct = (count / len(combined)) * 100
        lbl_str = "Faulted (1)" if lbl == 1 else "Unfaulted (0)"
        print(f"  {lbl_str:15s}: {count:>8,} rows ({pct:5.1f}%)")

    sensor_channels = [
        "temperature", "humidity", "CO2", "energy_consumption",
        "occupancy", "air_quality_index", "vibration", "pressure"
    ]
    print("\nSensor Channel Statistics (8 features):")
    stats = combined[sensor_channels].describe().T[["mean", "std", "min", "25%", "50%", "75%", "max"]]
    print(stats.to_string())

    print("\nPressure Scale Verification (Both Sites & Combined):")
    for site_id, site_group in combined.groupby("node_id"):
        sp_min = site_group["pressure"].min()
        sp_max = site_group["pressure"].max()
        sp_mean = site_group["pressure"].mean()
        sp_std = site_group["pressure"].std()
        print(f"  [{site_id}] min: {sp_min:.4f}, max: {sp_max:.4f}, mean: {sp_mean:.4f}, std: {sp_std:.4f}")

    p_min = combined["pressure"].min()
    p_max = combined["pressure"].max()
    p_mean = combined["pressure"].mean()
    p_std = combined["pressure"].std()
    print(f"  [COMBINED]   min: {p_min:.4f}, max: {p_max:.4f}, mean: {p_mean:.4f}, std: {p_std:.4f}")
    if -6.0 <= p_min and p_max <= 6.0:
        print("  [PASS] Pressure scale strictly within mock_sensors range (~[-5, +5]).")
    else:
        print("  [WARN] Pressure scale extends beyond expected range.")
    print("=" * 65)

    return combined, df_holdout


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="LBNL Field RTU Dataset Builder")
    parser.add_argument("--no-split", action="store_true", help="Disable 80/20 holdout split on Site2_Undercharged40")
    parser.add_argument("--holdout-frac", type=float, default=0.20, help="Holdout fraction (default: 0.20)")
    args = parser.parse_args()

    build_lbnl_dataset(split_mode=not args.no_split, holdout_frac=args.holdout_frac)
