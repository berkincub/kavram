"""
defender_agent/data/create_combined_dataset.py
==============================================
Combines mock_sensors.csv (synthetic multi-zone) and lbnl_sensors.csv (real-world RTU)
into a balanced joint dataset for training FacilityHybridModel.
"""

from pathlib import Path
import pandas as pd

_ROOT = Path(__file__).resolve().parent.parent
_MOCK_CSV = _ROOT / "outputs" / "mock_sensors.csv"
_LBNL_CSV = _ROOT / "outputs" / "lbnl_sensors.csv"
_OUT_CSV  = _ROOT / "outputs" / "combined_sensors.csv"


def create_combined():
    print(f"[COMBINED_BUILDER] Loading {_MOCK_CSV}...")
    df_mock = pd.read_csv(_MOCK_CSV)
    print(f"  Mock Sensors: {len(df_mock):,} rows, {df_mock['node_id'].nunique()} nodes")

    print(f"[COMBINED_BUILDER] Loading {_LBNL_CSV}...")
    df_lbnl = pd.read_csv(_LBNL_CSV)
    print(f"  LBNL Sensors (full): {len(df_lbnl):,} rows, {df_lbnl['node_id'].nunique()} nodes")

    # Subsample LBNL every 5 rows (5-minute resolution across full 1-year data)
    # This prevents LBNL from swamping the 57k-row mock dataset while retaining 92k rich points.
    df_lbnl_sub = df_lbnl.iloc[::5].copy()
    print(f"  LBNL Sensors (sampled 5m): {len(df_lbnl_sub):,} rows")

    combined = pd.concat([df_mock, df_lbnl_sub], ignore_index=True)
    combined.sort_values(["node_id", "timestamp"], inplace=True)
    combined.reset_index(drop=True, inplace=True)

    combined.to_csv(_OUT_CSV, index=False)
    print(f"[COMBINED_BUILDER] Saved {len(combined):,} rows to {_OUT_CSV}")

    print("\nAnomaly Distribution:")
    print(combined["anomaly_label"].value_counts(normalize=True).apply(lambda x: f"{x*100:.1f}%").to_dict())
    print(combined["anomaly_label"].value_counts().to_dict())

    print("\nNode Summary:")
    print(f"Total Unique Nodes: {combined['node_id'].nunique()} (270 Mock + 2 LBNL)")


if __name__ == "__main__":
    create_combined()
