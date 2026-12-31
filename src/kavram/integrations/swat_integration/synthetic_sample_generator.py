"""
swat_integration/synthetic_sample_generator.py — Synthetic SWaT CSV Generator
=============================================================================
Generates 1000 synthetic time-series sensor readings mimicking SWaT dataset format
for sandbox testing prior to real dataset integration.

OUTPUT: swat_integration/sample_data/synthetic_swat_sample.csv
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Ensure UTF-8 output on Windows
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")

# Warning notice
print("======================================================================")
print("[UYARI] SENTETİK VERİ — GERÇEK SWAT DEĞİL")
print("======================================================================")


def generate_synthetic_swat_csv(num_rows: int = 1000, seed: int = 42) -> str:
    """
    Generates synthetic SWaT time-series data with ~10% injected attack anomalies.
    """
    np.random.seed(seed)
    
    start_time = datetime(2026, 7, 27, 12, 0, 0)
    timestamps = [start_time + timedelta(seconds=i) for i in range(num_rows)]
    
    # Base normal sensor values (Gaussian noise around baselines)
    data = {
        "Timestamp": [ts.strftime("%Y-%m-%d %H:%M:%S") for ts in timestamps],
        "FIT101": np.random.normal(loc=2.45, scale=0.03, size=num_rows),
        "LIT101": np.random.normal(loc=800.0, scale=5.0, size=num_rows),
        "MV101": np.random.choice([2.0], size=num_rows),
        "P101": np.random.choice([2.0], size=num_rows),
        "FIT201": np.random.normal(loc=2.42, scale=0.03, size=num_rows),
        "AIT201": np.random.normal(loc=7.20, scale=0.10, size=num_rows),
        "FIT301": np.random.normal(loc=2.40, scale=0.03, size=num_rows),
        "DPIT301": np.random.normal(loc=20.5, scale=0.50, size=num_rows),
        "FIT401": np.random.normal(loc=2.38, scale=0.03, size=num_rows),
        "AIT401": np.random.normal(loc=250.0, scale=3.0, size=num_rows),
        "FIT501": np.random.normal(loc=2.10, scale=0.02, size=num_rows),
        "Normal/Attack": ["Normal"] * num_rows
    }
    
    df = pd.DataFrame(data)
    
    # Inject ~10% Attack Anomalies (rows 400 to 500)
    attack_indices = list(range(400, 500))
    for idx in attack_indices:
        df.at[idx, "Normal/Attack"] = "Attack"
        # Simulate physical cyber-attack: LIT101 overflow & FIT101 drop
        df.at[idx, "LIT101"] += np.random.uniform(80.0, 150.0)
        df.at[idx, "FIT101"] -= np.random.uniform(0.8, 1.2)
        df.at[idx, "AIT201"] += np.random.uniform(1.5, 3.0)  # pH spike
    
    # Ensure target folder exists
    output_dir = os.path.join(os.path.dirname(__file__), "sample_data")
    os.makedirs(output_dir, exist_ok=True)
    
    output_path = os.path.join(output_dir, "synthetic_swat_sample.csv")
    df.to_csv(output_path, index=False)
    
    print(f"✅ Sentetik CSV başarıyla oluşturuldu:")
    print(f"   Yol: {output_path}")
    print(f"   Satır Sayısı: {len(df)}")
    print(f"   Normal Satır: {(df['Normal/Attack'] == 'Normal').sum()}")
    print(f"   Attack Satır: {(df['Normal/Attack'] == 'Attack').sum()}")
    
    return output_path


if __name__ == "__main__":
    generate_synthetic_swat_csv()
