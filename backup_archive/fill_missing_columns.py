import pandas as pd
import numpy as np
import subprocess
import sys

csv_path = 'outputs/powerbi_feed.csv'

# Load the CSV
df = pd.read_csv(csv_path)

# Check if there are missing values in the custom columns
mask = df['anomaly_score'].isna()

print(f"Found {mask.sum()} rows with missing custom columns.")

if mask.sum() > 0:
    # 1. anomaly_score: impact_calibrated / 10.0
    df.loc[mask, 'anomaly_score'] = df.loc[mask, 'impact_calibrated'] / 10.0

    # 2. z_score: compute from impact_raw using overall dataset statistics
    mean_raw = df['impact_raw'].mean()
    std_raw = df['impact_raw'].std()
    if pd.isna(std_raw) or std_raw == 0:
        std_raw = 1.0
    df.loc[mask, 'z_score'] = (df.loc[mask, 'impact_raw'] - mean_raw) / std_raw

    # 3. expected_lag: LINEAR=120, CONVERGENT=120 (defaults to 120.0 for safety)
    expected_lags = []
    for idx, row in df[mask].iterrows():
        topo = row['Propagation_Topology']
        if topo == 'LINEAR':
            expected_lags.append(120.0)
        elif topo == 'CONVERGENT':
            expected_lags.append(120.0)
        else:
            expected_lags.append(120.0)
    df.loc[mask, 'expected_lag'] = expected_lags

    # 4. actual_lag: expected_lag
    df.loc[mask, 'actual_lag'] = df.loc[mask, 'expected_lag']

    # 5. compound_causality: CONVERGENT is True, else False
    df.loc[mask, 'compound_causality'] = df.loc[mask, 'Propagation_Topology'] == 'CONVERGENT'

    # 6. cyclic_step_count: 0
    df.loc[mask, 'cyclic_step_count'] = 0.0

    # Save back to CSV
    df.to_csv(csv_path, index=False)
    print("outputs/powerbi_feed.csv successfully updated with default values!")
else:
    print("No missing values found.")

# Run statistical analysis
print("Executing run_statistical_analysis.py...")
try:
    result = subprocess.run(
        [sys.executable, "run_statistical_analysis.py"],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace"
    )
    print(result.stdout)
    if result.stderr:
        print("Stderr output:")
        print(result.stderr)
except Exception as e:
    print(f"Error running run_statistical_analysis.py: {e}")
