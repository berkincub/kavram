"""
swat_integration/feasibility_test.py — Sandbox Feasibility & Evaluation Script
================================================================================
Independent heuristic anomaly evaluator for SWaT synthetic data.
Calculates z-scores across numerical sensor channels and evaluates detection accuracy
against ground-truth Normal/Attack labels.

NOTE: Completely standalone, zero dependencies on existing inference_engine or defender_agent.
"""

import os
import sys
import numpy as np
import pandas as pd

if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8")


def run_feasibility_test() -> None:
    """
    Evaluates synthetic SWaT data using a standard Z-score heuristic anomaly detector.
    """
    csv_path = os.path.join(os.path.dirname(__file__), "sample_data", "synthetic_swat_sample.csv")
    
    if not os.path.exists(csv_path):
        print(f"❌ CSV dosyası bulunamadı: {csv_path}")
        print("Lütfen önce synthetic_sample_generator.py dosyasını çalıştırın.")
        sys.exit(1)
        
    df = pd.read_csv(csv_path)
    
    # Extract numerical sensor columns (excluding Timestamp and Label)
    sensor_cols = [col for col in df.columns if col not in ["Timestamp", "Normal/Attack"]]
    
    # Compute per-channel mean and std baseline from first 300 rows (guaranteed normal)
    baseline_df = df.iloc[:300][sensor_cols]
    means = baseline_df.mean()
    stds = baseline_df.std().replace(0, 1.0)  # Avoid division by zero for constant actuators
    
    # Compute Z-scores for all rows
    z_scores = np.abs((df[sensor_cols] - means) / stds)
    
    # Maximum Z-score per row acts as the composite anomaly score
    anomaly_scores = z_scores.max(axis=1)
    
    # Threshold for Attack classification (Z-score > 3.0 sigma deviation)
    threshold = 3.0
    predictions = ["Attack" if score > threshold else "Normal" for score in anomaly_scores]
    actuals = df["Normal/Attack"].tolist()
    
    # Compute Confusion Matrix
    tp = sum(1 for a, p in zip(actuals, predictions) if a == "Attack" and p == "Attack")
    fp = sum(1 for a, p in zip(actuals, predictions) if a == "Normal" and p == "Attack")
    tn = sum(1 for a, p in zip(actuals, predictions) if a == "Normal" and p == "Normal")
    fn = sum(1 for a, p in zip(actuals, predictions) if a == "Attack" and p == "Normal")
    
    accuracy = (tp + tn) / len(actuals) * 100.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0
    
    print("======================================================================")
    print("SWAT FİBİLİTE TESTİ VE ANOMALİ ALGI DOĞRULAMASI")
    print("======================================================================")
    print(f"Veri Dosyası: {csv_path}")
    print(f"Toplam Satır: {len(df)}")
    print(f"İncelenen Sensör Sayısı: {len(sensor_cols)} ({', '.join(sensor_cols[:6])}...)")
    print(f"Eşik Değeri (Z-Score Threshold): {threshold:.2f} σ\n")
    
    print("--- KARMAŞIKLIK MATRİSİ (CONFUSION MATRIX) ---")
    print(f"  True Positives  (Doğru Yakalanan Saldırı): {tp}")
    print(f"  False Positives (Yanlış Alarm):            {fp}")
    print(f"  True Negatives  (Doğru Normal):            {tn}")
    print(f"  False Negatives (Kayıp Saldırı):           {fn}\n")
    
    print("--- PERFORMANS METRİKLERİ ---")
    print(f"  Doğruluk Oranı (Accuracy): {accuracy:.2f}%")
    print(f"  Hassasiyet (Precision):    {precision:.4f}")
    print(f"  Duyarlılık (Recall):       {recall:.4f}")
    print(f"  F1-Skoru:                  {f1_score:.4f}")
    print("======================================================================")


if __name__ == "__main__":
    run_feasibility_test()
