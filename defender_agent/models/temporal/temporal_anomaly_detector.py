import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

class TemporalAnomalyDetector:
    """
    Küçük örneklem (N<50) için Isolation Forest.
    Pencere tabanlı zamansal bağlam yakalama.
    """
    def __init__(self, contamination=0.1, window_size=5):
        self.contamination = contamination
        self.window_size = window_size
        self.scaler = StandardScaler()
        self.iso = IsolationForest(
            contamination=contamination,
            n_estimators=200,
            random_state=42
        )

    def create_windows(self, X: np.ndarray) -> np.ndarray:
        """Sliding window: her gözlemi önceki W gözlemle zenginleştir."""
        windows = []
        for i in range(len(X)):
            start = max(0, i - self.window_size)
            window = X[start:i + 1]
            # Pad ile başa doldur
            pad = np.zeros((self.window_size + 1 - len(window), X.shape[1]))
            windows.append(np.vstack([pad, window]).flatten())
        return np.array(windows)

    def fit(self, X: np.ndarray):
        X_win = self.create_windows(X)
        X_scaled = self.scaler.fit_transform(X_win)
        self.iso.fit(X_scaled)
        return self

    def predict(self, X: np.ndarray) -> dict:
        X_win = self.create_windows(X)
        X_scaled = self.scaler.transform(X_win)
        labels = self.iso.predict(X_scaled)           # -1: anomali, 1: normal
        scores = self.iso.score_samples(X_scaled)     # Anomali skoru
        return {
            'is_anomaly': labels == -1,
            'anomaly_score': scores,
            'anomaly_rate': float((labels == -1).mean())
        }

    def detect_event_chains(self, timestamps, anomaly_mask: np.ndarray,
                             gap_minutes=30) -> list:
        """Ardışık anomalileri olay zinciri olarak grupla."""
        import pandas as pd
        ts = pd.to_datetime(timestamps)
        chains, current = [], []
        for i, is_anom in enumerate(anomaly_mask):
            if is_anom:
                if current and (ts[i] - ts[current[-1]]).seconds / 60 > gap_minutes:
                    chains.append(current)
                    current = []
                current.append(i)
        if current:
            chains.append(current)
        return chains
