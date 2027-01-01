"""Statistical monitoring utilities for semantic reports."""

from scipy.stats import mannwhitneyu, shapiro
import numpy as np
import collections


class DriftMonitor:
    """Detect impact drift with a sliding-window Mann–Whitney U test."""

    WINDOW_SIZE         = 50
    P_THRESHOLD         = 0.05
    CONSECUTIVE_LIMIT   = 3
    
    def __init__(self):
        self.windows:        list[list[float]] = []
        self.current_window: list[float]       = []
        self._consecutive_drift: int           = 0
        self.drift_events:   list[dict]        = []
    
    def add_impact(self, impact: float) -> dict | None:
        """Add an impact value and return a drift event when detected."""
        self.current_window.append(impact)
        
        if len(self.current_window) < self.WINDOW_SIZE:
            return None
        
        # Store the completed window.
        self.windows.append(self.current_window[:])
        self.current_window = []
        
        if len(self.windows) < 2:
            return None
        
        # Compare the two most recent windows.
        w1, w2 = self.windows[-2], self.windows[-1]
        _, p = mannwhitneyu(w1, w2, alternative='two-sided')
        
        if p < self.P_THRESHOLD:
            self._consecutive_drift += 1
        else:
            self._consecutive_drift = 0
        
        if self._consecutive_drift >= self.CONSECUTIVE_LIMIT:
            event = {
                "window_pair": len(self.windows),
                "p_value": float(p),
                "consecutive": self._consecutive_drift,
                "w1_mean": float(np.mean(w1)),
                "w2_mean": float(np.mean(w2)),
                "action": "RECALIBRATE"
            }
            self.drift_events.append(event)
            self._consecutive_drift = 0
            return event
        
        return None
    
    @property
    def drift_detected(self) -> bool:
        return len(self.drift_events) > 0

class MonitorReport:
    def __init__(self, shapiro_p, bias_ratio, entropy_norm, kg_growth_rate, drift_detected):
        self.shapiro_p = shapiro_p
        self.bias_ratio = bias_ratio
        self.entropy_norm = entropy_norm
        self.kg_growth_rate = kg_growth_rate
        self.drift_detected = drift_detected

class StatsMonitor:
    def __init__(self):
        self.drift_monitor = DriftMonitor()
        self.previous_kg_count = 0

    def _entropy_norm(self, severities: list[str]) -> float:
        counts = collections.Counter(severities)
        if not counts:
            return 0.0
        total = sum(counts.values())
        probs = [c / total for c in counts.values()]
        H = -sum(p * np.log2(p) for p in probs if p > 0)
        max_H = np.log2(4)
        return H / max_H if max_H > 0 else 0.0

    def _kg_delta(self, events: list) -> float:
        if not events:
            return 0.0
        current_kg_count = events[-1].knowledge_graph_snapshot.get("entity_count", 0)
        delta = current_kg_count - self.previous_kg_count
        self.previous_kg_count = current_kg_count
        return float(delta)

    def run(self, events: list) -> MonitorReport:
        if not events:
            return MonitorReport(1.0, 0.0, 1.0, 0.0, False)
        
        impacts = [e.impact_calibrated for e in events]
        def _calc_severity(impact: float) -> str:
            if impact >= 8.0: return "CRITICAL"
            if impact >= 6.0: return "HIGH"
            if impact >= 4.0: return "MEDIUM"
            return "LOW"
            
        severities = [_calc_severity(i) for i in impacts]
        
        try:
            stat, shapiro_p = shapiro(impacts)
        except ValueError:
            shapiro_p = 1.0
            
        bias_ratio = sum(i > 9.0 for i in impacts) / len(impacts) if impacts else 0.0
        entropy_norm = self._entropy_norm(severities)
        kg_growth_rate = self._kg_delta(events)
        
        drift_detected = False
        for impact in impacts:
            if self.drift_monitor.add_impact(impact):
                drift_detected = True
        
        if shapiro_p < 0.05: print("[STATS ALERT] Non-normal impact distribution")
        if bias_ratio > 0.60: print("[STATS ALERT] Impact bias detected")
        if entropy_norm < 0.60: print("[STATS ALERT] Severity concentration alert")
        if kg_growth_rate < 0: print("[STATS ALERT] KG shrinkage alert")
        if drift_detected: print("[STATS ALERT] Temporal drift alert")
            
        return MonitorReport(shapiro_p, bias_ratio, entropy_norm, kg_growth_rate, drift_detected)
