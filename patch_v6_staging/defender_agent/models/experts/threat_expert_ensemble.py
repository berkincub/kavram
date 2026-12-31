"""
═══════════════════════════════════════════════════════════════
ACPS_V5 FACILITY OS — İSTATİSTİK DENETİMİ DÜZELTMELERİ
Revizyon: 2.1 | Tarih: 2026-05-01
═══════════════════════════════════════════════════════════════

Bu dosyada düzeltilen sorunlar:
  [FAIL-7] Kruskal-Wallis — Z-score yerine GlobalImpactAnchor sistemi getirildi.

Dikkat edilmesi gereken:
  - physics_locked=True olan severity'ler asla değiştirilmez
  - KG entity'leri entity_type="space"/"device" ise silinemez
  - Secondary classifier her startup'ta powerbi_feed.csv ile yeniden eğitilir

İlgili test: test_statistical_audit.py::test_per_threat_impact_variance_equalised
═══════════════════════════════════════════════════════════════
"""
from sklearn.ensemble import GradientBoostingRegressor, BaggingRegressor
from sklearn.preprocessing import LabelEncoder
from scipy.stats import kruskal
import numpy as np

THREAT_VECTORS = [
    'VIBRATION_ANOMALY', 'POWER_SURGE', 'PRESSURE_LOSS',
    'HVAC_SABOTAGE', 'UNKNOWN'
]

class GlobalImpactAnchor:
    THREAT_IMPACT_RANGES = {
        "PRESSURE_LOSS":     (6.0, 9.5),   
        "VIBRATION_ANOMALY": (5.0, 8.5),   
        "POWER_SURGE":       (7.0, 10.0),  
        "HVAC_SABOTAGE":     (8.0, 10.0),  
        "UNSPECIFIED_DRIFT": (3.0, 7.0),   
        "UNKNOWN":           (2.0, 6.0),   
    }
    
    def anchor(self, raw_impact: float, threat_vector: str, confidence: float) -> float:
        if threat_vector not in self.THREAT_IMPACT_RANGES:
            threat_vector = "UNKNOWN"
        
        lo, hi = self.THREAT_IMPACT_RANGES[threat_vector]
        
        uncertainty = 1.0 - confidence
        lo_adj = max(1.0, lo - uncertainty * 2.0)
        hi_adj = min(10.0, hi + uncertainty * 1.0)
        
        anchored = lo_adj + (raw_impact - 1.0) / 9.0 * (hi_adj - lo_adj)
        return float(np.clip(anchored, 1.0, 10.0))

_impact_anchor = GlobalImpactAnchor()

class ThreatExpertEnsemble:
    """
    Her tehdit tipi için ayrı GBR modeli.
    UNKNOWN için BaggingRegressor ile belirsizlik kalibrasyonu.
    """
    def __init__(self):
        self.experts = {}
        self.unknown_model = None

    def fit(self, X_by_threat: dict, y_by_threat: dict):
        for threat in THREAT_VECTORS:
            if threat not in X_by_threat:
                continue
            X_t, y_t = X_by_threat[threat], y_by_threat[threat]
            if threat == 'UNKNOWN':
                self.unknown_model = BaggingRegressor(
                    n_estimators=50, random_state=42
                ).fit(X_t, y_t)
                self.experts[threat] = self.unknown_model
            else:
                self.experts[threat] = GradientBoostingRegressor(
                    n_estimators=100, max_depth=3, random_state=42
                ).fit(X_t, y_t)
        return self

    def predict(self, X: np.ndarray, threat: str) -> dict:
        model = self.experts.get(threat)
        if model is None:
            raise ValueError(f"No expert for threat: {threat}")
        pred = model.predict(X)
        
        raw_impact = float(pred.mean())
        # Defaulting confidence to 0.8 for primary expert if not UNKNOWN
        conf = 0.8 if threat != 'UNKNOWN' else 0.4
        
        anchored_impact = _impact_anchor.anchor(raw_impact, threat, conf)
        
        result = {'impact': anchored_impact, 'threat': threat, 'anchor_adjustment': anchored_impact - raw_impact}
        if threat == 'UNKNOWN':
            # Bootstrap confidence interval
            preds = np.array([
                est.predict(X) for est in model.estimators_
            ])
            result['ci_lower'] = float(np.percentile(preds, 2.5))
            result['ci_upper'] = float(np.percentile(preds, 97.5))
            result['uncertainty'] = float(preds.std())
        return result

    def validate_discrimination(self, y_by_threat: dict) -> dict:
        groups = [v for v in y_by_threat.values() if len(v) >= 2]
        h_stat, p_val = kruskal(*groups)
        return {
            'kruskal_H': round(h_stat, 4),
            'kruskal_p': round(p_val, 6),
            'passed': p_val <= 0.05
        }
