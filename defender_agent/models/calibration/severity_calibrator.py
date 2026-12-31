from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from scipy.stats import entropy
import numpy as np

SEVERITY_SCHEMA = {
    'LOW':      (0.0, 3.0),
    'MEDIUM':   (3.0, 5.0),
    'HIGH':     (5.0, 7.0),
    'CRITICAL': (7.0, 9.0),
    'EXTREME':  (9.0, 10.1)
}

def remap_severity(impact: float) -> str:
    for label, (lo, hi) in SEVERITY_SCHEMA.items():
        if lo <= impact < hi:
            return label
    return 'EXTREME'

class SeverityCalibrator:
    """
    Platt Scaling ile 5 seviyeli kalibre sınıflandırıcı.
    Temperature Scaling alternatifi de desteklenir.
    """
    def __init__(self, method='sigmoid'):  # 'sigmoid' | 'isotonic'
        self.method = method
        self.clf = CalibratedClassifierCV(
            LogisticRegression(max_iter=1000, multi_class='multinomial'),
            method=method, cv=3
        )

    def fit(self, X: np.ndarray, impact_values: np.ndarray):
        y = np.array([remap_severity(v) for v in impact_values])
        self.clf.fit(X, y)
        return self

    def predict_with_confidence(self, X: np.ndarray) -> dict:
        labels = self.clf.predict(X)
        probas = self.clf.predict_proba(X)
        confidence = probas.max(axis=1)
        return {'labels': labels, 'confidence': confidence, 'probas': probas}

    def validate_entropy(self, predictions) -> dict:
        from collections import Counter
        counts = Counter(predictions)
        total = len(predictions)
        probs = np.array([counts.get(k, 0) / total for k in SEVERITY_SCHEMA])
        H = entropy(probs[probs > 0], base=2)
        max_H = np.log2(len(SEVERITY_SCHEMA))
        return {
            'shannon_entropy': round(H, 4),
            'normalized': round(H / max_H, 4),
            'passed': H / max_H >= 0.85,
            'distribution': dict(counts)
        }
