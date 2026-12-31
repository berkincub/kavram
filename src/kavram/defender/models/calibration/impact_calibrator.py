from scipy.stats import beta as beta_dist
from scipy.stats import shapiro, boxcox
import numpy as np

class ImpactMagnitudeCalibrator:
    """
    Beta dağılımı veya Box-Cox ile Impact Magnitude normalleştirir.
    Shapiro-Wilk p > 0.05 hedefi.
    """
    def __init__(self, method='beta'):  # method: 'beta' | 'boxcox'
        self.method = method
        self.params = None

    def fit(self, impact_values: np.ndarray):
        x = np.clip((impact_values - 1) / 9, 1e-6, 1 - 1e-6)
        if self.method == 'beta':
            a, b, loc, scale = beta_dist.fit(x, floc=0, fscale=1)
            self.params = (a, b)
        elif self.method == 'boxcox':
            _, self.params = boxcox(x)
        return self

    def transform(self, impact_values: np.ndarray) -> np.ndarray:
        x = np.clip((impact_values - 1) / 9, 1e-6, 1 - 1e-6)
        if self.method == 'beta':
            a, b = self.params
            calibrated = beta_dist.cdf(x, a, b) * 9 + 1
        elif self.method == 'boxcox':
            from scipy.stats import boxcox_normmax
            calibrated = boxcox(x, self.params) * 9 + 1
        return calibrated

    def validate(self, calibrated_values: np.ndarray) -> dict:
        stat, p = shapiro(calibrated_values)
        skew = float(np.mean(((calibrated_values - calibrated_values.mean())
                              / calibrated_values.std()) ** 3))
        return {
            'shapiro_w': round(stat, 4),
            'shapiro_p': round(p, 6),
            'skewness': round(skew, 4),
            'passed': p > 0.05 and abs(skew) <= 0.5
        }
