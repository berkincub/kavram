import numpy as np
from scipy.stats import bootstrap, shapiro, mannwhitneyu, kruskal
from sklearn.model_selection import LeaveOneOut, cross_val_score
from sklearn.metrics import r2_score

class StatisticalValidator:
    """
    Tüm model sonuçlarına Bootstrap CI ve LOO-CV ekler.
    Bilimsel raporlama standardı: her metrik CI ile birlikte.
    """
    def __init__(self, n_bootstrap=10_000, confidence=0.95):
        self.n_bootstrap = n_bootstrap
        self.confidence = confidence

    def bootstrap_ci(self, data: np.ndarray, statistic=np.mean) -> dict:
        result = bootstrap(
            (data,),
            statistic=statistic,
            n_resamples=self.n_bootstrap,
            confidence_level=self.confidence,
            method='BCa'  # Bias-corrected accelerated
        )
        return {
            'estimate': round(statistic(data), 4),
            'ci_lower': round(result.confidence_interval.low, 4),
            'ci_upper': round(result.confidence_interval.high, 4),
            'ci_level': self.confidence
        }

    def loo_cv(self, model, X: np.ndarray, y: np.ndarray) -> dict:
        loo = LeaveOneOut()
        scores = cross_val_score(model, X, y, cv=loo, scoring='r2')
        return {
            'loo_r2_mean': round(scores.mean(), 4),
            'loo_r2_std':  round(scores.std(), 4),
            'loo_r2_ci':   self.bootstrap_ci(scores),
            'passed': scores.mean() >= 0.65
        }

    def full_report(self, impact_values: np.ndarray) -> dict:
        sw_stat, sw_p = shapiro(impact_values)
        return {
            'n': len(impact_values),
            'mean_ci':    self.bootstrap_ci(impact_values, np.mean),
            'median_ci':  self.bootstrap_ci(impact_values, np.median),
            'std_ci':     self.bootstrap_ci(impact_values, np.std),
            'shapiro': {
                'W': round(sw_stat, 4),
                'p': round(sw_p, 6),
                'ci': self.bootstrap_ci(np.array([sw_stat]), lambda x: x[0])
            }
        }

    def effect_size_cohens_d(self, group1: np.ndarray,
                              group2: np.ndarray) -> dict:
        pooled_std = np.sqrt((group1.std()**2 + group2.std()**2) / 2)
        d = (group1.mean() - group2.mean()) / (pooled_std + 1e-9)
        return {
            'cohens_d': round(d, 4),
            'interpretation': (
                'negligible' if abs(d) < 0.2 else
                'small'      if abs(d) < 0.5 else
                'medium'     if abs(d) < 0.8 else 'large'
            )
        }
