import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, davies_bouldin_score

try:
    import hdbscan
    import umap
    ADVANCED_AVAILABLE = True
except ImportError:
    ADVANCED_AVAILABLE = False

class AdvancedClusterer:
    """
    HDBSCAN + UMAP tabanlı yoğunluk kümeleme.
    hdbscan/umap kurulu değilse K-Means fallback.
    Kurulum: pip install hdbscan umap-learn
    """
    def __init__(self, min_cluster_size=3, n_components=2):
        self.min_cluster_size = min_cluster_size
        self.n_components = n_components
        self.scaler = StandardScaler()
        self.reducer = None
        self.clusterer = None
        self.labels_ = None

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        X_scaled = self.scaler.fit_transform(X)

        if ADVANCED_AVAILABLE:
            self.reducer = umap.UMAP(
                n_components=self.n_components,
                random_state=42, min_dist=0.1
            )
            X_reduced = self.reducer.fit_transform(X_scaled)
            self.clusterer = hdbscan.HDBSCAN(
                min_cluster_size=self.min_cluster_size,
                min_samples=2,
                metric='euclidean',
                cluster_selection_method='eom'
            )
            self.labels_ = self.clusterer.fit_predict(X_reduced)
            self.probabilities_ = self.clusterer.probabilities_
        else:
            from sklearn.cluster import KMeans
            self.clusterer = KMeans(n_clusters=2, random_state=42, n_init=10)
            self.labels_ = self.clusterer.fit_predict(X_scaled)

        return self.labels_

    def validate(self, X: np.ndarray) -> dict:
        X_scaled = self.scaler.transform(X)
        valid_mask = self.labels_ != -1  # HDBSCAN noise noktaları hariç
        if valid_mask.sum() < 2:
            return {'error': 'Insufficient valid points'}
        sil = silhouette_score(X_scaled[valid_mask], self.labels_[valid_mask])
        db  = davies_bouldin_score(X_scaled[valid_mask], self.labels_[valid_mask])
        return {
            'silhouette': round(sil, 4),
            'davies_bouldin': round(db, 4),
            'n_clusters': len(set(self.labels_)) - (1 if -1 in self.labels_ else 0),
            'noise_points': int((self.labels_ == -1).sum()),
            'passed': sil >= 0.70
        }
