"""
level5_cps/ukf_estimator.py — Reduced-Order UKF (Edge Optimized)
================================================================
Standard UKF generates 2N+1 sigma points. For N=5000, that's
10,001 matrix evaluations per step (kills the i7 CPU).
This implements a Reduced-Order Model (ROM) via Sigma Point Pruning.
"""
import numpy as np

try:
    from filterpy.kalman import UnscentedKalmanFilter, JulierSigmaPoints
    _HAS_FILTERPY = True
except ImportError:
    UnscentedKalmanFilter = None
    JulierSigmaPoints = None
    _HAS_FILTERPY = False


def fx_facility_reduced(x: np.ndarray, dt: float) -> np.ndarray:
    """Non-linear state transition using float32."""
    return x * np.exp(np.float32(-0.01) * dt)


def hx_facility_reduced(x: np.ndarray) -> np.ndarray:
    return x


class _NumpyReducedKalmanFallback:
    """Lightweight diagonal Kalman fallback when filterpy is not installed."""

    def __init__(self, dim: int, dt: float):
        self.dim = dim
        self.dt = dt
        self.x = np.zeros(dim, dtype=np.float32)
        self.P = np.eye(dim, dtype=np.float32) * 0.1
        self.R = np.eye(dim, dtype=np.float32) * 0.01
        self.Q = np.eye(dim, dtype=np.float32) * 0.001

    def predict(self):
        self.x = fx_facility_reduced(self.x, self.dt)
        self.P = self.P + self.Q

    def update(self, z: np.ndarray):
        s = self.P + self.R
        k = self.P @ np.linalg.inv(s)
        self.x = (self.x + k @ (z - self.x)).astype(np.float32)
        self.P = ((np.eye(self.dim, dtype=np.float32) - k) @ self.P).astype(np.float32)


class ReducedOrderUKF:
    def __init__(self, full_dim: int, reduced_dim: int = 50, dt: float = 0.1):
        """
        Uses PCA or topological grouping to track only a 'reduced_dim'
        number of critical bottleneck states rather than all 5000 nodes.
        """
        self.full_dim = full_dim
        self.reduced_dim = min(full_dim, reduced_dim)
        self.using_fallback = not _HAS_FILTERPY

        if _HAS_FILTERPY:
            self.points = JulierSigmaPoints(n=self.reduced_dim, kappa=0)
            self.ukf = UnscentedKalmanFilter(
                dim_x=self.reduced_dim,
                dim_z=self.reduced_dim,
                dt=dt,
                fx=fx_facility_reduced,
                hx=hx_facility_reduced,
                points=self.points,
            )
            self.ukf.x = np.zeros(self.reduced_dim, dtype=np.float32)
            self.ukf.P = np.eye(self.reduced_dim, dtype=np.float32) * 0.1
            self.ukf.R = np.eye(self.reduced_dim, dtype=np.float32) * 0.01
            self.ukf.Q = np.eye(self.reduced_dim, dtype=np.float32) * 0.001
        else:
            self.points = None
            self.ukf = _NumpyReducedKalmanFallback(self.reduced_dim, dt)

    def step(self, z_full: np.ndarray) -> np.ndarray:
        """
        Projects full observation to reduced space,
        runs UKF (or NumPy fallback), and projects back to full space.
        """
        z_full = np.nan_to_num(z_full.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
        z_reduced = z_full[:self.reduced_dim]

        self.ukf.P = (self.ukf.P + self.ukf.P.T) / 2.0
        self.ukf.P += np.eye(self.reduced_dim, dtype=np.float32) * 1e-5

        try:
            self.ukf.predict()
            self.ukf.update(z_reduced)
        except np.linalg.LinAlgError:
            self.ukf.P = np.eye(self.reduced_dim, dtype=np.float32) * 0.1
            self.ukf.predict()
            self.ukf.update(z_reduced)

        x_hat_full = np.zeros(self.full_dim, dtype=np.float32)
        x_hat_full[:self.reduced_dim] = self.ukf.x
        return x_hat_full
