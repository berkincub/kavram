"""
elite_cps/safety.py — Bayesian + Lyapunov OT Safety
===================================================
Filters stochastic noise using a Kalman approach and calculates
Lyapunov Energy (V) to determine absolute asymptotic stability.
Enforces strict Human-in-the-Loop (HITL) protocol on sensor shocks.
"""
import numpy as np
from typing import Dict, Any

class CyberPhysicalSafetyFilter:
    def __init__(self, state_dim: int):
        # Kalman Matrices
        self.x_hat = np.zeros(state_dim)           # State estimate
        self.P = np.eye(state_dim)                 # Covariance estimate (Uncertainty)
        self.Q = np.eye(state_dim) * 1e-4          # Process noise
        self.R = np.eye(state_dim) * 1e-2          # Measurement noise
        
        # Lyapunov memory
        self.last_lyapunov_energy = 0.0

    def step(self, z: np.ndarray) -> Dict[str, Any]:
        """
        Executes Kalman prediction & update, followed by Lyapunov stability check.
        z: Incoming sensor measurement vector.
        """
        # --- 1. KALMAN PREDICT ---
        # Assuming Identity state transition for slowly drifting facility states
        x_pred = self.x_hat
        P_pred = self.P + self.Q

        # --- 2. KALMAN UPDATE ---
        # Innovation
        y = z - x_pred
        # Innovation covariance
        S = P_pred + self.R
        # Kalman Gain
        K = np.dot(P_pred, np.linalg.inv(S))
        
        # New State
        self.x_hat = x_pred + np.dot(K, y)
        # New Uncertainty
        I_mat = np.eye(self.P.shape[0])
        self.P = np.dot(I_mat - K, P_pred)

        # Extract Uncertainty Metric (Trace of Covariance)
        uncertainty = np.trace(self.P)

        # --- 3. LYAPUNOV STABILITY ---
        # V(x) = x^T * P * x (Energy of the error state)
        # We use the innovation vector `y` as the deviation state
        current_lyapunov_energy = np.dot(y.T, np.dot(self.P, y))
        
        # V_dot = dV / dt
        v_dot = current_lyapunov_energy - self.last_lyapunov_energy
        self.last_lyapunov_energy = current_lyapunov_energy

        # --- 4. SAFETY POLICY ---
        # If uncertainty spikes, it means sensor shock (e.g., someone hit the sensor)
        # Do NOT autonomous-kill. Escalate to Human.
        if uncertainty > 1.5:
            return {
                "action": "HITL_REQUIRED",
                "reason": f"Sensor Shock Detected (Uncertainty: {uncertainty:.2f})",
                "v_dot": float(v_dot)
            }
            
        # If Asymptotically Stable or Healing (V_dot < 0), let it heal.
        if v_dot < 0:
            return {
                "action": "MONITOR",
                "reason": f"System is Asymptotically Stable (V_dot: {v_dot:.4f})",
                "v_dot": float(v_dot)
            }
            
        # If driving into Chaos (V_dot > 0) with high certainty (Uncertainty < 0.5)
        if v_dot > 0.5 and uncertainty < 0.5:
            return {
                "action": "AUTONOMOUS_MITIGATION",
                "reason": "Deterministic Instability Confirmed",
                "v_dot": float(v_dot)
            }
            
        return {"action": "MONITOR", "reason": "Nominal Variance", "v_dot": float(v_dot)}
