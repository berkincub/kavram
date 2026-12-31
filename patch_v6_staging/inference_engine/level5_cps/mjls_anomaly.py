"""
level5_cps/mjls_anomaly.py — Regime-Aware Anomaly Detection
=============================================================
Uses Markov Jump Linear Systems (MJLS) to track K building regimes.
Applies a Transition Hysteresis Penalty during Viterbi tracking to 
prevent 'chattering' (rapid oscillating between states on boundaries).
"""
import numpy as np

class RegimeAwareMJLS:
    def __init__(self, n_regimes: int = 5, hysteresis_penalty: float = 2.0):
        self.K = n_regimes
        self.hysteresis_penalty = hysteresis_penalty
        
        # Transition Probability Matrix (A)
        # High probability to stay in current regime (diagonals ~0.9)
        self.T_mat = np.eye(self.K) * 0.9 + np.ones((self.K, self.K)) * (0.1 / self.K)
        # Normalize rows to 1
        self.T_mat = self.T_mat / self.T_mat.sum(axis=1, keepdims=True)
        
        # Log space for stability
        self.log_T = np.log(self.T_mat)
        
        # Initial belief
        self.log_prob = np.log(np.ones(self.K) / self.K)
        
        self.current_regime = 0

    def calculate_emission_prob(self, z: np.ndarray) -> np.ndarray:
        """
        Mock emission probabilities (P(z | Regime_k)).
        In reality, evaluated via Multivariate Gaussians for each regime.
        Returns log probabilities.
        """
        # Mock: Random likelihoods for demonstration
        probs = np.random.rand(self.K)
        probs = probs / np.sum(probs)
        return np.log(probs + 1e-9)

    def step_viterbi(self, z: np.ndarray) -> int:
        """
        Executes a single step of forward HMM tracking (Viterbi-like decoding)
        with Transition Hysteresis Penalty.
        """
        log_emission = self.calculate_emission_prob(z)
        
        # Calculate transition costs from current state to all next states
        # Add Hysteresis Penalty for switching states (if next_state != current_regime)
        transition_costs = self.log_T[self.current_regime, :]
        
        # CRITICAL MATH FIX: Transition Hysteresis Penalty
        # Prevents high-frequency switching when emission probs are very close.
        penalty_mask = np.ones(self.K) * (-self.hysteresis_penalty)
        penalty_mask[self.current_regime] = 0.0 # No penalty to stay in same state
        
        # Total log likelihood = Emission + Transition + Hysteresis
        total_log_prob = log_emission + transition_costs + penalty_mask
        
        # Update current regime (Argmax)
        new_regime = int(np.argmax(total_log_prob))
        
        if new_regime != self.current_regime:
            print(f"[MJLS] Regime Shift Detected: {self.current_regime} -> {new_regime}")
            self.current_regime = new_regime
            
        return self.current_regime

if __name__ == "__main__":
    mjls = RegimeAwareMJLS(n_regimes=5, hysteresis_penalty=3.0)
    z = np.array([25.0, 0.02, 450.0])
    
    # Simulate a stream
    print("Simulating MJLS tracking with Hysteresis...")
    for i in range(10):
        r = mjls.step_viterbi(z)
