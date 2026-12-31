import numpy as np
import logging
from collections import deque
from typing import Dict, Tuple, Optional

# Yapılandırma
logging.basicConfig(level=logging.INFO, format='%(asctime)s - [%(levelname)s] - %(message)s')

class PredictiveZeroLatencyMitigator:
    """
    PREDICTIVE ZERO-LATENCY MITIGATION (V2.0 - OMNISSIAH UPGRADE)
    Klasik Lineer Regresyon yerine 'Kalman Filter' (State-Space) ve 'Exponential Moving Average' (EMA) 
    kullanılarak, kaos teorisine (Non-linear dynamics) uygun sıfır gecikmeli tahmin motoru.
    """
    def __init__(self, window_size: int = 15, preemption_threshold: float = 0.85):
        self.window_size = window_size
        self.threshold = preemption_threshold
        self.history: Dict[str, deque] = {}
        
        # Kalman Filter State Variables (per node)
        self.kf_state: Dict[str, Dict[str, float]] = {}
        
        # Process Noise & Measurement Noise (Q & R)
        self.Q = 1e-5  
        self.R = 0.01  

    def _init_kalman(self, node_id: str, initial_z: float):
        self.kf_state[node_id] = {
            'x_hat': initial_z,  # Estimated state
            'p': 1.0,            # Estimate error covariance
            'trend': 0.0         # Derivative of state
        }

    def _kalman_update(self, node_id: str, measurement: float) -> Tuple[float, float]:
        """1D Kalman Filtresi: Sinyaldeki gürültüyü (noise) anında temizler."""
        if node_id not in self.kf_state:
            self._init_kalman(node_id, measurement)
            
        state = self.kf_state[node_id]
        
        # Time Update (Predict)
        x_hat_minus = state['x_hat'] + state['trend']
        p_minus = state['p'] + self.Q
        
        # Measurement Update (Correct)
        K = p_minus / (p_minus + self.R) # Kalman Gain
        x_hat = x_hat_minus + K * (measurement - x_hat_minus)
        p = (1 - K) * p_minus
        
        # Update Trend (EMA of delta)
        alpha = 0.3
        state['trend'] = (alpha * (x_hat - state['x_hat'])) + ((1 - alpha) * state['trend'])
        
        state['x_hat'] = x_hat
        state['p'] = p
        
        return x_hat, state['trend']

    def feed_sensor_data(self, node_id: str, current_z_score: float) -> str:
        """Sensör verisini mikrosaniyede işler ve sinyali filtreleyip geleceği projekte eder."""
        if node_id not in self.history:
            self.history[node_id] = deque(maxlen=self.window_size)
            
        self.history[node_id].append(current_z_score)
        
        # Sinyal Gürültü Temizliği (Kalman Filtering)
        filtered_z, current_trend = self._kalman_update(node_id, current_z_score)
        
        if len(self.history[node_id]) == self.window_size:
            # İvme (Acceleration) kontrolü
            acceleration = current_trend - (self.kf_state[node_id].get('prev_trend', current_trend))
            self.kf_state[node_id]['prev_trend'] = current_trend
            
            # Dinamik Projeksiyon Ufku (Eğer ivme yüksekse daha uzağa bak)
            horizon_steps = 5 if acceleration < 0.05 else 10
            
            # Non-linear projection
            predicted_score = filtered_z + (current_trend * horizon_steps) + (0.5 * acceleration * (horizon_steps**2))
            
            if predicted_score >= self.threshold:
                return self._execute_preemptive_strike(
                    node_id, predicted_score, filtered_z, current_trend, horizon_steps
                )
                
        return "MONITORING_SAFE"

    def _execute_preemptive_strike(self, node_id: str, pred: float, current: float, trend: float, horizon: int) -> str:
        logging.warning(
            f"⚡ [MAS_ORCHESTRATOR PRECOG] {node_id} İÇİN FELAKET ÖNGÖRÜSÜ KESİNLEŞTİ!\n"
            f"   ├─ Mevcut Filtrelenmiş Durum: {current:.3f}\n"
            f"   ├─ Kritik Eğim (Trend): +{trend:.4f} / tick\n"
            f"   ├─ {horizon} Tick Sonrası Beklenen Hasar: {pred:.3f} (Sınır: {self.threshold})\n"
            f"   └─ PREEMPTIVE KILL SWITCH DEVREDE. Şalter kapatılıyor..."
        )
        return "PREEMPTIVE_KILL_SWITCH_ENGAGED"

if __name__ == "__main__":
    shield = PredictiveZeroLatencyMitigator(window_size=10)
    # Gürültülü bir sensör drift simülasyonu (Noise eklenmiş)
    np.random.seed(42)
    base_signal = np.linspace(0.1, 0.75, 15)
    noise = np.random.normal(0, 0.05, 15)
    noisy_signal = base_signal + noise

    logging.info("📈 KALMAN FİLTRELİ PREDİKTİF SİMÜLASYON BAŞLIYOR...")
    for i, z in enumerate(noisy_signal):
        action = shield.feed_sensor_data("ZONE_A_CHILLER", z)
        logging.info(f"Tick {i:02d} | Z-Raw: {z:.3f} -> Durum: {action}")
