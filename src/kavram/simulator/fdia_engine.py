import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [FDIA_ENGINE] - %(message)s')

class JacobianFDIA:
    """Research implementation of Jacobian-based false-data injection analysis.

    Observation model: z = Hx + e
    Injected data: z_a = z + a
    For a = Hc, a residual-based detector may not identify the injected values.
    """
    def __init__(self):
        # Provisional sensor-to-state observation matrix.
        self.H = np.array([
            [1.0, 0.2],  # Sıcaklık State 1'e çok, State 2'ye az duyarlı
            [0.1, 1.0],  # Titreşim State 2'ye çok duyarlı
            [0.8, 0.5]   # CO2 her iki state'ten de etkileniyor
        ])
        logging.info("Observation matrix initialized.")

    def generate_stealthy_attack(self, current_sensor_vector: np.ndarray, target_deviation: float) -> np.ndarray:
        """
        Generate a test vector for the configured observation matrix.
        """
        # Define the state perturbation.
        c = np.array([target_deviation, -target_deviation * 0.1])
        
        # Compute the injected-data vector.
        attack_vector = np.dot(self.H, c)
        
        # Apply the perturbation to the sensor values.
        poisoned_vector = current_sensor_vector + attack_vector
        
        logging.info(f"Stealthy Enjeksiyon: {np.round(attack_vector, 2)} eklendi.")
        return poisoned_vector

if __name__ == "__main__":
    engine = JacobianFDIA()
    normal_data = np.array([22.0, 0.01, 400.0])
    
    print("\n--- NORMAL VERİ ---")
    print(normal_data)
    
    print("\n--- FDIA SİBER SALDIRISI ---")
    # Sistemin alarm sınırlarını delmek için state_1'i 5 derece saptır
    poisoned = engine.generate_stealthy_attack(normal_data, target_deviation=5.0)
    print("Perturbed sensor data:", poisoned)
