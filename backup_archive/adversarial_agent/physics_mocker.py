import random
import pandas as pd
from typing import List, Dict
from .physics_validator import ThermoValidator

class PhysicsConstrainedAdversarialSimulator:
    """
    Termodinamik çıpası olan, fiziksel olarak geçerli sentetik anomali üreticisi.
    """
    def __init__(self, validator: ThermoValidator = None):
        self.validator = validator or ThermoValidator()
        
    def generate(self, n=2000) -> pd.DataFrame:
        valid_scenarios = []
        attempts = 0
        
        while len(valid_scenarios) < n:
            attempts += 1
            # Random Domain Randomization
            duration = random.uniform(60, 3600)  # 1 dk ile 1 saat arası
            temp_change = random.uniform(-20, 20) 
            pressure_change = random.uniform(-1000, 1000)
            
            scenario = {
                'id': f"MOCK_{len(valid_scenarios)}",
                'duration': duration,
                'temperature_change': temp_change,
                'pressure_change': pressure_change,
                'threat_type': random.choice(['HVAC_SABOTAGE', 'PRESSURE_LOSS', 'VIBRATION_ANOMALY']),
                'source': 'ADVERSARIAL_SIMULATOR_PHYSICS'
            }
            
            # Fizik filtresi (Evcilleştirme noktası)
            if self.validator.validate_scenario(scenario):
                # Ek özellikler
                scenario['target_node'] = f"Room_{random.randint(100, 999)}"
                valid_scenarios.append(scenario)
                
        print(f"[AdversarialSimulator] {n} adet fiziksel geçerli senaryo üretildi. Reddedilme oranı: {(1 - n/attempts)*100:.1f}%")
        return pd.DataFrame(valid_scenarios)
