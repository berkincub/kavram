import numpy as np

class ThermoValidator:
    """
    AdversarialSimulator tarafından üretilen senaryoları basit fizik yasalarıyla (termodinamik, akışkanlar mekaniği) doğrular.
    Gerçeklik payı olmayan senaryoları reddeder.
    """
    def __init__(self, room_volume_m3=50.0, air_heat_capacity_j_kg_k=1005, air_density_kg_m3=1.225):
        self.mass_of_air = room_volume_m3 * air_density_kg_m3
        self.heat_capacity = air_heat_capacity_j_kg_k
        self.max_hvac_power_w = 5000  # 5 kW cooling/heating power max

    def validate_temperature_delta(self, delta_t: float, duration_seconds: float) -> bool:
        """
        Belirli bir sürede yaşanan sıcaklık değişiminin sistemin gücünü aşıp aşmadığını kontrol eder.
        Q = m * c * dT -> P = Q / t
        """
        energy_required = self.mass_of_air * self.heat_capacity * abs(delta_t)
        power_required = energy_required / max(1.0, duration_seconds)
        
        # Çarpan (örn. 3.0), bir yangın veya direkt dış hava teması ihtimaline karşı toleranstır.
        is_possible = power_required <= (self.max_hvac_power_w * 3.0)
        return is_possible

    def validate_pressure_drop(self, delta_pressure_pa: float, time_sec: float) -> bool:
        """Borulardaki aşırı basınç düşüşünü (patlama vs) fiziksel hız limitleriyle doğrular."""
        max_drop_rate = 500.0 # Pa/s (Örnek eşik)
        drop_rate = abs(delta_pressure_pa) / max(1.0, time_sec)
        return drop_rate <= max_drop_rate

    def validate_scenario(self, scenario: dict) -> bool:
        """Tüm fiziksel kuralları uygular."""
        if 'temperature_change' in scenario and 'duration' in scenario:
            if not self.validate_temperature_delta(scenario['temperature_change'], scenario['duration']):
                return False
                
        if 'pressure_change' in scenario and 'duration' in scenario:
            if not self.validate_pressure_drop(scenario['pressure_change'], scenario['duration']):
                return False
                
        return True
