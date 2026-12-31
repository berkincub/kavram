import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [FDIA_ENGINE] - %(message)s')

class JacobianFDIA:
    """
    False Data Injection Attack (FDIA) Jeneratörü
    
    Standart bir hacker simülasyonunun aksine, sistemin matematiksel zafiyetlerine
    (Jacobian matrisinin Null-Space'ine veya düşük varyanslı özvektörlerine) saldırır.
    
    Teorem:
    Sistemin gözlem denklemi: z = Hx + e
    FDIA Saldırı Vektörü: z_a = z + a
    Eğer 'a' vektörü H'ın sütun uzayındaysa (a = Hc), Kalıntı (Residual) Testleri 
    saldırıyı fark edemez (Stealthy Attack).
    """
    def __init__(self):
        # H matrisi: Binanın GCN Topolojik İlişki Matrisi (Örnek: Temp, Vib, CO2 etkileşimleri)
        # 3 Gözlem (Sensör), 2 Gizli Durum (State) varsayımı
        self.H = np.array([
            [1.0, 0.2],  # Sıcaklık State 1'e çok, State 2'ye az duyarlı
            [0.1, 1.0],  # Titreşim State 2'ye çok duyarlı
            [0.8, 0.5]   # CO2 her iki state'ten de etkileniyor
        ])
        logging.info("Jacobian H Matrisi yüklendi. Stealthy vektörler hesaplanmaya hazır.")

    def generate_stealthy_attack(self, current_sensor_vector: np.ndarray, target_deviation: float) -> np.ndarray:
        """
        Sistemi kandıracak (Mahalanobis mesafesini minimumda tutacak) sinsi vektör üretir.
        """
        # c: Saldırganın gizli durumları manipüle etme vektörü
        c = np.array([target_deviation, -target_deviation * 0.1])
        
        # a = Hc (Stealthy Attack Vector)
        attack_vector = np.dot(self.H, c)
        
        # Sonuç: Zehirli Sensör Verisi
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
    print("Zehirli Sensör Verisi:", poisoned)
