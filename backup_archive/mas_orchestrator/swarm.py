import asyncio
import json
import logging
import numpy as np
from typing import Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [MAPE-K] - %(message)s')

class AutonomicMapekLoop:
    """
    SİBER-FİZİKSEL ORGANİZMA KONTROL DÖNGÜSÜ (MAPE-K)
    LangGraph, CrewAI veya LLM gibi ağır/deterministik olmayan yapılar kullanılmaz.
    Saf Asenkron Python (asyncio) ile Edge (Uç Nokta) cihazlarında çalışacak hafifliktedir.
    
    M: Monitor (Gözlem)
    A: Analyze (Analiz)
    P: Plan (Planlama)
    E: Execute (İcra/Müdahale)
    K: Knowledge (Bilgi Grafiği/Hafıza)
    """
    def __init__(self):
        # [K] Knowledge Base (Sistemin Hafızası ve Topolojisi - Literatür Odaklı)
        # Çok Değişkenli Mahalanobis Uzaklığı için Beklenen Ortalama ve Ters Kovaryans Matrisi
        # Sensör Vektörü: [Temperature, Vibration, CO2]
        self.mean_vector = np.array([22.0, 0.01, 400.0])
        # Sistem topolojisinden (GCN) öğrenilen korelasyonlar (Örn: Sıcaklık artınca titreşim de artar)
        cov_matrix = np.array([
            [2.0,  0.05, 10.0], 
            [0.05, 0.01,  0.5], 
            [10.0, 0.5, 500.0]
        ])
        self.cov_matrix_inv = np.linalg.inv(cov_matrix)
        
        # 3 serbestlik derecesi (DOF) için Chi-Square tablosundan %99 güven aralığı eşiği (Mahalanobis Distance limit)
        self.mahalanobis_threshold = 11.34 
        
        # Lyapunov Kararlılık Katsayısı (V_dot)
        self.lyapunov_energy = 0.0

    async def monitor(self, raw_payload: str) -> Dict[str, Any]:
        """[M] Gözlem: Sensör verisini doğrula ve parse et. (Zehirli veriyi burada engeller)"""
        try:
            data = json.loads(raw_payload)
            # Hızlı şema doğrulaması
            if not isinstance(data, dict) or "temperature" not in data:
                raise ValueError("Eksik veya hatalı sensör şeması.")
            logging.info(f"[MONITOR] Veri yakalandı: {data}")
            return {"status": "ok", "data": data}
        except Exception as e:
            logging.error(f"[MONITOR] ☠️ Zehirli/Bozuk veri enjeksiyonu tespit edildi: {e}")
            return {"status": "error", "error": str(e)}

    async def analyze(self, monitor_out: Dict[str, Any]) -> Dict[str, Any]:
        """[A] Analiz: Çok Değişkenli Mahalanobis Uzaklığı (Mahalanobis Distance) ile Topolojik Sapma Tespiti"""
        if monitor_out["status"] != "ok":
            return monitor_out
        
        data = monitor_out["data"]
        
        # 1. Sensörleri Vektör Uzayına Al
        try:
            temp = float(data.get("temperature", 22.0))
            vib  = float(data.get("vibration", 0.01))
            co2  = float(data.get("co2", 400.0))
        except ValueError:
            return {"status": "error", "error": "Veri sayısal değil."}
            
        sensor_vector = np.array([temp, vib, co2])
        
        # 2. Mahalanobis Mesafesi Hesaplama (Literatür Standardı Anomali Tespiti)
        delta = sensor_vector - self.mean_vector
        mahalanobis_dist = np.sqrt(np.dot(np.dot(delta.T, self.cov_matrix_inv), delta))
        
        # 3. Lyapunov Enerji (V_dot) güncellemesi (Sistemin kaosa sürüklenme hızı)
        # V(x) = (1/2) * mahalanobis_dist^2
        prev_energy = self.lyapunov_energy
        self.lyapunov_energy = 0.5 * (mahalanobis_dist ** 2)
        v_dot = self.lyapunov_energy - prev_energy  # V_dot > 0 ise sistem dengeden (equilibrium) uzaklaşıyor demektir.
        
        is_anomalous = mahalanobis_dist > self.mahalanobis_threshold
        
        if is_anomalous:
            logging.warning(f"[ANALYZE] ⚠️ MANİFOLD SAPMASI! Mahalanobis: {mahalanobis_dist:.2f} > {self.mahalanobis_threshold}. V_dot: {v_dot:.2f}")
        else:
            logging.info(f"[ANALYZE] Manifold İçi. Mahalanobis: {mahalanobis_dist:.2f}")
            
        return {
            "status": "ok", 
            "is_anomalous": is_anomalous, 
            "mahalanobis_dist": float(mahalanobis_dist),
            "v_dot": float(v_dot),
            "data": data
        }

    async def plan(self, analyze_out: Dict[str, Any]) -> Dict[str, Any]:
        """[P] Plan: Lyapunov Kararlılık Teoremine Göre Otonom Müdahale Seçimi"""
        if analyze_out["status"] != "ok":
            return analyze_out
        
        if analyze_out.get("is_anomalous"):
            v_dot = analyze_out["v_dot"]
            m_dist = analyze_out["mahalanobis_dist"]
            
            # Deterministik Savunma Matrisi (Lyapunov Kararlılığına Dayalı)
            # Eğer enerji türevi çok hızlı artıyorsa (Asimptotik kararsızlık) çok agresif müdahale et.
            if v_dot > 10.0 and m_dist > self.mahalanobis_threshold * 1.5:
                action = "EMERGENCY_SYSTEM_HALT"
                reason = f"Kritik Kararsızlık (V_dot={v_dot:.2f})"
            elif v_dot > 0:
                action = "ISOLATE_SUBSYSTEM"
                reason = "Dengeden Uzaklaşma Eğilimi"
            else:
                # V_dot negatifse, sistem zaten kendi kendini dengeliyor demektir (Asimptotik Kararlı). Sadece izle.
                action = "MONITOR_ONLY"
                reason = "Asimptotik Kararlı İyileşme Fazı"
                
            logging.warning(f"[PLAN] 🛡️ Savunma Vektörü Hesaplandı: {action} | Gerekçe: {reason}")
            return {"status": "ok", "action": action}
        
        return {"status": "ok", "action": "NONE"}

    async def execute(self, plan_out: Dict[str, Any]) -> None:
        """[E] İcra: Sıfır gecikmeli fiziksel komutu aktüatörlere (valf, şalter) ilet."""
        if plan_out.get("status") == "error":
            logging.error("[EXECUTE] Döngü veri zehirlenmesi nedeniyle iptal edildi.")
            return
            
        action = plan_out.get("action", "NONE")
        if action != "NONE":
            logging.critical(f"[EXECUTE] ⚡ OTONOM MÜDAHALE (KILL-SWITCH) DEVREDE: {action}")
        else:
            logging.info("[EXECUTE] Sistem stabil, devriye devam ediyor.")

    async def run_cycle(self, raw_payload: str):
        """Asenkron Otonom Döngüyü Tetikler"""
        m_out = await self.monitor(raw_payload)
        a_out = await self.analyze(m_out)
        p_out = await self.plan(a_out)
        await self.execute(p_out)

async def test_mapek():
    loop = AutonomicMapekLoop()
    
    print("\n🌪️ MAPE-K DÖNGÜSÜ: NORMAL VERİ TESTİ")
    await loop.run_cycle('{"temperature": 24.5, "vibration": 0.01}')
    
    print("\n🌪️ MAPE-K DÖNGÜSÜ: ANOMALİ (SİBER SALDIRI) TESTİ")
    await loop.run_cycle('{"temperature": 45.2, "vibration": 1.1}')
    
    print("\n🌪️ MAPE-K DÖNGÜSÜ: ZEHİRLİ VERİ (MALFORMED JSON) TESTİ")
    await loop.run_cycle('{"temperature": "NaN", INVALID_JSON}')

if __name__ == "__main__":
    asyncio.run(test_mapek())
