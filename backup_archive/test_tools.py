import sys
import os

# Sistemin ana dizinini yola ekleyelim ki defender_agent'i bulabilsin
sys.path.insert(0, os.path.abspath('.'))

from kavram.defender.tools import GetEkgTool, GetMrTool, get_anomaly_scores

print("--- INFERENCE_ENGINE Tool/Ajan Yetenekleri Testi Başlıyor ---")

# 1. GetEkgTool Testi
try:
    ekg_tool = GetEkgTool()
    ekg_result = ekg_tool._run(node_id="SPACE_000")
    print(f"✅ GetEkgTool (Sensör Geçmişi): BAŞARILI! ({len(ekg_result)} byte JSON verisi döndü)")
except Exception as e:
    print(f"❌ GetEkgTool HATASI: {e}")

# 2. GetMrTool Testi
try:
    mr_tool = GetMrTool()
    mr_result = mr_tool._run(node_id="SPACE_000")
    print(f"✅ GetMrTool (Mekansal Harita): BAŞARILI! ({len(mr_result)} byte JSON verisi döndü)")
except Exception as e:
    print(f"❌ GetMrTool HATASI: {e}")

# 3. Anomaly Scores Testi
try:
    scores = get_anomaly_scores(top_n=3)
    print(f"✅ Anomaly Scores (Skor Getirme): BAŞARILI! (Top {len(scores)} mekan getirildi)")
except Exception as e:
    print(f"❌ Anomaly Scores HATASI: {e}")

print("--- Test Tamamlandı ---")
