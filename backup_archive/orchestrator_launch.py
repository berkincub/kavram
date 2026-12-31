import asyncio
import json
import logging
import threading

# MasOrchestrator Organları
from kavram.orchestrator.orchestrator_mitigator import PredictiveZeroLatencyMitigator
from kavram.orchestrator.event_bus import AsyncEventHorizonLite
from kavram.orchestrator.akashic_memory import AkashicRecordsLite
from kavram.orchestrator.swarm import build_neural_swarm

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [MAS_ORCHESTRATOR_CORE] - %(message)s')

class MasOrchestratorCore:
    """
    BÜYÜK UYANIŞ (THE GREAT ASCENSION):
    4 ayrı MasOrchestrator organını birleştiren ve tesisin MQTT ağına "Gölge Modunda" (Shadow Mode)
    bağlanan merkezi korteks.
    """
    def __init__(self):
        self.mitigator = PredictiveZeroLatencyMitigator(window_size=10, preemption_threshold=0.85)
        self.event_bus = AsyncEventHorizonLite()
        self.akashic = AkashicRecordsLite()
        self.swarm = build_neural_swarm()
        self.mqtt_client = None
        self.loop = None

    def _mqtt_on_message(self, client, userdata, msg):
        """Tesisten gelen anlık MQTT verisi (Omurilik Refleksi)"""
        try:
            payload = json.loads(msg.payload.decode())
            node_id = msg.topic.split("/")[-1]
            payload["node_id"] = node_id

            # 1. ORGAN: PRECOG MITIGATOR (Sıfır Gecikmeli Gelecek Tahmini)
            # AdversarialSimulator'dan gelen anomaly_score veya vibration'ı baz alıyoruz
            z_score = payload.get("anomaly_score", payload.get("vibration", 0.0))
            self.mitigator.feed_sensor_data(node_id, float(z_score))
            
            # 2. ORGAN: EVENT HORIZON (Asenkron Kuantum Kuyruğu)
            # Senkron fonksiyondan asenkron Event-Bus'a veri fırlat (Non-Blocking)
            if self.loop:
                asyncio.run_coroutine_threadsafe(
                    self.event_bus.publish("sensors", payload),
                    self.loop
                )

        except Exception as e:
            logging.error(f"MQTT Veri Bozulması: {e}")

    async def _swarm_handler(self, payload):
        """3. VE 4. ORGAN: Ajan Sürüsü ve Akashic Hafıza (Gelen her veriyi analiz eder)"""
        node_id = payload.get("node_id", "UNKNOWN")
        
        initial_state = {
            "event_id": f"EVT_{node_id}",
            "node_id": node_id,
            "raw_payload": json.dumps(payload),
            "errors": []
        }
        
        # Sürüyü bu veri için tetikle
        config = {"configurable": {"thread_id": f"THREAD_{node_id}"}}
        async for event in self.swarm.astream(initial_state, config=config):
            pass # Ajanlar zaten kendi içlerinde log basıyor

    async def start(self):
        self.loop = asyncio.get_running_loop()
        logging.info("🔴 PROTOKOL MAS_ORCHESTRATOR: BÜYÜK UYANIŞ BAŞLIYOR 🔴")
        
        # Event Bus Tüketicisini arka planda başlat
        asyncio.create_task(self.event_bus.consume("sensors", self._swarm_handler))
        
        # Tesis Sensör Ağına (MQTT) Bağlan
        if MQTT_AVAILABLE:
            self.mqtt_client = mqtt.Client(client_id="MasOrchestrator_Core")
            self.mqtt_client.on_message = self._mqtt_on_message
            try:
                self.mqtt_client.connect("127.0.0.1", 1883, 60)
                self.mqtt_client.subscribe("facility/sensors/#")
                self.mqtt_client.loop_start()
                logging.info("📡 MasOrchestrator tesisin MQTT paneline GÖLGE MODUNDA kilitlendi. Veri akışı bekleniyor...")
            except Exception as e:
                logging.warning(f"MQTT broker (AdversarialSimulator) bulunamadı. Lütfen AdversarialSimulator'ı başlatın: {e}")
        else:
            logging.error("paho-mqtt yüklü değil! Gerçek tesise bağlanılamaz.")

        # Sistemi ayakta tutan sonsuz döngü
        while True:
            await asyncio.sleep(1)

if __name__ == "__main__":
    core = MasOrchestratorCore()
    asyncio.run(core.start())
