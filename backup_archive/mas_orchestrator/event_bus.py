import asyncio
import json
import logging
from typing import Callable, Dict, Any

logging.basicConfig(level=logging.INFO, format='%(asctime)s - [LITE_BUS] - %(message)s')

class AsyncEventHorizonLite:
    """
    DIET EVENT HORIZON (Edge Mode):
    Redis veya RabbitMQ gibi harici sunucular gerektirmez. 
    Saf Python 'asyncio.Queue' kullanarak 8 GB RAM limitine saygı duyar.
    """
    def __init__(self):
        self._queue = asyncio.Queue()
        self._dlq = asyncio.Queue()

    async def publish(self, channel: str, payload: Dict[str, Any]):
        """Olayı RAM'deki kuyruğa yazar."""
        await self._queue.put({"channel": channel, "data": json.dumps(payload)})
        # RAM şişmesini engellemek için kuyruk boyutu kontrolü
        if self._queue.qsize() > 1000:
            logging.warning("Kuyruk şişiyor! Eski olaylar atılıyor (RAM Koruması).")
            await self._queue.get() 

    async def consume(self, channel: str, handler: Callable):
        """Asenkron Tüketici Döngüsü"""
        logging.info(f"🌌 {channel} dinleniyor (Sıfır RAM Tüketimi)...")
        while True:
            msg = await self._queue.get()
            if msg["channel"] == channel:
                try:
                    payload = json.loads(msg["data"])
                    await handler(payload)
                except Exception as e:
                    await self._dlq.put({"raw": msg["data"], "error": str(e)})
                    logging.error(f"☠️ Zehirli mesaj tespit edildi: {e}. DLQ'ya alındı.")

# Test
async def main():
    bus = AsyncEventHorizonLite()
    async def lite_handler(data):
        logging.info(f"✅ İşlendi: {data}")
    
    asyncio.create_task(bus.consume("sensors", lite_handler))
    await bus.publish("sensors", {"temp": 22.5})
    await bus.publish("sensors", "BOZUK_VERI")
    await asyncio.sleep(0.5)

if __name__ == "__main__":
    asyncio.run(main())
