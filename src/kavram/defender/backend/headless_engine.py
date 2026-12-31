import sys
import time
from pathlib import Path
import logging

ROOT = Path(__file__).parent.parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kavram.defender.backend.threads import (
    SensorMonitorThread,
    MQTTBridgeThread,
    MaintenanceWatchdog,
    AIEngineThread
)
from kavram.defender.backend.db import initialize_schema

logging.basicConfig(level=logging.INFO, format="[HEADLESS ENGINE] %(message)s")
logger = logging.getLogger(__name__)

def run_headless_engine(stop_event=None):
    """
    Initializes the database and runs the core background threads 
    (Sensors, MQTT, Watchdog, AI Engine) without any GUI.
    """
    logger.info("Initializing schema...")
    initialize_schema()

    logger.info("Starting background threads...")
    sensor_thread = SensorMonitorThread(interval=2.0)
    mqtt_thread = MQTTBridgeThread()
    watchdog_thread = MaintenanceWatchdog(interval=30.0)
    ai_engine_thread = AIEngineThread()

    sensor_thread.start()
    mqtt_thread.start()
    watchdog_thread.start()
    ai_engine_thread.start()

    logger.info("Headless Engine is now active and generating telemetry.")

    try:
        while True:
            if stop_event and stop_event.is_set():
                break
            time.sleep(1)
    except KeyboardInterrupt:
        logger.info("Interrupt received.")
    finally:
        logger.info("Shutting down background threads...")
        sensor_thread.stop()
        mqtt_thread.stop()
        watchdog_thread.stop()
        ai_engine_thread.stop()
        logger.info("Headless Engine terminated.")

if __name__ == "__main__":
    run_headless_engine()
