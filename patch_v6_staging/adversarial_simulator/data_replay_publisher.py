import csv
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

# Add project root to path
ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

from kavram.core.config import mas_cfg

try:
    import paho.mqtt.client as mqtt
    MQTT_AVAILABLE = True
except ImportError:
    MQTT_AVAILABLE = False
    print("[REPLAY_PUBLISHER] paho-mqtt not installed — cannot run publisher")

def safe_float(val, default=0.0):
    if val is None:
        return default
    val_str = str(val).strip()
    if not val_str or val_str.lower() == "none":
        return default
    try:
        return float(val_str)
    except ValueError:
        return default

def run_replay_publisher(csv_path: str = None, interval_sec: float = 0.5, loop: bool = True):
    if not MQTT_AVAILABLE:
        return
        
    outputs_dir = ROOT / "outputs"
    mapping_path = outputs_dir / "asset_mapping.json"
    
    if not mapping_path.exists():
        print(f"[REPLAY_PUBLISHER] Error: asset_mapping.json not found at {mapping_path}")
        return
        
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
        
    # Map dataset_sensor_id to mqtt_topic
    sensor_to_topic = {item["dataset_sensor_id"]: item["mqtt_topic"] for item in mapping}
    # Track guid mapping for space/floor metadata if available
    sensor_to_guid = {item["dataset_sensor_id"]: item["ifc_space_guid"] for item in mapping}
    
    # Resolve CSV Path
    if csv_path is None:
        from kavram.core.config import mas_cfg
        cfg_telemetry = mas_cfg.acps_v5.active_telemetry.strip()
        telemetry_dir = ROOT / "inputs" / "telemetry"
        
        if cfg_telemetry:
            candidate = telemetry_dir / cfg_telemetry
            if candidate.exists():
                csv_path = str(candidate)
                
        if csv_path is None and mas_cfg.acps_v5.active_ifc.strip():
            # Heuristic match with active IFC prefix
            prefix = Path(mas_cfg.acps_v5.active_ifc).stem
            for suffix in [".csv", "_telemetry.csv", "_feed.csv"]:
                c = telemetry_dir / f"{prefix}{suffix}"
                if c.exists():
                    csv_path = str(c)
                    break
                    
        if csv_path is None:
            # Fallback: take first CSV in inputs/telemetry/
            csv_files = list(telemetry_dir.glob("*.csv"))
            if csv_files:
                csv_path = str(csv_files[0])
                
        if csv_path is None:
            # Try legacy outputs directory
            candidates = [
                outputs_dir / "powerbi_feed.csv",
                outputs_dir / "ACPS_2.1.1._Results.csv"
            ]
            for c in candidates:
                if c.exists():
                    csv_path = str(c)
                    break
                    
    if csv_path is None or not Path(csv_path).exists():
        print(f"[REPLAY_PUBLISHER] Telemetry CSV not found. Generating a mock dataset for playback...")
        csv_path = str(outputs_dir / "mock_replay_dataset.csv")
        generate_mock_dataset(csv_path, list(sensor_to_topic.keys()))
        
    print(f"[REPLAY_PUBLISHER] Replaying telemetry from: {csv_path}")
    print(f"[REPLAY_PUBLISHER] interval: {interval_sec}s | loop: {loop}")
    
    # MQTT client connection
    client = mqtt.Client(client_id="ACPS_V5_Data_Replay_Publisher")
    try:
        client.connect(mas_cfg.mocker.mqtt_broker, mas_cfg.mocker.mqtt_port, 60)
        client.loop_start()
        print(f"[REPLAY_PUBLISHER] Connected to MQTT broker at {mas_cfg.mocker.mqtt_broker}:{mas_cfg.mocker.mqtt_port}")
    except Exception as e:
        print(f"[REPLAY_PUBLISHER] Failed to connect to MQTT broker: {e}")
        return
        
    try:
        while True:
            with open(csv_path, "r", encoding="utf-8", errors="ignore") as f:
                reader = csv.DictReader(f)
                row_count = 0
                for row in reader:
                    timestamp = datetime.now().isoformat()
                    
                    if "Affected_Nodes" in row:
                        # Schema A: Row-based
                        node_id = row["Affected_Nodes"]
                        if node_id in sensor_to_topic:
                            topic = sensor_to_topic[node_id]
                            # Extract or construct channels
                            payload = {
                                "timestamp": timestamp,
                                "space_name": node_id,
                                "floor": "Floor_0",
                                "temperature": safe_float(row.get("temperature"), 22.0),
                                "humidity": safe_float(row.get("humidity"), 45.0),
                                "CO2": safe_float(row.get("CO2"), 400.0),
                                "energy_consumption": safe_float(row.get("energy_consumption"), 1.2),
                                "occupancy": safe_float(row.get("occupancy"), 1.0),
                                "air_quality_index": safe_float(row.get("air_quality_index"), 50.0),
                                "vibration": safe_float(row.get("vibration"), 0.05),
                                "pressure": safe_float(row.get("pressure"), 101.3),
                                "anomaly_score": safe_float(row.get("anomaly_score"), 0.0)
                            }
                            
                            pub_topic = topic
                            if "/sim/" not in pub_topic:
                                pub_topic = pub_topic.replace("facility/sensors/", "facility/sim/sensors/")
                                
                            client.publish(pub_topic, json.dumps(payload), qos=0)
                            row_count += 1
                    else:
                        # Schema B: Columnar-based (SWaT/TEP style)
                        for sensor_id, topic in sensor_to_topic.items():
                            if sensor_id in row:
                                val = safe_float(row.get(sensor_id))
                                payload = {
                                    "timestamp": timestamp,
                                    "space_name": sensor_id,
                                    "floor": "Floor_0",
                                    "temperature": val,
                                    "humidity": 45.0,
                                    "CO2": 400.0,
                                    "energy_consumption": 1.2,
                                    "occupancy": 1.0,
                                    "air_quality_index": 50.0,
                                    "vibration": 0.05,
                                    "pressure": 101.3,
                                    "anomaly_score": 0.0
                                }
                                pub_topic = topic
                                if "/sim/" not in pub_topic:
                                    pub_topic = pub_topic.replace("facility/sensors/", "facility/sim/sensors/")
                                client.publish(pub_topic, json.dumps(payload), qos=0)
                                row_count += 1
                                
                    time.sleep(interval_sec)
                    
                print(f"[REPLAY_PUBLISHER] Replayed cycle complete. Published {row_count} sensor updates.")
                if not loop:
                    break
    except KeyboardInterrupt:
        print("[REPLAY_PUBLISHER] Replay publisher stopped by user.")
    finally:
        client.loop_stop()
        client.disconnect()

def generate_mock_dataset(csv_path: str, sensor_list: list):
    """Generate a simple mock CSV dataset for fallback replay."""
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # Header: columns are timestamps + sensor_ids
        writer.writerow(["Timestamp"] + sensor_list)
        # 50 rows of mock readings
        for r in range(50):
            row = [datetime.now().isoformat()]
            for s in sensor_list:
                # Add mock values with some anomalies at the end
                if r > 40:
                    val = 22.0 + (r * 0.5) # rising temperature anomaly
                else:
                    val = 22.0 + (r * 0.01) # nominal
                row.append(f"{val:.2f}")
            writer.writerow(row)
    print(f"[REPLAY_PUBLISHER] Mock dataset generated at {csv_path}")

if __name__ == "__main__":
    run_replay_publisher()
