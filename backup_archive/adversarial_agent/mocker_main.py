import json
import time
import random
import math
import paho.mqtt.client as mqtt
from datetime import datetime

# Configuration
BROKER = "127.0.0.1"
PORT = 1883
TOPIC_PREFIX = "facility/sensors/"

# IFC Zones
ZONES = ["Level_1", "Level_2", "Level_3", "Basement", "Roof"]
NODE_IDS = [f"SPACE_{i:03d}" for i in range(20)]

class ScenarioManager:
    def __init__(self, mqtt_client):
        self.client = mqtt_client
        self.start_time = time.time()
        
        # Baselines
        self.baselines = {
            node: {
                "temperature": random.uniform(20.0, 24.0),
                "humidity": random.uniform(40.0, 50.0),
                "CO2": random.uniform(400.0, 500.0),
                "energy_consumption": random.uniform(2.0, 5.0),
                "vibration": random.uniform(0.01, 0.05),
                "pressure": random.uniform(101.0, 101.5),
            } for node in NODE_IDS
        }
        
        # Scenario States
        self.active_scenario = None
        self.scenario_start = 0

    def get_base_reading(self, node):
        t = time.time() - self.start_time
        base = self.baselines[node]
        return {
            "node_id": node,
            "temperature": base["temperature"] + math.sin(t * 0.1) * 0.5 + random.gauss(0, 0.1),
            "humidity": base["humidity"] + math.cos(t * 0.05) * 1.0 + random.gauss(0, 0.5),
            "CO2": base["CO2"] + random.gauss(0, 5.0),
            "energy_consumption": base["energy_consumption"] + random.gauss(0, 0.1),
            "vibration": base["vibration"] + random.gauss(0, 0.005),
            "pressure": base["pressure"] + random.gauss(0, 0.01)
        }

    def trigger_scenario(self, scenario_name):
        self.active_scenario = scenario_name
        self.scenario_start = time.time()
        print(f"\n[ADVERSARIAL_SIMULATOR GENESIS] 🚨 TRIGGERING SCENARIO: {scenario_name}")
        
        # Publish Ground Truth for Validation Dashboard
        payload = {
            "timestamp": datetime.now().isoformat(),
            "scenario": scenario_name,
            "status": "triggered"
        }
        self.client.publish("facility/ground_truth", json.dumps(payload), qos=1)

    def apply_scenario(self, node, reading):
        if not self.active_scenario:
            return reading

        elapsed = time.time() - self.scenario_start

        if self.active_scenario == "Data Poisoning":
            # Scenario A: Corrupt massive data into SPACE_005
            if node == "SPACE_005":
                reading["temperature"] += random.uniform(-10, 10)
                reading["CO2"] = random.uniform(1000, 5000)
                
        elif self.active_scenario == "Thermal Runaway":
            # Scenario B: Exponential temp increase in SPACE_008
            if node == "SPACE_008":
                reading["temperature"] += 1.0 * math.exp(elapsed * 0.1)
                
        elif self.active_scenario == "Sensor Drift":
            # Scenario C: Linear drift over time in SPACE_012
            if node == "SPACE_012":
                reading["humidity"] += elapsed * 0.1
                reading["CO2"] += elapsed * 2.0
                
        elif self.active_scenario == "HVAC Sabotage":
            # Scenario D: Extreme pressure drop and temp rise in Level_1
            level_1_nodes = ["SPACE_000", "SPACE_001", "SPACE_011", "SPACE_017"]
            if node in level_1_nodes:
                reading["pressure"] -= elapsed * 0.5
                reading["temperature"] += elapsed * 0.2
                
        elif self.active_scenario == "Compound Failure":
            # Scenario E: Multiple overlapping failures across zones
            if node in ["SPACE_003", "SPACE_014", "SPACE_019"]:
                reading["vibration"] += 0.5 * elapsed
                reading["energy_consumption"] += math.exp(elapsed * 0.05)
                reading["CO2"] += 50 * elapsed

        return reading

    def step(self):
        for node in NODE_IDS:
            reading = self.get_base_reading(node)
            reading = self.apply_scenario(node, reading)
            
            topic = f"{TOPIC_PREFIX}{node}"
            self.client.publish(topic, json.dumps(reading), qos=0)
            
        print(f"[{datetime.now().strftime('%H:%M:%S')}] Published batch of {len(NODE_IDS)} readings.", end="\r")

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("[ADVERSARIAL_SIMULATOR GENESIS] Connected to MQTT Broker.")
    else:
        print(f"[ADVERSARIAL_SIMULATOR GENESIS] Failed to connect, return code {rc}")

if __name__ == "__main__":
    print("="*60)
    print("  RED TEAM: ADVERSARIAL_SIMULATOR GENESIS ENGINE (Adversarial Simulator)")
    print("="*60)
    
    client = mqtt.Client(client_id="RedTeam_AdversarialSimulator")
    client.on_connect = on_connect
    
    try:
        client.connect(BROKER, PORT, 60)
        client.loop_start()
    except Exception as e:
        print(f"Error connecting to MQTT broker: {e}")
        print("Please ensure an MQTT broker (like Mosquitto) is running on 127.0.0.1:1883")
        exit(1)

    manager = ScenarioManager(client)
    
    scenarios = ["Data Poisoning", "Thermal Runaway", "Sensor Drift", "HVAC Sabotage", "Compound Failure"]
    
    try:
        while True:
            # Trigger a random scenario immediately
            scenario = random.choice(scenarios)
            manager.trigger_scenario(scenario)
            
            # Let scenario run for 30 seconds
            for _ in range(30):
                manager.step()
                time.sleep(1.0)
                
            # Reset scenario
            manager.active_scenario = None
            print("\n[ADVERSARIAL_SIMULATOR GENESIS] 🔄 SCENARIO RESET. Cooling down for 15s...")
            
            # Rest for 15 seconds (Total cycle = 45s)
            for _ in range(15):
                manager.step()
                time.sleep(1.0)
                
    except KeyboardInterrupt:
        print("\n[ADVERSARIAL_SIMULATOR GENESIS] Shutting down.")
        client.loop_stop()
        client.disconnect()
