import json
import time
import paho.mqtt.client as mqtt
from datetime import datetime

BROKER = "127.0.0.1"
PORT = 1883
TOPICS = [("facility/ground_truth", 0), ("facility/detection", 0)]

state = {
    "current_scenario": None,
    "scenario_start_time": None,
    "total_scenarios": 0,
    "true_positives": 0,
    "false_positives": 0,
    "missed": 0,
    "reaction_times": []
}

def on_connect(client, userdata, flags, rc):
    if rc == 0:
        print("[THE RING] Connected to MQTT Broker. Monitoring the battle...")
        client.subscribe(TOPICS)
    else:
        print(f"[THE RING] Failed to connect, return code {rc}")

def on_message(client, userdata, msg):
    try:
        payload = json.loads(msg.payload.decode())
    except json.JSONDecodeError:
        return

    topic = msg.topic
    
    if topic == "facility/ground_truth":
        scenario = payload.get("scenario")
        print(f"\n[GROUND TRUTH] AdversarialSimulator initiated scenario: {scenario}")
        state["current_scenario"] = scenario
        state["scenario_start_time"] = time.time()
        state["total_scenarios"] += 1
        
    elif topic == "facility/detection":
        node_id = payload.get("node_id")
        score = payload.get("score")
        severity = payload.get("severity")
        
        # Check reaction
        if state["current_scenario"]:
            reaction_time = time.time() - state["scenario_start_time"]
            print(f"[DETECTION] InferenceEngine triggered {severity} alert for {node_id} (Score: {score:.3f})")
            print(f"[METRIC] Reaction Time: {reaction_time:.2f}s")
            
            state["reaction_times"].append(reaction_time)
            state["true_positives"] += 1
            state["current_scenario"] = None # Reset state after detection
        else:
            print(f"[FALSE ALARM] InferenceEngine triggered {severity} alert for {node_id} (Score: {score:.3f}) with NO active scenario!")
            state["false_positives"] += 1

def display_metrics():
    print("\n" + "="*40)
    print("  THE RING - BATTLE METRICS")
    print("="*40)
    print(f"Total Scenarios Triggered: {state['total_scenarios']}")
    print(f"True Positives (Detected): {state['true_positives']}")
    print(f"False Positives (FAR):     {state['false_positives']}")
    
    tpr = (state['true_positives'] / state['total_scenarios'] * 100) if state['total_scenarios'] > 0 else 0.0
    print(f"True Positive Rate (TPR):  {tpr:.1f}%")
    
    avg_reaction = sum(state['reaction_times']) / len(state['reaction_times']) if state['reaction_times'] else 0.0
    print(f"Avg Reaction Time:         {avg_reaction:.2f}s")
    print("="*40 + "\n")

if __name__ == "__main__":
    print("="*60)
    print("  VALIDATION DASHBOARD: THE RING")
    print("  Monitoring interactions between InferenceEngine & The AdversarialSimulator...")
    print("="*60)
    
    client = mqtt.Client(client_id="TheRing_Validator")
    client.on_connect = on_connect
    client.on_message = on_message
    
    try:
        client.connect(BROKER, PORT, 60)
        client.loop_start()
    except Exception as e:
        print(f"Error connecting to MQTT broker: {e}")
        exit(1)

    try:
        while True:
            time.sleep(10)
            display_metrics()
    except KeyboardInterrupt:
        print("\n[THE RING] Shutting down.")
        client.loop_stop()
        client.disconnect()
