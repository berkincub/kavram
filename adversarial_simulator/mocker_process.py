"""
mocker/mocker_process.py — ADVERSARIAL_SIMULATOR: The Storyteller (Process Entry Point)
=========================================================================
ADVERSARIAL_SIMULATOR is a separate CPU process that generates STPA-based adversarial
sensor sequences and broadcasts them over MQTT.

It replaces the legacy random.choice() approach with formally-defined
Unsafe Control Actions from the STPA UCA library. Each scenario is a
logically-sequenced physical failure story.

Run standalone:
    python -m adversarial_simulator.mocker_process

Or spawned by mas_launch.py as a subprocess.
"""
from __future__ import annotations

import json
import math
import multiprocessing
import random
import signal
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from adversarial_simulator.stpa_engine import (
    UCA_LIBRARY, UnsafeControlAction, ScenarioArc, get_uca_for_scenario
)
from adversarial_simulator.causal_sequencer import build_deltas_for_uca, compute_counterfactual, get_phase
from shared.config_mas import mas_cfg, SESSION_OUTPUTS_DIR
from shared.ipc_protocol import STPAScenarioSignal

cfg = mas_cfg.mocker

# ── Node / Zone setup ─────────────────────────────────────────────────────────
NODE_IDS  = [f"SPACE_{i:03d}" for i in range(cfg.node_count)]
ZONE_MAP  = {nid: cfg.zones[i % len(cfg.zones)] for i, nid in enumerate(NODE_IDS)}

UCA_NODE_AFFINITIES: Dict[str, List[str]] = {
    "UCA-001": ["SPACE_008", "SPACE_009"],
    "UCA-002": ["SPACE_001", "SPACE_002"],
    "UCA-003": ["SPACE_011", "SPACE_010", "SPACE_017"],
    "UCA-004": ["SPACE_014", "SPACE_015"],
    "UCA-005": ["SPACE_000", "SPACE_001"],
    "UCA-006": ["SPACE_003", "SPACE_014", "SPACE_019"],
}


class StorytellerEngine:
    """
    Orchestrates STPA-based adversarial story arcs.
    Replaces the old random ScenarioManager with causal intelligence.
    """

    def __init__(self, mqtt_client):
        self.client      = mqtt_client
        self.start_time  = time.time()
        self.baselines   = self._init_baselines()
        self.active_arc: Optional[ScenarioArc] = None
        self._arc_history: List[str] = []
        self.attack_cooldown = 0
        self.active_attack_payloads = {}

    def _init_baselines(self) -> Dict[str, Dict]:
        rng = random.Random(42)
        return {
            node: {
                "temperature":        rng.uniform(20.0, 24.0),
                "humidity":           rng.uniform(40.0, 50.0),
                "CO2":                rng.uniform(400.0, 500.0),
                "energy_consumption": rng.uniform(2.0, 5.0),
                "vibration":          rng.uniform(0.01, 0.05),
                "pressure":           rng.uniform(101.0, 101.5),
                "air_quality_index":  rng.uniform(60.0, 80.0),
                "occupancy":          rng.randint(0, 20),
                "anomaly_score":      0.02,
                "is_anomaly":         0,
            }
            for node in NODE_IDS
        }

    def _base_reading(self, node: str) -> Dict:
        t    = time.time() - self.start_time
        base = self.baselines[node]
        return {
            "node_id":            node,
            "temperature":        base["temperature"] + math.sin(t * 0.1) * 0.5 + random.gauss(0, 0.1),
            "humidity":           base["humidity"] + math.cos(t * 0.05) + random.gauss(0, 0.5),
            "CO2":                base["CO2"] + random.gauss(0, 5.0),
            "energy_consumption": max(0.1, base["energy_consumption"] + random.gauss(0, 0.1)),
            "vibration":          max(0, base["vibration"] + abs(random.gauss(0, 0.005))),
            "pressure":           base["pressure"] + random.gauss(0, 0.01),
            "air_quality_index":  min(100, max(0, base["air_quality_index"] + random.gauss(0, 1))),
            "occupancy":          max(0, base["occupancy"] + random.randint(-1, 1)),
            "anomaly_score":      0.02 + abs(random.gauss(0, 0.01)),
            "is_anomaly":         0,
            "timestamp":          datetime.now().isoformat(),
            "zone":               ZONE_MAP.get(node, "Unknown"),
        }

    def _apply_uca_to_reading(self, node: str, reading: Dict, arc: ScenarioArc) -> Dict:
        """Apply STPA-derived sensor perturbations based on Pearl intervention."""
        target_nodes = arc.target_nodes
        if node not in target_nodes:
            return reading

        deltas = build_deltas_for_uca(arc.uca, arc.elapsed)
        for channel, delta in deltas.items():
            if channel in reading:
                reading[channel] = reading[channel] + (delta * getattr(arc, 'severity_multiplier', 1.0))

        # Compute anomaly score proportional to phase severity
        phase_multipliers = {"BUILDUP": 0.4, "PEAK": 0.9, "DECAY": 0.6, "RESOLVED": 0.1}
        base_score = phase_multipliers.get(arc.phase, 0.1)
        reading["anomaly_score"] = min(1.0, base_score + abs(random.gauss(0, 0.05)))
        reading["is_anomaly"] = 1 if reading["anomaly_score"] > 0.40 else 0
        reading["active_uca"] = arc.uca.uca_id
        reading["scenario_id"] = arc.scenario_id
        reading["phase"] = arc.phase
        return reading

    def inject_fdia(self, sensor_data: Dict, attack_type="MAXIMUM_PRESSURE") -> Dict:
        """
        Siber saldırı veya kritik donanım arızası simülasyonu.
        Değerler, Inference Engine'in heuristic Z-Skoru (mu, sigma) limitlerini kasıtlı olarak patlatacak şekilde ayarlanmıştır.
        """
        import random
        if attack_type == "MAXIMUM_PRESSURE":
            # Heuristic sınır: (22.0, 2.0). 35.0 derece Z-skorunu fırlatır.
            sensor_data['temperature'] = random.uniform(35.0, 45.0)
            # Heuristic sınır: (450.0, 50.0). 2000 ppm kritik seviyedir.
            sensor_data['CO2'] = random.uniform(1500.0, 2500.0)
            sensor_data['air_quality_index'] = random.uniform(150.0, 300.0) # Çok tehlikeli
        elif attack_type == "STRUCTURAL_STRESS":
            # Heuristic sınır: (0.03, 0.02).
            sensor_data['vibration'] = random.uniform(0.15, 0.30) # Deprem/Yıkım seviyesi
        elif attack_type == "HVAC_FAILURE":
            sensor_data['humidity'] = random.uniform(85.0, 95.0)
            sensor_data['energy_consumption'] = random.uniform(8.0, 15.0) # Nominal: 3.5
        # Simüle edilmiş (kötücül) verinin anomali skorunu manuel manipüle et
        # (Eğer mock veride bu alan doğrudan kullanılıyorsa)
        sensor_data['anomaly_score'] = random.uniform(0.85, 0.99)
        return sensor_data

    def execute_attack_scenario(self, active_nodes: List[str], scenario="CONVERGENT_FIRE") -> Dict[str, Dict]:
        """
        Inference Engine'in GCN matrisini kandırmak için çoklu düğüm saldırısı.
        """
        attack_payloads = {}
        if scenario == "CONVERGENT_FIRE":
            # Rastgele 3-4 düğüm seç (gerçek IFC komşuları olması tercih edilir)
            import random
            target_nodes = random.sample(active_nodes, k=min(4, len(active_nodes)))
            for node_id in target_nodes:
                # Her hedef düğüme agressif değerler bas
                base_data = self._base_reading(node_id)
                attack_payloads[node_id] = self.inject_fdia(base_data, "MAXIMUM_PRESSURE")
        return attack_payloads

    def trigger_scenario(self, uca: UnsafeControlAction, override_target_node: str = None, severity_multiplier: float = 1.0) -> ScenarioArc:
        """Initiate a new causal story arc from a UCA definition."""
        scenario_id = f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uca.uca_id}"
        
        if override_target_node:
            target_nodes = [override_target_node]
        else:
            # Dynamically map UCA affinities to the active node list across all 10 scenarios
            ref_map = {
                "UCA-001": [8, 9],          # Server Room & Corridor (Thermal)
                "UCA-002": [1, 2],          # ICU & Ward (CO2 Asphyxiation)
                "UCA-003": [11, 10, 17],    # Hydronic Loop & Mechanical (Pressure Loss)
                "UCA-004": [14, 15],        # HVAC Plant & Exhaust (Toxic Gas)
                "UCA-005": [0, 5],          # Electrical Substation & Switchgear (Power Surge)
                "UCA-006": [3, 14, 19],     # Pump Room & AHU Fan (Vibration Anomaly)
                "UCA-007": [8, 1, 9],       # Server Room fan-out (Divergent Spread)
                "UCA-008": [10, 11, 14],    # Mechanical convergence (Convergent Pressure)
                "UCA-009": [14, 15, 19],    # HVAC cyclic loop (Feedback Cycle)
                "UCA-010": [1, 11],         # Multi-hop bypass (Skip-Hop Channel)
            }
            indices = ref_map.get(uca.uca_id, [random.randint(1, min(19, len(NODE_IDS)-1))])
            target_nodes = [NODE_IDS[idx % len(NODE_IDS)] for idx in indices]

        arc = ScenarioArc(
            scenario_id=scenario_id,
            uca=uca,
            target_nodes=target_nodes,
            start_time=time.time(),
            duration_sec=cfg.scenario_duration,
        )
        arc.severity_multiplier = severity_multiplier
        self.active_arc = arc
        self._arc_history.append(scenario_id)

        print(f"\n[ADVERSARIAL_SIMULATOR] {'='*50}")
        print(f"[ADVERSARIAL_SIMULATOR] HIKAYE DONGUSU BASLATILDI: {uca.uca_id}")
        print(f"[ADVERSARIAL_SIMULATOR] Kontrolor: {uca.controller} | Aksiyon: {uca.action}")
        print(f"[ADVERSARIAL_SIMULATOR] Tehlike Sinifi: {uca.hazard_class}")
        print(f"[ADVERSARIAL_SIMULATOR] Hedefler: {target_nodes}")
        print(f"[ADVERSARIAL_SIMULATOR] Nedensellik Formulu: {uca.do_calc_formula}")
        print(f"[ADVERSARIAL_SIMULATOR] {'='*50}\n")

        # Publish STPA ground truth signal
        signal_payload = {
            "scenario_id":   scenario_id,
            "uca_id":        uca.uca_id,
            "controller":    uca.controller,
            "hazard_class":  uca.hazard_class,
            "target_nodes":  target_nodes,
            "story_arc":     uca.causal_story[:300],
            "do_calc":       uca.do_calc_formula,
            "timestamp":     datetime.now().isoformat(),
        }
        self.client.publish("facility/ground_truth", json.dumps(signal_payload), qos=1)
        self.client.publish("facility/stpa_signal",  json.dumps(signal_payload), qos=1)
        return arc

    def step(self) -> None:
        """One publish cycle — update arc phase and emit sensor batch."""
        if self.active_arc:
            self.active_arc.elapsed = time.time() - self.active_arc.start_time
            self.active_arc.phase   = get_phase(
                self.active_arc.elapsed, self.active_arc.duration_sec
            )

        # Periodic aggressive attack trigger disabled for MANUAL INTERACTIVE mode
        # current_time = time.time()
        # if int(current_time) % 60 == 0 and self.attack_cooldown <= 0:
        #     self.active_attack_payloads = self.execute_attack_scenario(NODE_IDS, "CONVERGENT_FIRE")
        #     self.attack_cooldown = 15

        for node in NODE_IDS:
            if node in self.active_attack_payloads:
                reading = self.active_attack_payloads[node]
            else:
                reading = self._base_reading(node)
                if self.active_arc and self.active_arc.phase != "RESOLVED":
                    reading = self._apply_uca_to_reading(node, reading, self.active_arc)

            if mas_cfg.acps_v5.sim_mode:
                topic = f"facility/sim/sensors/{node}"
            else:
                topic = f"facility/sensors/{node}"
            self.client.publish(topic, json.dumps(reading), qos=0)

        # Decrement cooldown
        if self.attack_cooldown > 0:
            self.attack_cooldown -= 1
            if self.attack_cooldown == 0:
                self.active_attack_payloads = {}

        ts = datetime.now().strftime("%H:%M:%S")
        phase = self.active_arc.phase if self.active_arc else "NOMINAL"
        if self.attack_cooldown > 0:
            phase = f"ATTACK ({self.attack_cooldown}s)"
        uca   = self.active_arc.uca.uca_id if self.active_arc else "—"
        if phase != "NOMINAL":
            print(f"[{ts}] ADVERSARIAL_SIMULATOR | {phase:10s} | UCA: {uca} | Paket: {len(NODE_IDS)} dugum", flush=True)

    def finalize_arc(self) -> None:
        """Compute counterfactual and publish completion signal."""
        if not self.active_arc:
            return
        arc = self.active_arc
        narrative, p_do_x = compute_counterfactual(arc)
        arc.counterfactual = narrative
        arc.p_do_x         = p_do_x

        completion = {
            "scenario_id":    arc.scenario_id,
            "uca_id":         arc.uca.uca_id,
            "status":         "COMPLETED",
            "counterfactual": narrative[:500],
            "p_do_x":         p_do_x,
            "timestamp":      datetime.now().isoformat(),
        }
        self.client.publish("facility/scenario_complete", json.dumps(completion), qos=1)
        print(f"\n[ADVERSARIAL_SIMULATOR] Arc {arc.scenario_id} COMPLETE | P(do)={p_do_x:.2f}")
        self.active_arc = None


# ── Process entry point ───────────────────────────────────────────────────────

def run_adversarial_simulator(stop_event: multiprocessing.Event = None) -> None:
    """Main ADVERSARIAL_SIMULATOR loop — can be called directly or as a process target."""
    global NODE_IDS, ZONE_MAP
    from shared.config_mas import mas_cfg
    
    if mas_cfg.acps_v5.sensor_source == "replay":
        print("[ADVERSARIAL_SIMULATOR] Sensor source configured to REPLAY. Launching CSV data replay publisher...")
        from adversarial_simulator.data_replay_publisher import run_replay_publisher
        run_replay_publisher(interval_sec=0.5, loop=True)
        return

    # Load dynamic GCN mapped nodes list if it exists
    nodes_path = SESSION_OUTPUTS_DIR / "mapped_nodes.json"
    if nodes_path.exists():
        try:
            with open(nodes_path, "r", encoding="utf-8") as f:
                active_nodes = json.load(f)
            if active_nodes:
                NODE_IDS = active_nodes
                ZONE_MAP = {nid: cfg.zones[i % len(cfg.zones)] for i, nid in enumerate(NODE_IDS)}
                print(f"[ADVERSARIAL_SIMULATOR] Storyteller dynamically mapped to {len(NODE_IDS)} GCN topology nodes.")
        except Exception as e:
            print(f"[ADVERSARIAL_SIMULATOR] Failed to load mapped nodes: {e}")

    try:
        import paho.mqtt.client as mqtt
    except ImportError:
        print("[ADVERSARIAL_SIMULATOR] ERROR: paho-mqtt not installed. Run: pip install paho-mqtt")
        return

    client = mqtt.Client(client_id="RedTeam_AdversarialSimulator_v2")

    manual_command = None
    
    def on_message(c, ud, msg):
        nonlocal manual_command
        try:
            payload = json.loads(msg.payload.decode())
            manual_command = payload
            print(f"[ADVERSARIAL_SIMULATOR] Received Manual Injection: {payload}")
        except Exception:
            pass

    def on_connect(c, ud, flags, rc):
        if rc == 0:
            print("[ADVERSARIAL_SIMULATOR] Connected to MQTT broker (MANUAL MODE).")
            c.subscribe("facility/manual_inject")
        else:
            print(f"[ADVERSARIAL_SIMULATOR] MQTT connect failed (rc={rc})")

    client.on_connect = on_connect
    client.on_message = on_message

    try:
        client.connect(cfg.mqtt_broker, cfg.mqtt_port, 60)
        client.loop_start()
    except Exception as e:
        print(f"[ADVERSARIAL_SIMULATOR] Cannot connect to MQTT broker - {e}")
        return

    engine = StorytellerEngine(client)
    
    print("\n[ADVERSARIAL_SIMULATOR] 🔥 AGRESİF MOD DEVREDE: Bilimsel & İstatistiki Sürekli Saldırı Döngüsü Başlatıldı...")

    uca_idx = 0
    next_auto_attack_time = time.time() + 2.0

    try:
        while True:
            if stop_event and stop_event.is_set():
                break

            if manual_command:
                cmd = manual_command
                manual_command = None
                threat_name = cmd.get("threat", "Termal Kaçak")
                node_id = cmd.get("node_id", "SPACE_000")
                policy = cmd.get("policy", "Dengeli")
                severity = float(cmd.get("severity", 10.0))
                
                # UCA Mapping based on dashboard labels
                uca_map = {
                    "Termal Kaçak": "UCA-001",
                    "Asfiksi": "UCA-002",
                    "Boru Patlatma": "UCA-003",
                    "Zehirli Gaz": "UCA-004",
                    "Acil Sistem Çökmesi": "UCA-005",
                    "Tuzak Kilitleme": "UCA-006",
                    "Termal Şok": "UCA-001", 
                    "Birleşik Basınç Patlaması": "UCA-003",
                    "Feedback Döngüsü": "UCA-001",
                    "Gizli Sıçrama": "UCA-001",
                    "Doomsday": "UCA-005"
                }
                target_uca_id = uca_map.get(threat_name, "UCA-001")
                uca = next((u for u in UCA_LIBRARY if u.uca_id == target_uca_id), UCA_LIBRARY[0])
                
                # Overwrite internal UCA causal story with policy intent if user chose manual policy
                uca.causal_story = f"[MANUAL OVERRIDE: {policy} | SEVERITY: {severity}x] " + uca.causal_story
                
                engine.trigger_scenario(uca, override_target_node=node_id, severity_multiplier=severity / 10.0)
                print(f"[ADVERSARIAL_SIMULATOR] 🔴 MANUAL ATTACK FIRED: {threat_name} on {node_id}")

            elif not engine.active_arc and time.time() >= next_auto_attack_time:
                # Continuous Aggressive Mode: Rotates through formal STPA scenarios with >= 2.0x threshold-breaking severity
                uca = UCA_LIBRARY[uca_idx % len(UCA_LIBRARY)]
                uca_idx += 1
                engine.trigger_scenario(uca, severity_multiplier=2.2)
                print(f"[ADVERSARIAL_SIMULATOR] ⚡ [AGRESİF MOD] Otonom STPA Senaryosu Başlatıldı: {uca.uca_id} ({uca.hazard_class} - {uca.hazard[:50]})")

            engine.step()
            
            if engine.active_arc and engine.active_arc.phase == "RESOLVED":
                engine.finalize_arc()
                next_auto_attack_time = time.time() + 3.0  # 3-second recovery window before launching next aggressive arc
                
            time.sleep(cfg.publish_interval)

    except KeyboardInterrupt:
        print("\n[ADVERSARIAL_SIMULATOR] Keyboard interrupt — shutting down.")
    finally:
        client.loop_stop()
        client.disconnect()
        print("[ADVERSARIAL_SIMULATOR] Disconnected.")


if __name__ == "__main__":
    run_adversarial_simulator()
