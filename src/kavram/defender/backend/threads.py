"""
app/threads.py — INFERENCE_ENGINE Facility OS Background Thread Workers
=============================================================
All long-running tasks run as daemon threads that communicate
back to the UI via thread-safe queue or callback.

Threads:
  SensorMonitorThread   — polls CSV / generates synthetic readings, writes to DB
  MQTTBridgeThread      — subscribes to MQTT topics, maps to rooms
  MaintenanceWatchdog   — monitors DB anomaly scores, auto-creates tickets
"""

from __future__ import annotations

import json
import queue
import random
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import numpy as np

ROOT = Path(__file__).parent.parent


# ── Event Bus ─────────────────────────────────────────────────────────────────

class EventBus:
    """Simple thread-safe publish/subscribe bus for inter-thread comms."""
    def __init__(self):
        self._subscribers: dict[str, list[Callable]] = {}
        self._lock = threading.Lock()

    def subscribe(self, event: str, handler: Callable) -> None:
        with self._lock:
            self._subscribers.setdefault(event, []).append(handler)

    def publish(self, event: str, payload: dict) -> None:
        with self._lock:
            handlers = list(self._subscribers.get(event, []))
        for h in handlers:
            try:
                h(payload)
            except Exception:
                pass

# Global event bus
bus = EventBus()


# ── Sensor Monitor Thread ─────────────────────────────────────────────────────

class SensorMonitorThread(threading.Thread):
    """
    Generates realistic synthetic sensor readings for all known spaces
    and writes them to the SQLite DB every `interval` seconds.
    Also emits 'sensor_update' events on the bus.
    """

    def __init__(self, interval: float = 10.0):
        super().__init__(daemon=True, name="SensorMonitor")
        self.interval   = interval
        self._stop_evt  = threading.Event()
        self._rng = np.random.default_rng(42)
        # Per-node state for realistic drift
        self._node_state: dict = {}

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        from kavram.defender.backend.db import get_all_spaces, insert_sensor_reading, initialize_schema, flush_old_logs
        initialize_schema()

        step_count = 0
        while not self._stop_evt.is_set():
            try:
                step_count += 1
                spaces = get_all_spaces()
                if not spaces:
                    # Use mock spaces if DB is empty
                    spaces = self._get_mock_spaces()

                for space in spaces:
                    node_id = space["global_id"]
                    reading = self._generate_reading(node_id)
                    insert_sensor_reading(node_id, reading, source="simulated")
                    bus.publish("sensor_update", {
                        "node_id": node_id,
                        "space_name": space.get("name", node_id),
                        "reading": reading,
                    })

                # Periyodik veritabanı temizliği (şişmeyi önlemek için eski logları siler)
                if step_count % 10 == 0:
                    flush_old_logs(minutes=15)

            except Exception as e:
                bus.publish("error", {"source": "SensorMonitor", "msg": str(e)})

            self._stop_evt.wait(self.interval)

    def _get_mock_spaces(self) -> list[dict]:
        """Fallback mock spaces when DB has no IFC data."""
        from tools import MOCK_SPACES
        return [
            {"global_id": k, "name": v["name"], "floor": v["floor"]}
            for k, v in MOCK_SPACES.items()
        ]

    def _generate_reading(self, node_id: str) -> dict:
        """Generate a realistic drifting sensor reading."""
        if node_id not in self._node_state:
            # Initialize state with random baseline
            rng = self._rng
            self._node_state[node_id] = {
                "temperature":  rng.uniform(18.0, 26.0),
                "humidity":     rng.uniform(35.0, 65.0),
                "CO2":          rng.uniform(380.0, 600.0),
                "energy":       rng.uniform(1.5, 8.0),
                "occupancy":    rng.integers(0, 15),
                "air_quality":  rng.uniform(30.0, 80.0),
                "vibration":    rng.uniform(0.0, 0.1),
                "pressure":     rng.uniform(100.5, 102.0),
                "drift_phase":  rng.uniform(0, 2 * np.pi),
                "anomaly_bias": rng.uniform(0.0, 0.15),
            }

        st = self._node_state[node_id]
        t  = time.time()
        rng = self._rng

        # Circadian rhythm + drift
        phase = st["drift_phase"] + t / 3600
        temp  = st["temperature"] + 2.5 * np.sin(phase) + rng.normal(0, 0.3)
        hum   = st["humidity"]    + 5.0 * np.cos(phase * 0.5) + rng.normal(0, 1.5)
        co2   = st["CO2"]         + 50  * np.sin(phase * 2)   + rng.normal(0, 8)
        energy  = max(0.1, st["energy"] + rng.normal(0, 0.2))
        occ     = max(0, int(st["occupancy"] + rng.integers(-2, 3)))
        aq      = max(0, min(100, st["air_quality"] + rng.normal(0, 2)))
        vib     = max(0, st["vibration"] + abs(rng.normal(0, 0.01)))
        pressure = st["pressure"] + rng.normal(0, 0.05)

        # Base anomaly score (small background noise only)
        is_anomaly    = 0
        anomaly_score = st["anomaly_bias"] + abs(rng.normal(0, 0.03))
        
        # [NEW] Virtual Sensing (Data Imputation)
        is_virtual_sense = False
        if rng.random() < 0.02:  # 2% chance of sensor failure/dropout
            # Simple Kalman/Imputation: use previous state directly
            is_virtual_sense = True
            temp = st["temperature"]
            hum = st["humidity"]
            co2 = st["CO2"]
            energy = st["energy"]
            occ = st["occupancy"]
            aq = st["air_quality"]
            vib = st["vibration"]
            pressure = st["pressure"]

        # Check if an operator-triggered injection is active for this node
        try:
            import time as _time
            from kavram.web.server import _active_injections, _lockout_registry
            
            # Check Lockout Registry (Alarm Suppression)
            lockout_time = _lockout_registry.get(node_id, 0)
            if lockout_time > _time.time():
                # Node is locked out (debounced), suppress alarms
                is_anomaly = 0
                anomaly_score = 0.0
            else:
                # Process injections
                inj = _active_injections.get(node_id)
                if inj and inj.get("expires_at", 0) > _time.time():
                    severity      = float(inj.get("severity", 0.9))
                    inj_type      = inj.get("type", "sensor_fault")
                    anomaly_score = severity
                    is_anomaly    = 1
                    # Modulate specific sensor values based on type
                    if inj_type == "hvac_failure":
                        temp *= 1.5; co2 *= 1.8
                    elif inj_type == "co2_spike":
                        co2 *= 3.0
                    elif inj_type == "vibration_anomaly":
                        vib *= 8.0
                    elif inj_type == "power_surge":
                        energy *= 4.0
                    elif inj_type == "false_data_injection":
                        temp = rng.uniform(50, 90)  # nonsensical values
                # Clean up expired injections
                elif inj and inj.get("expires_at", 0) <= _time.time():
                    _active_injections.pop(node_id, None)
        except (ImportError, AttributeError):
            pass  # server not running or injection dict not accessible

        anomaly_score = float(np.clip(anomaly_score, 0.0, 1.0))

        # Update last state
        st["temperature"] = temp
        st["humidity"] = hum
        st["CO2"] = co2
        st["energy"] = energy
        st["occupancy"] = occ
        st["air_quality"] = aq
        st["vibration"] = vib
        st["pressure"] = pressure

        return {
            "temperature":          round(float(temp), 2),
            "humidity":             round(float(np.clip(hum, 10, 95)), 2),
            "CO2":                  round(float(np.clip(co2, 300, 5000)), 1),
            "energy_consumption":   round(float(energy), 3),
            "occupancy":            max(0, occ),
            "air_quality_index":    round(float(np.clip(aq, 0, 100)), 1),
            "vibration":            round(float(np.clip(vib, 0, 2)), 4),
            "pressure":             round(float(pressure), 3),
            "anomaly_score":        round(anomaly_score, 4),
            "is_anomaly":           is_anomaly,
            "is_virtual_sense":     is_virtual_sense,
        }


# ── MQTT Bridge Thread ────────────────────────────────────────────────────────

class MQTTBridgeThread(threading.Thread):
    """
    Subscribes to MQTT topics defined in the DB and routes payloads
    to sensor_readings. Requires paho-mqtt; degrades gracefully if missing.
    """

    def __init__(self):
        super().__init__(daemon=True, name="MQTTBridge")
        self._stop_evt = threading.Event()
        self._client   = None
        self._running  = False

    def stop(self) -> None:
        self._stop_evt.set()
        if self._client:
            try:
                self._client.disconnect()
            except Exception:
                pass

    def run(self) -> None:
        try:
            import paho.mqtt.client as mqtt
        except ImportError:
            bus.publish("mqtt_status", {
                "connected": False,
                "msg": "paho-mqtt not installed. Run: pip install paho-mqtt"
            })
            return

        from kavram.defender.backend.db import get_all_mqtt_mappings, insert_sensor_reading, initialize_schema
        initialize_schema()

        mappings = get_all_mqtt_mappings()
        if not mappings:
            bus.publish("mqtt_status", {"connected": False, "msg": "No MQTT mappings configured"})
            return

        # Force localhost for Red/Blue Team architecture
        broker_ip   = "127.0.0.1"
        broker_port = 1883

        topic_map: dict[str, dict] = {m["topic"]: m for m in mappings}

        def on_connect(client, userdata, flags, rc):
            if rc == 0:
                for topic in topic_map:
                    client.subscribe(topic, qos=0)
                client.subscribe("facility/sensors/#", qos=0)
                bus.publish("mqtt_status", {
                    "connected": True,
                    "msg": f"Connected to {broker_ip}:{broker_port} + facility/sensors/#",
                    "topics": list(topic_map.keys()) + ["facility/sensors/#"],
                })
            else:
                bus.publish("mqtt_status", {
                    "connected": False,
                    "msg": f"MQTT connect failed (rc={rc})"
                })

        def on_message(client, userdata, msg):
            try:
                topic = msg.topic
                if topic.startswith("facility/sensors/"):
                    node_id = topic.split("/")[-1]
                    payload = json.loads(msg.payload.decode())
                    insert_sensor_reading(node_id, payload, source="mqtt_mocker")
                    bus.publish("sensor_update", {
                        "node_id": node_id,
                        "reading": payload,
                        "source": "mqtt_mocker",
                    })
                    return

                mapping = topic_map.get(msg.topic)
                if not mapping:
                    return
                payload = json.loads(msg.payload.decode())
                if not isinstance(payload, dict):
                    payload = {mapping["sensor_col"]: float(payload)}
                insert_sensor_reading(mapping["node_id"], payload, source="mqtt")
                bus.publish("sensor_update", {
                    "node_id": mapping["node_id"],
                    "reading": payload,
                    "source": "mqtt",
                })
            except Exception as e:
                bus.publish("error", {"source": "MQTTBridge", "msg": str(e)})

        client = mqtt.Client()
        client.on_connect = on_connect
        client.on_message = on_message
        self._client = client

        try:
            client.connect(broker_ip, broker_port, keepalive=60)
            client.loop_start()
            self._stop_evt.wait()
            client.loop_stop()
        except Exception as e:
            bus.publish("mqtt_status", {
                "connected": False,
                "msg": f"MQTT error: {e}"
            })


# ── AI Engine Thread ──────────────────────────────────────────────────────────

ai_task_queue = queue.Queue()

class AIEngineThread(threading.Thread):
    """
    Dedicated thread for running BiRNN/GCN Analysis and J.A.R.V.I.S agents
    with high priority to ensure it doesn't block UI or sensors.
    """
    def __init__(self):
        super().__init__(daemon=True, name="AIEngine")
        self._stop_evt = threading.Event()

    def stop(self) -> None:
        self._stop_evt.set()
        # Unblock queue
        ai_task_queue.put(None)

    def run(self) -> None:
        # Hardware Acceleration & Thread Decoupling: Set high priority if possible
        try:
            import win32api, win32process, win32con
            pid = win32api.GetCurrentProcessId()
            handle = win32api.OpenProcess(win32con.PROCESS_ALL_ACCESS, True, pid)
            win32process.SetPriorityClass(handle, win32process.HIGH_PRIORITY_CLASS)
            print("[AIEngine] Running with HIGH_PRIORITY_CLASS")
        except Exception:
            pass

        while not self._stop_evt.is_set():
            task = ai_task_queue.get()
            if task is None:
                break
                
            node_id = task.get("node_id")
            score = task.get("score")
            try:
                import sys
                if str(ROOT) not in sys.path:
                    sys.path.insert(0, str(ROOT))
                from agents_core import run_inference_engine_crew
                print(f"[AIEngine] Executing BiRNN/GCN Analysis for {node_id} (Score: {score})")
                
                # Check for CUDA to ensure PyTorch models use hardware acceleration
                import torch
                if torch.cuda.is_available():
                    print(f"[AIEngine] hardware acceleration active: using CUDA for models")

                run_inference_engine_crew(node_id=node_id, anomaly_score=score)
            except Exception as e:
                print(f"[AIEngine] Error: {e}")
            finally:
                ai_task_queue.task_done()


# ── Maintenance Watchdog Thread ───────────────────────────────────────────────

class MaintenanceWatchdog(threading.Thread):
    """
    Polls sensor DB every `interval` seconds.
    If a node's anomaly score exceeds `critical_threshold`, auto-creates
    a maintenance ticket and emits a 'critical_alert' event.
    """

    CRITICAL_THRESHOLD = 0.75
    HIGH_THRESHOLD     = 0.50
    CHECK_INTERVAL     = 30.0  # seconds

    def __init__(self, interval: float = None):
        super().__init__(daemon=True, name="MaintenanceWatchdog")
        self._stop_evt  = threading.Event()
        self._interval  = interval or self.CHECK_INTERVAL
        self._notified: set[str] = set()  # debounce: node_ids already alerted

    def stop(self) -> None:
        self._stop_evt.set()

    def run(self) -> None:
        from kavram.defender.backend.db import (
            get_anomaly_scores_db, create_ticket,
            get_open_ticket_count, initialize_schema,
        )
        from tools import get_space_name
        initialize_schema()

        while not self._stop_evt.is_set():
            try:
                # Calculate global FPI to determine thresholds
                import math
                from kavram.defender.backend.db import append_audit_log
                
                sum_pw = 0.0
                sum_w = 0.0
                max_score_overall = 0.0
                
                scores = get_anomaly_scores_db(top_n=100) # Get more nodes for FPI
                
                # Pre-calculate FPI
                for row in scores:
                    name = (get_space_name(row["node_id"]) or "").upper()
                    s = row.get("avg_score", 0.0) or 0.0
                    m = row.get("max_score", 0.0) or 0.0
                    max_score_overall = max(max_score_overall, m)
                    
                    if "HVAC" in name: w = 1.5
                    elif "STRUCT" in name or "LEVEL" in name: w = 2.0
                    else: w = 1.0
                    
                    p = 1.0 - math.exp(-((s*3.0)**2) / 2.0)
                    sum_pw += p * w
                    sum_w += w
                    
                fpi = sum_pw / sum_w if sum_w > 0 else 0.0
                
                # FPI Actions
                if 0.60 <= fpi < 0.80:
                    # ESCALATION: Log to governor and background Ollama narrative
                    escalation_key = f"escalation_{int(fpi*10)}"
                    if escalation_key not in self._notified:
                        self._notified.add(escalation_key)
                        print(f"[ESCALATION] FPI is {fpi:.2f}. Triggering Ollama cause-effect narrative.")
                        append_audit_log("ESCALATION_REVIEW", details=f"FPI reached {fpi:.2f}. Initiating narrative review.")
                        # Could trigger an async Ollama request here, but for now we log it.
                
                for row in scores[:50]:
                    node_id = row["node_id"]
                    score   = row.get("avg_score", 0.0) or 0.0
                    max_score = row.get("max_score", 0.0) or 0.0

                    # Dynamic threshold based on FPI
                    # If FPI is warning (>0.20), threshold lowers to 0.40. Otherwise 0.50
                    threshold = 0.40 if fpi >= 0.20 else 0.50

                    if max_score >= threshold:
                        debounce_key = f"{node_id}:{int(max_score*10)}"
                        if debounce_key not in self._notified:
                            space_name = get_space_name(node_id)
                            severity = "CRITICAL" if max_score >= 0.70 else ("HIGH" if max_score >= 0.50 else "WARNING")
                            ticket_ref = create_ticket(
                                node_id=node_id,
                                severity=severity,
                                title=f"Auto-Alert: {severity} anomaly in {space_name}",
                                description=(
                                    f"Automated watchdog detected anomaly score "
                                    f"{max_score:.3f} (avg: {score:.3f}) for node {node_id}.\n"
                                    f"Space: {space_name}\n"
                                    f"FPI at time of detection: {fpi:.2f}\n"
                                    f"Detection time: {datetime.now().isoformat()}"
                                ),
                                recommended_action=(
                                    "Dispatch maintenance crew immediately. "
                                    "Check sensor hardware, HVAC, and electrical systems."
                                    if severity == "CRITICAL"
                                    else "Schedule inspection within 24 hours."
                                ),
                                anomaly_score=max_score,
                                space_name=space_name,
                            )
                            self._notified.add(debounce_key)
                            bus.publish("critical_alert", {
                                "ticket_ref":  ticket_ref,
                                "node_id":     node_id,
                                "space_name":  space_name,
                                "severity":    severity,
                                "score":       max_score,
                                "timestamp":   datetime.now().isoformat(),
                            })

                            # [AI-BIOS INTERRUPT]
                            print(f"\n[AI-BIOS INTERRUPT] 🛑 Anomaly Spiked ({max_score:.3f}) in {node_id}! Pausing routine threads and triggering INFERENCE_ENGINE Agents...")
                            bus.publish("ai_bios_interrupt", {"status": "paused", "node_id": node_id})
                            
                            try:
                                import paho.mqtt.client as mqtt_pub
                                pub_client = mqtt_pub.Client()
                                pub_client.connect("127.0.0.1", 1883)
                                pub_payload = {
                                    "node_id": node_id,
                                    "score": max_score,
                                    "severity": severity,
                                    "timestamp": datetime.now().isoformat()
                                }
                                pub_client.publish("facility/detection", json.dumps(pub_payload), qos=1)
                                pub_client.disconnect()
                            except Exception as e:
                                print(f"Failed to publish detection: {e}")
                            
                            # Trigger INFERENCE_ENGINE Sentinel and Curator asynchronously via AI Engine Thread
                            try:
                                ai_task_queue.put({"node_id": node_id, "score": max_score})
                                print(f"[AI-BIOS INTERRUPT] Queued Sentinel & Curator for {node_id} to AIEngineThread")
                            except Exception as e:
                                print(f"[AI-BIOS INTERRUPT] Failed to queue crew: {e}")

                open_count = get_open_ticket_count()
                bus.publish("ticket_count_update", {"count": open_count})

                # Memory Management: Flush sensor logs every 5 minutes to prevent RAM bloat
                try:
                    from kavram.defender.backend.db import flush_old_logs
                    flush_old_logs(minutes=5)
                except Exception as e:
                    print(f"[Watchdog] Error flushing logs: {e}")

            except Exception as e:
                bus.publish("error", {"source": "Watchdog", "msg": str(e)})

            self._stop_evt.wait(self._interval)


# ── IFC Import Worker (one-shot thread) ───────────────────────────────────────

class IFCImportWorker(threading.Thread):
    """
    Loads an IFC file in a background thread, extracts spaces/edges,
    populates the SQLite DB, and emits progress events.
    """

    def __init__(self, ifc_path: str, progress_callback: Optional[Callable] = None):
        super().__init__(daemon=True, name="IFCImport")
        self.ifc_path = ifc_path
        self._progress = progress_callback or (lambda msg, pct: None)

    def run(self) -> None:
        from kavram.defender.backend.db import upsert_space, upsert_edge, log_ifc_import, initialize_schema
        initialize_schema()
        path = Path(self.ifc_path)

        try:
            self._progress(f"Opening: {path.name}", 5)
            import ifcopenshell
            model = ifcopenshell.open(str(path))

            spaces = model.by_type("IfcSpace")
            total  = len(spaces)
            self._progress(f"Found {total} IfcSpace elements", 10)

            node_count = 0
            for i, sp in enumerate(spaces):
                gid   = sp.GlobalId
                
                # Extract floor from IfcBuildingStorey parent
                floor = ""
                for rel in getattr(sp, "Decomposes", []) or []:
                    parent = getattr(rel, "RelatingObject", None)
                    if parent and parent.is_a("IfcBuildingStorey"):
                        floor = getattr(parent, "Name", "") or ""

                # Extract human-readable name
                long_name = getattr(sp, "LongName", "")
                short_name = getattr(sp, "Name", "")
                
                if long_name:
                    name = str(long_name)
                elif short_name:
                    name = str(short_name)
                else:
                    fl_label = floor if floor else "0"
                    name = f"Level{fl_label}-ZoneX-Room{gid[:4]}"
                    
                area  = 0.0

                # Extract area from QuantitySets
                try:
                    import ifcopenshell.util.element as ifc_util
                    pset = ifc_util.get_pset(sp, "Qto_SpaceBaseQuantities", "NetFloorArea")
                    if pset is not None:
                        area = float(pset)
                except Exception:
                    pass

                upsert_space(
                    global_id=gid,
                    name=name,
                    space_type=sp.is_a(),
                    floor=floor,
                    area_m2=area,
                    ifc_source=path.name,
                )
                node_count += 1
                if i % 20 == 0:
                    pct = 10 + int(70 * i / max(total, 1))
                    self._progress(f"Importing spaces ({i}/{total})…", pct)

            # Extract adjacency from IfcRelSpaceBoundary
            self._progress("Mapping adjacency relationships…", 80)
            edge_count = 0
            for rel in model.by_type("IfcRelSpaceBoundary"):
                try:
                    space_a = getattr(rel, "RelatingSpace", None)
                    space_b = getattr(getattr(rel, "RelatedBuildingElement", None), "ProvidesBoundaries", None)
                    if space_a:
                        # Add edge to parent if available
                        for bound_rel in model.by_type("IfcRelSpaceBoundary"):
                            other = getattr(bound_rel, "RelatingSpace", None)
                            if other and other.GlobalId != space_a.GlobalId:
                                upsert_edge(space_a.GlobalId, other.GlobalId, "IfcRelSpaceBoundary")
                                edge_count += 1
                                if edge_count > 500:  # cap to avoid O(n²)
                                    break
                    if edge_count > 500:
                        break
                except Exception:
                    pass

            # Fallback: linear adjacency by order
            if edge_count == 0 and node_count > 1:
                all_spaces = model.by_type("IfcSpace")
                for i in range(min(len(all_spaces) - 1, 100)):
                    upsert_edge(all_spaces[i].GlobalId, all_spaces[i+1].GlobalId, "sequential")
                edge_count = min(node_count - 1, 100)

            log_ifc_import(path.name, str(path), node_count, edge_count, "OK")
            self._progress(
                f"Done! Imported {node_count} spaces, {edge_count} edges.", 100
            )
            bus.publish("ifc_import_done", {
                "filename":   path.name,
                "node_count": node_count,
                "edge_count": edge_count,
            })

        except ImportError:
            msg = "ifcopenshell not installed. Loading mock data."
            self._progress(msg, 50)
            self._load_mock_spaces(path.name)
            self._progress("Mock spaces loaded.", 100)
            bus.publish("ifc_import_done", {"filename": "MOCK", "node_count": 20, "edge_count": 24})

        except Exception as e:
            self._progress(f"Error: {e}", 0)
            bus.publish("error", {"source": "IFCImport", "msg": str(e)})

    def _load_mock_spaces(self, source: str) -> None:
        from kavram.defender.backend.db import upsert_space, upsert_edge
        from tools import MOCK_SPACES, MOCK_EDGES
        for gid, info in MOCK_SPACES.items():
            upsert_space(
                global_id=gid,
                name=info["name"],
                space_type=info["type"],
                floor=info["floor"],
                area_m2=info.get("area_m2", 0.0),
                ifc_source=source,
            )
        for a, b in MOCK_EDGES:
            upsert_edge(a, b, "mock_adjacency")
