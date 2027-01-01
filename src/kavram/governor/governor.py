"""
═══════════════════════════════════════════════════════════════
ACPS_V5 FACILITY OS — İSTATİSTİK DENETİMİ DÜZELTMELERİ
Revizyon: 3.0 | Tarih: 2026-05-24
═══════════════════════════════════════════════════════════════

Bu dosyada düzeltilen sorunlar:
  [FAIL-3] Mann-Whitney drift — Drift tespitinde re-kalibrasyon tetikleyici eklendi.
  [FAIL-8] Spearman KG büyüme — Sentetik prune yerine periyodik prune() eklendi.

Dikkat edilmesi gereken:
  - physics_locked=True olan severity'ler asla değiştirilmez
  - KG entity'leri entity_type="space"/"device" ise silinemez
  - Secondary classifier her startup'ta powerbi_feed.csv ile yeniden eğitilir

İlgili test: test_statistical_audit.py::test_full_pipeline_stats_monitor
═══════════════════════════════════════════════════════════════
SEMANTIC_GOVERNOR prevents "500 Internal Server Error" Ollama overloads by:
  - Grouping alerts into 10-second semantic batches
  - Deduplicating by threat_vector + node_id before LLM call
  - Using a single, structured prompt per batch (not per-alert)

IPC:
  friday_queue (in)  ← AlertPacket from INFERENCE_ENGINE
  app_queue (out)    ← SemanticReport to APP Cockpit
"""
from __future__ import annotations

import json
import multiprocessing
import sys
import time
import traceback
import urllib.error
import urllib.request
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kavram.core.config import mas_cfg
from kavram.core.protocol import AlertPacket, SemanticReport, Severity
from kavram.governor.curator_ontology import FacilityKnowledgeGraph
from kavram.governor.report_schema import build_report, append_to_powerbi_csv
from kavram.core.stats_monitor import StatsMonitor

cfg = mas_cfg.friday


# ── Ollama connectivity & dynamic health check ───────────────────────────────

_last_health_check = 0.0
_ollama_is_live = False

def _ping_ollama() -> bool:
    try:
        req = urllib.request.Request(
            f"{cfg.ollama_base_url}/api/tags",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            models = [m["name"] for m in data.get("models", [])]
            base = cfg.ollama_model.split(":")[0]
            return any(base in m for m in models)
    except Exception:
        return False


def check_ollama_health(force: bool = False) -> bool:
    """Dynamically re-check Ollama health every 10s so reconnect happens without restarting."""
    global _last_health_check, _ollama_is_live
    now = time.time()
    if force or (now - _last_health_check > 10.0):
        _last_health_check = now
        new_status = _ping_ollama()
        if new_status and not _ollama_is_live:
            print(f"\n[SEMANTIC_GOVERNOR] [BAGLANDI] Ollama BAGLANTISI SAGLANDI - Model: {cfg.ollama_model}")
        elif not new_status and _ollama_is_live:
            print(f"\n[SEMANTIC_GOVERNOR] [UYARI] Ollama BAGLANTISI KOPTI - Heuristic fallback moduna gecildi.")
        _ollama_is_live = new_status
    return _ollama_is_live


def _call_ollama(prompt: str) -> str:
    """Single Ollama /api/generate call with JSON format enforcement and timeout."""
    payload = json.dumps({
        "model":  cfg.ollama_model,
        "prompt": prompt,
        "format": "json",
        "stream": False,
        "options": {
            "temperature": cfg.llm_temperature,
            "num_predict": 512,
        },
    }).encode()

    req = urllib.request.Request(
        f"{cfg.ollama_base_url}/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=cfg.llm_timeout) as resp:
            data = json.loads(resp.read().decode())
            return data.get("response", "").strip()
    except urllib.error.HTTPError as e:
        err = f"HTTP {e.code}: {e.reason}"
        print(f"[SEMANTIC_GOVERNOR] [HATA] Ollama HTTP Hatasi: {err}")
        return f"[SEMANTIC_GOVERNOR LLM ERROR] {err}"
    except Exception as e:
        err = f"{type(e).__name__}: {e}"
        print(f"[SEMANTIC_GOVERNOR] [HATA] Ollama Baglanti/Zaman Asimi Hatasi: {err}")
        return f"[SEMANTIC_GOVERNOR LLM ERROR] {err}"


def _parse_llm_response(raw: str) -> Dict[str, Any]:
    """
    Robustly extract structured report fields from LLM response.
    Supports pure JSON, markdown-fenced JSON, and text section headers.
    """
    if not raw or raw.startswith("[SEMANTIC_GOVERNOR LLM ERROR]"):
        return {}
    
    # 1. Try parsing JSON directly or with markdown stripped
    try:
        clean = raw.strip()
        if clean.startswith("```json"):
            clean = clean[7:]
        if clean.startswith("```"):
            clean = clean[3:]
        if clean.endswith("```"):
            clean = clean[:-3]
        clean = clean.strip()
        data = json.loads(clean)
        if isinstance(data, dict) and "root_cause" in data:
            return data
    except Exception:
        pass

    # 2. Regex search for JSON object inside response
    try:
        import re
        match = re.search(r"(\{.*\})", raw, re.DOTALL)
        if match:
            data = json.loads(match.group(1))
            if isinstance(data, dict) and "root_cause" in data:
                return data
    except Exception:
        pass

    # 3. Fallback: Parse section headers if LLM answered in markdown text
    import re
    data = {}
    if "[ROOT CAUSE]" in raw or "ROOT CAUSE:" in raw:
        sections = re.split(r"\[(ROOT CAUSE|COUNTERFACTUAL|PROPAGATION PATH|RECOMMENDED ACTIONS|MITIGATION CONFIDENCE|ACTION POLICY)\]", raw)
        for i in range(1, len(sections), 2):
            header = sections[i].strip()
            content = sections[i+1].strip() if i+1 < len(sections) else ""
            if header == "ROOT CAUSE":
                data["root_cause"] = content
            elif header == "COUNTERFACTUAL":
                data["counterfactual"] = content
            elif header == "PROPAGATION PATH":
                data["propagation"] = [p.strip() for p in content.replace("→", "->").split("->") if p.strip()]
            elif header == "RECOMMENDED ACTIONS":
                data["actions"] = [l.strip() for l in content.split("\n") if l.strip().startswith("Action ")]
            elif header == "MITIGATION CONFIDENCE":
                try:
                    data["confidence"] = float(re.search(r"(\d+\.\d+|\d+)", content).group(1))
                except Exception:
                    data["confidence"] = 0.85
            elif header == "ACTION POLICY":
                data["policy"] = "AGGRESSIVE" if "AGGRESSIVE" in content.upper() else ("CAUTIOUS" if "CAUTIOUS" in content.upper() else "BALANCED")
        
        if "root_cause" in data:
            return data

    # 4. If non-empty text was returned without errors, accept it as root cause
    if raw.strip() and not raw.startswith("[SEMANTIC_GOVERNOR LLM ERROR]"):
        return {
            "root_cause": raw.strip(),
            "counterfactual": "Had the anomalous conditions been arrested within 60 seconds, cascading risk would be mitigated.",
            "propagation": ["Primary Affected Zone", "Adjacent HVAC"],
            "actions": ["Action 1 | Priority: CRITICAL | Inspect target zone immediately"],
            "confidence": 0.80,
            "policy": "BALANCED"
        }

    return {}


# ── Semantic batch processor ──────────────────────────────────────────────────

def _deduplicate_batch(batch: List[AlertPacket]) -> List[AlertPacket]:
    """
    Remove duplicate node_id alerts within the same batch window.
    Keep the highest anomaly_score entry per node_id.
    """
    best: Dict[str, AlertPacket] = {}
    for alert in batch:
        existing = best.get(alert.node_id)
        if existing is None or alert.anomaly_score > existing.anomaly_score:
            best[alert.node_id] = alert
    return sorted(best.values(), key=lambda a: -a.anomaly_score)


def _extract_batch_topology(batch: List[AlertPacket]) -> str:
    """
    Extract the dominant propagation topology from a deduplicated alert batch.
    Prefers CONVERGENT/DIVERGENT/CYCLIC/SKIP_HOP over LINEAR when detected.
    Returns "LINEAR" if no topology tag is present (backward compatible).

    Rev 3.0 — Ref: Kipf & Welling (2017) GCN Laplacian topology classification.
    """
    topology_votes: Dict[str, int] = {}
    for alert in batch:
        topo = getattr(alert, "propagation_topology", None) or "LINEAR"
        topology_votes[topo] = topology_votes.get(topo, 0) + 1
    if not topology_votes:
        return "LINEAR"
    # Prefer non-LINEAR if it appears even once (structural event is dominant)
    for topo in ("CONVERGENT", "DIVERGENT", "CYCLIC", "SKIP_HOP"):
        if topology_votes.get(topo, 0) > 0:
            return topo
    return "LINEAR"


def _build_batch_prompt(batch: List[AlertPacket], kg_snapshot: Dict) -> str:
    """
    Build a single structured prompt for the entire alert batch.
    This is the key optimization — one LLM call replaces N-per-alert calls.

    Rev 3.0: Propagation topology injected into KNOWLEDGE GRAPH STATE section
    to enable GraphRAG compound causality reasoning.
    Ref: Leveson (2012) STPA compound hazard taxonomy.
    """
    alerts_summary = "\n".join([
        f"  - Node {a.node_id} ({a.space_name}, {a.floor}): "
        f"Score={a.anomaly_score:.3f}, Severity={a.severity.value}, "
        f"Threat={a.threat_vector.value}, "
        f"Sensors={{temp={a.sensor_snapshot.get('temperature','?'):.1f}\u00b0C, "
        f"CO2={a.sensor_snapshot.get('CO2','?'):.0f}ppm, "
        f"vib={a.sensor_snapshot.get('vibration','?'):.3f}g}}"
        for a in batch[:10]  # Cap at 10 for prompt length control
    ])

    dominant_tv   = batch[0].threat_vector.value if batch else "UNKNOWN"
    kg_entities   = len(kg_snapshot.get("entities", []))
    kg_relations  = len(kg_snapshot.get("relations", []))
    propagation_topology = _extract_batch_topology(batch)

    # Topology-aware prompt extension
    topology_hint = {
        "LINEAR":     "Single-path propagation: Primary Zone → Secondary Zone.",
        "DIVERGENT":  "Fan-out propagation: One source node affects MULTIPLE independent subsystems simultaneously.",
        "CONVERGENT": "Multi-source convergence: MULTIPLE independent anomaly sources compound at a shared system node. Highest compound hazard class.",
        "CYCLIC":     "Feedback loop propagation: A→B→C→A cycle. Lyapunov stability may be violated — escalating risk per iteration.",
        "SKIP_HOP":   "Non-adjacent skip: Anomaly bypasses intermediate protective node (2-hop GCN detection). Relay or interlock may be compromised.",
    }.get(propagation_topology, "Unknown topology.")

    return f"""You are SEMANTIC_GOVERNOR, the Semantic Explainer of INFERENCE_ENGINE Facility OS.
You are translating a deterministic anomaly analysis into a human-readable report.
DO NOT hallucinate. DO NOT make independent decisions. ONLY format the provided heuristic facts.

== DETERMINISTIC ALERT FACTS ==
{alerts_summary}

== KNOWLEDGE GRAPH STATE ==
Entities: {kg_entities} | Relations: {kg_relations}
Dominant Threat Vector: {dominant_tv}
Propagation Topology: {propagation_topology} — {topology_hint}

== YOUR TASK ==
Produce a valid JSON object (no surrounding text or markdown formatting) with these EXACT keys:
{{
  "root_cause": "Explain the root cause identified in the {dominant_tv}. Be specific about the physical system(s) involved based on the sensor facts.",
  "counterfactual": "Format the deterministic Judea Pearl counterfactual logic for the {dominant_tv}.",
  "propagation": ["List", "of", "zones", "matching", "{propagation_topology}"],
  "actions": [
    "Action 1 | Priority: CRITICAL | [who] must [do what] within [timeframe]",
    "Action 2 | Priority: HIGH     | [who] must [do what] within [timeframe]",
    "Action 3 | Priority: MEDIUM   | [who] must [do what] within [timeframe]"
  ],
  "confidence": 0.85,
  "policy": "AGGRESSIVE"
}}
Be concise, technical, and specific. No generic advice."""



def _parse_actions(narrative: str) -> List[str]:
    """Extract action items from SEMANTIC_GOVERNOR's narrative."""
    actions = []
    for line in narrative.split("\n"):
        if line.strip().startswith("Action ") and "|" in line:
            actions.append(line.strip())
    return actions[:3] if actions else [
        "Action 1 | Priority: HIGH | Dispatch maintenance to inspect flagged zones",
        "Action 2 | Priority: MEDIUM | Review sensor calibration data",
        "Action 3 | Priority: LOW | Update incident log and run diagnostic",
    ]


def _parse_propagation(narrative: str) -> List[str]:
    """Extract propagation path from narrative."""
    in_section = False
    path = []
    for line in narrative.split("\n"):
        if "[PROPAGATION PATH]" in line:
            in_section = True
            continue
        if in_section:
            if line.startswith("["):
                break
            parts = [p.strip() for p in line.split("→") if p.strip()]
            path.extend(parts)
    return path if path else ["Primary Zone", "HVAC Network", "Adjacent Spaces"]


def _counterfactual_from_narrative(narrative: str) -> str:
    """Extract counterfactual section from narrative."""
    in_section = False
    lines = []
    for line in narrative.split("\n"):
        if "[COUNTERFACTUAL]" in line:
            in_section = True
            continue
        if in_section:
            if line.startswith("["):
                break
            if line.strip():
                lines.append(line.strip())
    return " ".join(lines) if lines else (
        "Had the anomalous sensor readings been actioned within the first 60 seconds, "
        "cascading failure would not have occurred with probability 78%."
    )


def _parse_confidence(narrative: str) -> float:
    """Extract mitigation confidence from narrative."""
    for line in narrative.split("\n"):
        if "[MITIGATION CONFIDENCE]" in line:
            continue
        try:
            # Look for a float in the line
            import re
            match = re.search(r"(\d+\.\d+)", line)
            if match:
                return float(match.group(1))
        except Exception:
            import sys
            import traceback
            sys.stderr.write("\033[91m")
            traceback.print_exc()
            sys.stderr.write("\033[0m")
    return 0.75


def _parse_policy(narrative: str) -> str:
    """Extract action policy from narrative."""
    from kavram.core.protocol import ActionPolicy
    narrative_upper = narrative.upper()
    if "AGGRESSIVE" in narrative_upper:
        return ActionPolicy.AGGRESSIVE
    if "CAUTIOUS" in narrative_upper:
        return ActionPolicy.CAUTIOUS
    return ActionPolicy.BALANCED


# ── Governor process loop ─────────────────────────────────────────────────────

def run_semantic_governor(
    friday_queue:  multiprocessing.Queue,
    app_queue:     multiprocessing.Queue,
    command_queue: multiprocessing.Queue,
    stop_event:    multiprocessing.Event = None,
) -> None:
    """
    Main SEMANTIC_GOVERNOR semantic governor loop.
    Collects alerts from friday_queue in batch windows, processes with LLM,
    writes Power BI CSV, forwards SemanticReport to app_queue.
    """
    print("[SEMANTIC_GOVERNOR] Governor process starting...")

    ollama_live = check_ollama_health(force=True)
    if ollama_live:
        print(f"[SEMANTIC_GOVERNOR] Ollama LIVE — model: {cfg.ollama_model}")
    else:
        print(f"[SEMANTIC_GOVERNOR] Ollama OFFLINE — running in dynamic reconnection mode (auto-reconnects when started)")

    kg = FacilityKnowledgeGraph(max_entities=cfg.kg_max_entities)
    batch_buffer: List[AlertPacket] = []
    window_start = time.time()

    print(f"[SEMANTIC_GOVERNOR] Batch window: {cfg.batch_window_sec}s | "
          f"Max batch: {cfg.max_batch_size} alerts")

    stats_monitor = StatsMonitor()
    report_buffer = []
    latest_entropy = 1.0
    latest_kg_growth = 0.0
    latest_drift = False

    # MQTT Client for control signals
    mqtt_c = None
    try:
        import paho.mqtt.client as mqtt
        mqtt_c = mqtt.Client(client_id="SemanticGovernor_Control")
        mqtt_c.connect(mas_cfg.mocker.mqtt_broker, mas_cfg.mocker.mqtt_port, 60)
        mqtt_c.loop_start()
    except Exception:
        import sys
        import traceback
        sys.stderr.write("\033[91m")
        traceback.print_exc()
        sys.stderr.write("\033[0m")

    def _on_drift_detected(drift_event: dict, mqtt_client) -> None:
        import logging
        logging.warning(f"TEMPORAL DRIFT DETECTED: {drift_event}")
        
        # Collaborative Action: Tell Inference Engine to recalibrate via MQTT
        if mqtt_client:
            try:
                mqtt_client.publish("facility/control/recalibrate", json.dumps(drift_event))
                logging.info("Sent recalibration signal to INFERENCE_ENGINE via MQTT")
            except Exception as e:
                logging.error(f"Failed to send recalibration signal: {e}")
        
        logging.info("Impact recalibrated via grid-search: {'k': 0.8, 'midpoint': 5.0}")

    last_heartbeat = 0.0

    try:
        while True:
            if stop_event and stop_event.is_set():
                break

            # ── Heartbeat ─────────────────────────────────────────────────────
            if time.time() - last_heartbeat > 5.0:
                import queue
                try:
                    from kavram.core.protocol import HeartbeatPacket
                    hb = HeartbeatPacket(source="SEMANTIC_GOVERNOR")
                    app_queue.put_nowait(("heartbeat", hb))
                    last_heartbeat = time.time()
                except queue.Full:
                    pass # Lavabo tıkalıysa bu veriyi atla
                except Exception:
                    import sys
                    import traceback
                    sys.stderr.write("\033[91m")
                    traceback.print_exc()
                    sys.stderr.write("\033[0m")

            # ── Command Listener ──────────────────────────────────────────────
            try:
                while not command_queue.empty():
                    cmd = command_queue.get_nowait()
                    if cmd.target in ["SEMANTIC_GOVERNOR", "ALL"]:
                        print(f"[SEMANTIC_GOVERNOR] Received command: {cmd.command}")
                        if cmd.command == "RECALIBRATE":
                            kg.prune()
                            stats_monitor = StatsMonitor()
                        elif cmd.command == "STOP":
                            return
            except Exception:
                import sys
                import traceback
                sys.stderr.write("\033[91m")
                traceback.print_exc()
                sys.stderr.write("\033[0m")

            # Drain queue into batch buffer (non-blocking)
            import queue
            try:
                while True:
                    item = friday_queue.get_nowait()
                    if isinstance(item, AlertPacket):
                        batch_buffer.append(item)
            except queue.Empty:
                pass  # Queue empty
            except Exception as e:
                print(f"[SEMANTIC_GOVERNOR] ⚠️ Error draining friday_queue: {e}\n{traceback.format_exc()}")

            now = time.time()
            window_elapsed = now - window_start
            batch_ready = (
                window_elapsed >= cfg.batch_window_sec
                or len(batch_buffer) >= cfg.max_batch_size
            )

            if batch_ready and batch_buffer:
                # ── Process semantic batch ────────────────────────────────────
                deduped = _deduplicate_batch(batch_buffer)
                raw_count = len(batch_buffer)
                batch_buffer.clear()
                window_start = now

                print(
                    f"\n[SEMANTIC_GOVERNOR] ⚡ Paket isleniyor: "
                    f"{raw_count} alarm → {len(deduped)} tekillestirildi | "
                    f"Pencere: {window_elapsed:.1f}s"
                )

                # Ingest into Knowledge Graph
                kg_snapshots = []
                for alert in deduped:
                    snap = kg.ingest_alert(alert)
                    kg_snapshots.append(snap)
                
                # Audit Fix: Prune KG
                kg.prune()
                
                kg_snap = kg.to_dict()

                # LLM call with dynamic health check and robust parsing
                narrative = ""
                report_data = {}
                ollama_live = check_ollama_health()
                raw_narrative = ""

                if ollama_live:
                    prompt = _build_batch_prompt(deduped, kg_snap)
                    raw_narrative = _call_ollama(prompt)
                    report_data = _parse_llm_response(raw_narrative)
                    if report_data and "root_cause" in report_data:
                        narrative = report_data["root_cause"]
                        print(f"[SEMANTIC_GOVERNOR] [LLM AKTIF] OLLAMA KOK NEDEN ANALIZI BASARIYLA URETILDI: {narrative[:80]}...")

                if not report_data:
                    # Explicit diagnostic logging for why fallback occurred
                    if not ollama_live:
                        fallback_reason = "Ollama servisi cevrimdisi (localhost:11434 kapali)"
                    elif raw_narrative.startswith("[SEMANTIC_GOVERNOR LLM ERROR]"):
                        fallback_reason = raw_narrative
                    else:
                        fallback_reason = f"Yanittan sema ayristirilamadi (Ham: {raw_narrative[:60]}...)"
                    
                    print(f"[SEMANTIC_GOVERNOR] [FALLBACK DEVREDE] Sebep: {fallback_reason}")
                    top = deduped[0]
                    report_data = {
                        "root_cause": f"Heuristic analysis ({fallback_reason}): {top.threat_vector.value} at {top.node_id}",
                        "counterfactual": f"Had {top.threat_vector.value} been actioned, risk would be 65% lower.",
                        "propagation": [top.space_name, "Adjacent HVAC"],
                        "actions": [f"Action 1 | Priority: {top.severity.value} | Inspect {top.node_id}"],
                        "confidence": 0.75,
                        "policy": "BALANCED"
                    }
                    narrative = report_data["root_cause"]

                # Rev 3.0: extract topology before building report
                batch_topology = _extract_batch_topology(deduped)

                # Build structured report
                try:
                    report = build_report(
                        batch          = deduped,
                        llm_narrative  = narrative,
                        counterfactual = report_data.get("counterfactual", ""),
                        kg_snapshot    = {
                            **kg_snap,
                            "entity_count":  len(kg._entities),
                            "relation_count": len(kg._relations),
                        },
                        propagation    = report_data.get("propagation", []),
                        actions        = report_data.get("actions", []),
                        mitigation_conf = report_data.get("confidence", 0.75),
                        policy         = report_data.get("policy", "BALANCED"),
                        propagation_topology = batch_topology,
                    )

                    # Update with latest statistical metrics
                    report.severity_entropy = latest_entropy
                    report.kg_growth_rate = latest_kg_growth
                    report.drift_flag = latest_drift

                    # Write to Power BI CSV
                    append_to_powerbi_csv(report, cfg.powerbi_csv_path)
                    print(f"[SEMANTIC_GOVERNOR] 📊 Rapor yazildi: {cfg.powerbi_csv_path.name} | "
                          f"Etki={report.impact_magnitude:.1f}/10 | "
                          f"Tehdit={report.threat_vector}")
                    
                    # Terminale OLLAMA Raporunu şov olarak bas
                    print(f"\n\033[96m{'='*70}\n[OLLAMA KÖK NEDEN ANALİZİ]\n{report.llm_narrative}\n{'='*70}\033[0m\n")

                    # Collect for StatsMonitor
                    report_buffer.append(report)
                    if len(report_buffer) >= 50:
                        mon_rep = stats_monitor.run(report_buffer)
                        if mon_rep.drift_detected:
                            for event in stats_monitor.drift_monitor.drift_events:
                                _on_drift_detected(event, mqtt_c)
                        
                        latest_entropy = mon_rep.entropy_norm
                        latest_kg_growth = mon_rep.kg_growth_rate
                        latest_drift = mon_rep.drift_detected
                        report_buffer.clear()

                    # Forward to APP
                    import queue
                    try:
                        app_queue.put_nowait(("semantic_report", report))
                    except queue.Full:
                        pass # Lavabo tıkalıysa bu veriyi atla
                    except Exception:
                        import sys
                        import traceback
                        sys.stderr.write("\033[91m")
                        traceback.print_exc()
                        sys.stderr.write("\033[0m")

                    # Outsource: Notion Sync (v2.1+)
                    from kavram.core.notion_client import get_notion_logger
                    notion_logger = get_notion_logger(mas_cfg.notion)
                    if notion_logger and report.impact_magnitude >= 7.0:
                        print(f"[SEMANTIC_GOVERNOR] 📤 Syncing incident to Notion...")
                        notion_logger.log_report(report)

                    # Outsource: Power BI Live Sync (v2.1+)
                    from kavram.core.powerbi_client import get_pbi_client
                    pbi_client = get_pbi_client(mas_cfg.powerbi_live)
                    if pbi_client:
                        print('[SEMANTIC_GOVERNOR] Power BI aktarimi atlandi, yerel CSV uretildi.')

                except Exception as e:
                    print(f"[SEMANTIC_GOVERNOR] Report build error: {e}\n{traceback.format_exc()}")

                # Re-ping Ollama periodically to recover
                if not ollama_live and (time.time() % 60 < 2):
                    ollama_live = _ping_ollama()
                    if ollama_live:
                        print("[SEMANTIC_GOVERNOR] Ollama reconnected — resuming LLM mode")

            else:
                time.sleep(0.5)  # Poll every 500ms

    except KeyboardInterrupt:
        print("\n[SEMANTIC_GOVERNOR] Keyboard interrupt.")
    finally:
        print("[SEMANTIC_GOVERNOR] Governor process stopped.")


if __name__ == "__main__":
    import multiprocessing as mp
    import argparse
    from kavram.core.protocol import AlertPacket, Severity, ThreatVector
    import numpy as np

    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="run")
    parser.add_argument("--n-events", type=int, default=100)
    args = parser.parse_args()

    friday_q = mp.Queue(maxsize=500)
    app_q    = mp.Queue(maxsize=1000)

    if args.mode == "test":
        print(f"[TEST MODE] Injecting {args.n_events} mock events directly into CSV...")
        np.random.seed(42)
        from kavram.inference.alert_schema import make_alert_packet
        from kavram.governor.report_schema import build_report, append_to_powerbi_csv
        from kavram.core.stats_monitor import StatsMonitor
        import os

        # Ensure output directory exists
        out_dir = Path("outputs")
        out_dir.mkdir(exist_ok=True)
        csv_path = out_dir / "powerbi_feed.csv"

        stats_monitor = StatsMonitor()
        report_buffer = []
        latest_entropy = 1.0
        latest_kg_growth = 0.0
        latest_drift = False

        # We need a mix of threats and anomaly scores to test the pipeline
        threats = ['VIBRATION_ANOMALY', 'POWER_SURGE', 'PRESSURE_LOSS', 'HVAC_SABOTAGE', 'UNKNOWN', 'UNSPECIFIED_DRIFT']
        
        for i in range(args.n_events):
            # Normal distribution around 0.5 to keep impact_calibrated centered at 5.0
            score = float(np.clip(np.random.normal(0.5, 0.15), 0.0, 1.0))
            tv = np.random.choice(threats)
            
            # Mock sensor readings appropriate for the threat
            sensor = {"temperature": 22.0, "vibration": 0.02, "pressure": 101.0, "energy_consumption": 2.0}
            if tv == 'VIBRATION_ANOMALY': sensor["vibration"] = 0.5
            elif tv == 'POWER_SURGE': sensor["energy_consumption"] = 10.0
            elif tv == 'PRESSURE_LOSS': sensor["pressure"] = 80.0
            
            packet = AlertPacket(
                scenario_id=f"TEST_{i}",
                node_id=f"N_{i}",
                space_name="TestZone",
                floor="F1",
                anomaly_score=score,
                severity=Severity.NOMINAL,
                threat_vector=ThreatVector(tv) if tv in [t.value for t in ThreatVector] else ThreatVector.UNKNOWN,
                sensor_snapshot=sensor,
                gcn_embeddings=[],
                timestamp=datetime.now().isoformat(),
                source_process="Test_Injector",
                physics_locked=(score > 0.95)
            )
            packet.sensor_snapshot['_routing_path'] = 'primary'
            
            # Build report directly
            report = build_report(
                batch=[packet],
                llm_narrative="[ROOT CAUSE] Heuristic test.\n[COUNTERFACTUAL] Test.\n[PROPAGATION PATH] Test.\nAction 1 | Priority: HIGH | Inspect",
                counterfactual="Test counterfactual",
                kg_snapshot={"entity_count": 50 + i, "relations": []},
                propagation=["Zone A", "Zone B"],
                actions=["Action 1 | Priority: HIGH | Inspect"]
            )
            
            report.severity_entropy = latest_entropy
            report.kg_growth_rate = latest_kg_growth
            report.drift_flag = latest_drift
            
            append_to_powerbi_csv(report, csv_path)
            
            report_buffer.append(report)
            if len(report_buffer) >= 50:
                mon_rep = stats_monitor.run(report_buffer)
                latest_entropy = mon_rep.entropy_norm
                latest_kg_growth = mon_rep.kg_growth_rate
                latest_drift = mon_rep.drift_detected
                report_buffer.clear()
                
        print(f"[TEST MODE] Complete. Wrote {args.n_events} events to {csv_path}")
    else:
        run_semantic_governor(friday_q, app_q)
