"""
acps_v5/mitigator.py — Autonomous Physical Mitigation Engine
============================================================
INFERENCE_ENGINE physically responds to confirmed anomalies with predefined
mitigation actions mapped to threat vectors.

Mitigation actions are:
  - Logged to a MitigationCmd record
  - Published to "facility/mitigation" MQTT topic
  - Forwarded to APP via the app_queue for visual confirmation
  - Debounced per-node to prevent actuation storms
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime
from multiprocessing import Queue
from typing import Dict, Optional, Tuple

from kavram.core.protocol import AlertPacket, MitigationCmd, Severity, ThreatVector

logger = logging.getLogger(__name__)
from kavram.core.config import mas_cfg, mqtt_actuation_allowed
cfg = mas_cfg.acps_v5


# ── Mitigation Action Matrix ──────────────────────────────────────────────────
# Maps (ThreatVector, Severity) → (action, system, description)

_MITIGATION_MATRIX: Dict[Tuple[str, str], Tuple[str, str, str]] = {
    (ThreatVector.THERMAL_RUNAWAY,   Severity.CRITICAL): (
        "ACTIVATE_EMERGENCY_COOLING",    "HVAC",        "Emergency chiller loop activated. Reduce supply air temperature to 12°C."
    ),
    (ThreatVector.THERMAL_RUNAWAY,   Severity.HIGH): (
        "BOOST_COOLING_CAPACITY",        "HVAC",        "Increase cooling capacity to 150% for 10 minutes."
    ),
    (ThreatVector.CO2_ACCUMULATION,  Severity.CRITICAL): (
        "TRIGGER_EMERGENCY_VENTILATION", "Ventilation", "Purge mode: 100% outside air. Activate CO2 exhaust fans."
    ),
    (ThreatVector.CO2_ACCUMULATION,  Severity.HIGH): (
        "INCREASE_VENTILATION_RATE",     "Ventilation", "Increase AHU fresh air intake to 80%."
    ),
    (ThreatVector.HVAC_SABOTAGE,     Severity.CRITICAL): (
        "ISOLATE_HVAC_ZONE",             "HVAC",        "Close isolation dampers. Switch to backup AHU. Alert MEP team."
    ),
    (ThreatVector.PRESSURE_LOSS,     Severity.CRITICAL): (
        "CLOSE_ISOLATION_VALVE",         "MEP",         "Close zone isolation valve. Activate pressure equalisation bypass."
    ),
    (ThreatVector.PRESSURE_LOSS,     Severity.HIGH): (
        "REDUCE_SYSTEM_PRESSURE",        "MEP",         "Throttle supply pump to 60% capacity. Monitor pressure trend."
    ),
    (ThreatVector.VIBRATION_ANOMALY, Severity.CRITICAL): (
        "SHUTDOWN_AFFECTED_MACHINERY",   "MEP",         "Emergency stop rotating equipment in affected zone. Alert structural engineer."
    ),
    (ThreatVector.POWER_SURGE,       Severity.CRITICAL): (
        "ISOLATE_DISTRIBUTION_PANEL",    "Electrical",  "Open main breaker. Switch critical loads to UPS/generator."
    ),
    (ThreatVector.POWER_SURGE,       Severity.HIGH): (
        "SHED_NON_CRITICAL_LOADS",       "Electrical",  "Disable non-critical circuits. Monitor current draw."
    ),
    (ThreatVector.COMPOUND_FAILURE,  Severity.CRITICAL): (
        "INITIATE_BUILDING_SAFE_MODE",   "ALL",         "Multi-system failure. Activate building safe mode. Notify emergency services."
    ),
    (ThreatVector.UNSPECIFIED_DRIFT, Severity.CRITICAL): (
        "RESTRICT_ZONE_AIRFLOW_AND_SEAL", "HVAC",       "Critical unspecified drift detected. Restrict zone airflow to 30% and seal inter-zone fire dampers to prevent airway propagation."
    ),
    (ThreatVector.UNSPECIFIED_DRIFT, Severity.HIGH): (
        "PROACTIVE_AIRWAY_ISOLATION",    "HVAC",        "High drift detected. Throttle ventilation dampers and initiate active cross-sensor diagnostic sweep."
    ),
}


class PhysicalMitigator:
    """
    Autonomous mitigation engine. Called by INFERENCE_ENGINE engine after each
    AlertPacket is emitted for CRITICAL/HIGH severity alerts.
    """

    def __init__(self, cooldown_sec: float = 30.0, mqtt_client=None):
        self._cooldown   = cooldown_sec
        self._last_act:  Dict[str, float] = {}  # node_id -> last_action_timestamp
        self._mqtt       = mqtt_client
        self._critical_events = []
        self._doomsday_triggered = False
        self._adjacency_map: Dict[str, list] = self._load_adjacency_map()

    def _load_adjacency_map(self) -> Dict[str, list]:
        """Loads GCN spatial adjacency to enable immediate multi-zone airway containment."""
        from kavram.core.config import SESSION_OUTPUTS_DIR
        adj_map = {}
        try:
            import numpy as np
            import json
            nodes_file = SESSION_OUTPUTS_DIR / "mapped_nodes.json"
            adj_file   = SESSION_OUTPUTS_DIR / "adjacency_matrix.npy"
            if nodes_file.exists() and adj_file.exists():
                with open(nodes_file, "r", encoding="utf-8") as f:
                    node_list = json.load(f)
                A = np.load(adj_file)
                for idx, nid in enumerate(node_list):
                    neighbors = [node_list[j] for j, val in enumerate(A[idx]) if val > 0 and j != idx]
                    adj_map[nid] = neighbors
        except Exception:
            pass
        return adj_map

    def should_mitigate(self, node_id: str) -> bool:
        """Debounce: prevent re-triggering the same node within cooldown window."""
        last = self._last_act.get(node_id, 0.0)
        return (time.time() - last) > self._cooldown

    def _mqtt_publish_allowed(self) -> bool:
        return mqtt_actuation_allowed(mas_cfg.mocker.mqtt_broker)

    def mitigate(
        self,
        alert: AlertPacket,
        app_queue: Optional[Queue] = None,
    ) -> Optional[MitigationCmd]:
        """
        Determine and execute appropriate mitigation for an AlertPacket.
        Returns MitigationCmd if action was taken, None if debounced or in safe_mode.
        """
        # Eşik ve Şiddet Filtresi: CRITICAL / HIGH şiddet veya anomali skoru >= 0.40
        if alert.severity not in (Severity.CRITICAL, Severity.HIGH) and getattr(alert, "anomaly_score", 0.0) < 0.40:
            print(f"[MITIGATOR] [ENGEL: ESIK_YETERSIZ] {alert.node_id} icin eylem engellendi: Severity={alert.severity.value}, Skor={getattr(alert, 'anomaly_score', 0.0):.2f} < 0.40")
            return None

        # OPERASYON 3: BAGISIKLIK SISTEMI KILL-SWITCH (Evrensel Guvenlik Kilidi)
        # Doomsday dahil tum otonom fiziksel aksiyonlari durdurur.
        from kavram.defender.backend.db import resolve_safe_mode
        if resolve_safe_mode():
            print(f"[MITIGATOR] [SAFE_MODE] SAFE_MODE AKTIF! {alert.node_id} icin otonom aksiyon engellendi.")
            return None

        if self._mqtt and not self._mqtt_publish_allowed():
            logger.warning("Physical actuation suppressed: MQTT publish boundary denied")
            return None

        now = time.time()
        
        # DOOMSDAY PROTOCOL CHECK
        if getattr(cfg, "benchmark_mode", False):
            if not getattr(self, "_doomsday_suppress_logged", False):
                print("[MITIGATOR] [BENCHMARK] Doomsday Protocol suppressed in benchmark mode.")
                self._doomsday_suppress_logged = True
        elif alert.severity == Severity.CRITICAL:
            self._critical_events = [t for t in self._critical_events if now - t < 60.0]
            self._critical_events.append(now)
            
            if len(self._critical_events) >= 3 and not self._doomsday_triggered:
                self._doomsday_triggered = True
                print(f"\n\033[91m{'='*70}\n[!!!] PROTOCOL OMEGA INITIATED: DOOMSDAY CONTAINMENT\n[!!!] MULTIPLE CRITICAL BREACHES DETECTED. SEALING BLAST DOORS. PURGING HVAC.\n{'='*70}\033[0m\n")
                
                cmd = MitigationCmd(
                    node_id   = "ALL_FACILITY",
                    action    = "DOOMSDAY_CONTAINMENT",
                    system    = "ALL",
                    severity  = Severity.CRITICAL,
                    reason    = "Protocol Omega: Çoklu kritik ihlal. Tesis izolasyonu ve güç kesintisi aktif.",
                    timestamp = datetime.now().isoformat(),
                    auto      = True,
                )
                
                if self._mqtt:
                    if not self._mqtt_publish_allowed():
                        logger.warning("Physical actuation suppressed before MQTT publish")
                        return None
                    try:
                        self._mqtt.publish("facility/mitigation", json.dumps(cmd.to_dict()), qos=1)
                    except Exception as mqtt_err:
                        logger.error("Failed to publish mitigation command: %s", mqtt_err)
                
                if app_queue:
                    try:
                        app_queue.put_nowait(("mitigate", cmd))
                    except Exception as queue_err:
                        logger.error("Failed to queue mitigation command: %s", queue_err)
                    
                return cmd

        # Hayati gaz ve termal tehlikelerde (CO2 / Yangın) 30s debounce ölümcül olacağından cooldown bypass edilir!
        is_life_safety_critical = (
            alert.threat_vector in (ThreatVector.CO2_ACCUMULATION, ThreatVector.THERMAL_RUNAWAY)
            and alert.severity == Severity.CRITICAL
        )

        if not is_life_safety_critical:
            if not self.should_mitigate(alert.node_id):
                last_t = self._last_act.get(alert.node_id, 0.0)
                elapsed = time.time() - last_t
                print(f"[MITIGATOR] [ENGEL: COOLDOWN] {alert.node_id} icin aksiyon beklemede: Son eylemden beri {elapsed:.1f}s gecti (Gereken: {self._cooldown}s)")
                return None
        else:
            print(f"[MITIGATOR] [LIFE_SAFETY_BYPASS] {alert.node_id} icin {alert.threat_vector.value} kritik tehlikesi: Cooldown bypass edildi!")

        # Look up mitigation matrix - try exact match then fallback
        key = (alert.threat_vector, alert.severity)
        fallback = (alert.threat_vector, Severity.HIGH)
        generic  = (ThreatVector.UNSPECIFIED_DRIFT, Severity.CRITICAL)
        action, system, reason = (
            _MITIGATION_MATRIX.get(key)
            or _MITIGATION_MATRIX.get(fallback)
            or _MITIGATION_MATRIX[generic]
        )

        cmd = MitigationCmd(
            node_id   = alert.node_id,
            action    = action,
            system    = system,
            severity  = alert.severity,
            reason    = reason,
            timestamp = datetime.now().isoformat(),
            auto      = True,
        )

        self._last_act[alert.node_id] = time.time()

        # Publish primary mitigation to MQTT
        if self._mqtt:
            if not self._mqtt_publish_allowed():
                logger.warning("Physical actuation suppressed before MQTT publish")
                return None
            try:
                self._mqtt.publish("facility/mitigation", json.dumps(cmd.to_dict()), qos=1)
            except Exception as e:
                print(f"[MITIGATOR] MQTT publish failed: {e}")

        # Forward to APP queue
        if app_queue:
            try:
                app_queue.put_nowait(("mitigate", cmd))
            except Exception:
                pass

        print(
            f"[MITIGATOR] AUTO-MITIGATE | {cmd.node_id} | "
            f"{cmd.action} | {cmd.system} | {cmd.severity}"
        )

        # ── MULTI-ZONE AIRWAY CONTAINMENT (Topological Fire Damper Interlock) ───
        # When thermal runaway or toxic gas is detected, seal all 1-hop connecting dampers
        is_airborne_or_thermal = alert.threat_vector in (
            ThreatVector.THERMAL_RUNAWAY,
            ThreatVector.CO2_ACCUMULATION,
            ThreatVector.HVAC_SABOTAGE,
            ThreatVector.COMPOUND_FAILURE,
            ThreatVector.UNSPECIFIED_DRIFT
        )
        if is_airborne_or_thermal and alert.severity == Severity.CRITICAL:
            neighbors = self._adjacency_map.get(alert.node_id, [])
            if not neighbors:
                # Spatial heuristic fallback if matrix not loaded yet
                num_idx = int(alert.node_id.split("_")[-1]) if "_" in alert.node_id else 0
                neighbors = [f"SPACE_{(num_idx+1)%20:03d}", f"SPACE_{(num_idx-1)%20:03d}"]

            for neighbor_node in neighbors[:3]:
                d_cmd = MitigationCmd(
                    node_id   = neighbor_node,
                    action    = "CLOSE_FIRE_DAMPER_INTERLOCK",
                    system    = "HVAC",
                    severity  = alert.severity,
                    reason    = f"Topolojik yayılımı engellemek için {alert.node_id} komşusu {neighbor_node} yangın ve duman damperi kilitlendi.",
                    timestamp = datetime.now().isoformat(),
                    auto      = True,
                )
                if self._mqtt:
                    if not self._mqtt_publish_allowed():
                        logger.warning("Physical actuation suppressed before MQTT publish")
                        return None
                    try:
                        self._mqtt.publish("facility/mitigation", json.dumps(d_cmd.to_dict()), qos=1)
                    except Exception as mqtt_err:
                        logger.error("Failed to publish containment command: %s", mqtt_err)
                if app_queue:
                    try:
                        app_queue.put_nowait(("mitigate", d_cmd))
                    except Exception as queue_err:
                        logger.error("Failed to queue containment command: %s", queue_err)
            
            print(f"[MITIGATOR] [IZOLASYON] COKLU BOLGE KANAL IZOLASYONU | {alert.node_id} komsusu damperler muhurlendi: {neighbors[:3]}")

        return cmd
