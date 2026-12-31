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
import time
from datetime import datetime
from multiprocessing import Queue
from typing import Dict, Optional, Tuple

from kavram.core.protocol import AlertPacket, MitigationCmd, Severity, ThreatVector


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
        "ALERT_MAINTENANCE_CREW",        "FACILITY",    "Unspecified threat drift. Dispatch maintenance for manual inspection."
    ),
}


class PhysicalMitigator:
    """
    Autonomous mitigation engine. Called by INFERENCE_ENGINE engine after each
    AlertPacket is emitted for CRITICAL/HIGH severity alerts.
    """

    def __init__(self, cooldown_sec: float = 60.0, mqtt_client=None):
        self._cooldown   = cooldown_sec
        self._last_act:  Dict[str, float] = {}  # node_id → last_action_timestamp
        self._mqtt       = mqtt_client
        self._critical_events = []
        self._doomsday_triggered = False

    def should_mitigate(self, node_id: str) -> bool:
        """Debounce: prevent re-triggering the same node within cooldown window."""
        last = self._last_act.get(node_id, 0.0)
        return (time.time() - last) > self._cooldown

    def mitigate(
        self,
        alert: AlertPacket,
        app_queue: Optional[Queue] = None,
    ) -> Optional[MitigationCmd]:
        """
        Determine and execute appropriate mitigation for an AlertPacket.
        Returns MitigationCmd if action was taken, None if debounced.
        """
        if alert.severity not in (Severity.CRITICAL, Severity.HIGH):
            return None
            
        now = time.time()
        
        # DOOMSDAY PROTOCOL CHECK
        if alert.severity == Severity.CRITICAL:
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
                    try:
                        self._mqtt.publish("facility/mitigation", json.dumps(cmd.to_dict()), qos=1)
                    except Exception: pass
                
                if app_queue:
                    try:
                        app_queue.put_nowait(("mitigate", cmd))
                    except Exception: pass
                    
                return cmd

        if not self.should_mitigate(alert.node_id):
            return None

        # OPERASYON 3: BAĞIŞIKLIK SİSTEMİ KILL-SWITCH (Fiziksel Blokaj - SQLite Flags)
        try:
            from kavram.defender.backend.db import get_system_flag
            if get_system_flag("safe_mode") == 1:
                print(f"[MITIGATOR] 🛑 EMERGENCY_SAFE_MODE AKTİF! {alert.node_id} için otonom izolasyon komutu engellendi.")
                return None
        except Exception as db_err:
            print(f"[MITIGATOR] ⚠️ Failed to query safe_mode flag: {db_err}")


        # Look up mitigation matrix — try exact match then fallback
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

        # Publish to MQTT for physical actuator integration
        if self._mqtt:
            try:
                payload = {
                    "node_id":  cmd.node_id,
                    "action":   cmd.action,
                    "system":   cmd.system,
                    "severity": cmd.severity,
                    "reason":   cmd.reason,
                    "timestamp": cmd.timestamp,
                }
                self._mqtt.publish("facility/mitigation", json.dumps(payload), qos=1)
            except Exception as e:
                print(f"[MITIGATOR] MQTT publish failed: {e}")

        # Forward to APP queue for display
        if app_queue:
            try:
                app_queue.put_nowait(("mitigate", cmd))
            except Exception:
                pass  # Queue full — non-critical, APP polls independently

        print(
            f"[MITIGATOR] 🔧 AUTO-MITIGATE | {cmd.node_id} | "
            f"{cmd.action} | {cmd.system} | {cmd.severity}"
        )
        return cmd
