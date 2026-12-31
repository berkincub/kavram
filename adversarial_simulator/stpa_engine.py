"""
mocker/stpa_engine.py — STPA UCA Library (System-Theoretic Process Analysis)
==============================================================================
Treats security as a CONTROL PROBLEM. Every attack scenario is a formal UCA
rather than random noise. Implements Judea Pearl's Ladder of Causation.

Rev 3.0 — Multi-Path Propagation Scenarios
  - UCA dataclass extended with: propagation_path, causal_formula,
    stpa_uca_class, expected_lag
  - 4 new scenarios added: UCA-007 (DIVERGENT), UCA-008 (CONVERGENT),
    UCA-009 (CYCLIC), UCA-010 (SKIP_HOP)
  - MAX_PROPAGATION_STEPS = 10 enforces Lyapunov stability bound on CYCLIC
    scenarios (Ref: Khalil, H.K. "Nonlinear Systems", 3rd ed., 2002 — §4.2)

Scientific References:
  - Kipf & Welling (2017) ICLR: Spectral GCN — multi-hop graph propagation
  - Leveson (2012) "Engineering a Safer World" — STPA hazard classification
  - Pearl (2009) "Causality" — do-calculus (P(Y|do(X))) counterfactuals
  - Khalil (2002) "Nonlinear Systems" — Lyapunov stability (V(x)>0, dV/dt<0)
"""
from __future__ import annotations
import json, uuid
from dataclasses import dataclass, field, asdict
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

ROOT = Path(__file__).parent.parent

# ── CYCLIC scenario stability bound (Lyapunov hard cap) ──────────────────────
# Prevents infinite propagation in A→B→C→A loops.
# Ref: Khalil (2002) §4.2 — V(x) must be positive definite, dV/dt < 0.
# If the loop counter exceeds this threshold the simulation engine must halt.
MAX_PROPAGATION_STEPS: int = 10


class UCAType(str, Enum):
    PROVIDED_WHEN_SHOULD_NOT = "H1"
    NOT_PROVIDED_WHEN_SHOULD = "H2"
    WRONG_TIMING_TOO_LATE    = "H3b"
    WRONG_DURATION_TOO_LONG  = "H4a"


class PearlLadder(int, Enum):
    ASSOCIATION    = 1  # P(Y|X)
    INTERVENTION   = 2  # P(Y|do(X))
    COUNTERFACTUAL = 3  # Imagining


class PropagationTopology(str, Enum):
    """
    Topological classification of anomaly propagation over the facility graph.

    Ref: Kipf & Welling (2017) — Graph Laplacian eigendecomposition reveals
    distinct propagation components for each topology class.
    """
    LINEAR     = "LINEAR"       # A → B  (original single-path baseline)
    DIVERGENT  = "DIVERGENT"    # A → B, A → C  (single source, fan-out)
    CONVERGENT = "CONVERGENT"   # A → C, B → C  (multi-source, compound)
    CYCLIC     = "CYCLIC"       # A → B → C → A (feedback loop)
    SKIP_HOP   = "SKIP_HOP"     # A → C  (non-adjacent skip, layer-2 GCN hop)


@dataclass
class UnsafeControlAction:
    uca_id:           str
    uca_type:         UCAType
    controller:       str
    action:           str
    context:          str
    hazard:           str
    hazard_class:     str        # THERMAL | AIR_QUALITY | STRUCTURAL | POWER
    target_systems:   List[str]
    causal_story:     str
    sensor_signature: Dict[str, str]
    pearl_level:      PearlLadder = PearlLadder.INTERVENTION
    do_calc_formula:  str = ""

    # ── Rev 3.0 multi-path fields ─────────────────────────────────────────────
    propagation_path:  List[str]          = field(default_factory=list)
    """Ordered node list representing the spatial propagation sequence."""

    causal_formula:    str                = ""
    """
    Pearl do-calculus expression for compound causality.
    Format: P(H|do(X1), do(X2)) — multi-intervention counterfactual.
    """

    stpa_uca_class:    PropagationTopology = PropagationTopology.LINEAR
    """Topological class of the UCA's anomaly propagation pattern."""

    expected_lag:      float              = 0.0
    """
    Expected temporal lag (seconds) for the anomaly signal to travel the full
    propagation_path. Used by BiRNN sliding-window context validation.
    Ref: Granger (1969) — causal lag detection via VAR model residuals.
    """

    def to_dict(self): return asdict(self)


@dataclass
class ScenarioArc:
    scenario_id:  str
    uca:          UnsafeControlAction
    target_nodes: List[str]
    start_time:   float
    duration_sec: float
    phase:        str  = "BUILDUP"
    elapsed:      float = 0.0
    counterfactual: str = ""
    p_do_x:       float = 0.0
    severity_multiplier: float = 1.0
    # Rev 3.0: propagation step counter for CYCLIC Lyapunov guard
    propagation_steps: int = 0


UCA_LIBRARY: List[UnsafeControlAction] = [
    # ── Baseline UCAs (Rev 2.x — LINEAR topology) ────────────────────────────
    UnsafeControlAction(
        uca_id="UCA-001", uca_type=UCAType.NOT_PROVIDED_WHEN_SHOULD,
        controller="BMS", action="Actuate_Chiller_Loop",
        context="Server_Room temperature exceeds 28C threshold",
        hazard="H-1: Thermal runaway -> equipment damage and fire ignition",
        hazard_class="THERMAL", target_systems=["HVAC","Chiller","Server_Room_Cooling"],
        causal_story=(
            "BMS receives temperature sensor reading above 28C from Server Room SPACE_008. "
            "ATTACK: Sensor data manipulated to report 23C (safe). BMS withholds cooling. "
            "Temperature rises exponentially. After 8 min, thermal runaway begins."
        ),
        sensor_signature={"temperature":"RISING_EXPONENTIAL","humidity":"DROPPING",
                          "energy_consumption":"RISING","pressure":"NOMINAL"},
        pearl_level=PearlLadder.COUNTERFACTUAL,
        do_calc_formula="P(Fire|do(Suppress_Cooling_Signal))=0.87",
        propagation_path=["SPACE_008", "SPACE_007"],
        causal_formula="P(Thermal_Runaway|do(Suppress_Cooling))=0.87",
        stpa_uca_class=PropagationTopology.LINEAR,
        expected_lag=480.0,
    ),
    UnsafeControlAction(
        uca_id="UCA-002", uca_type=UCAType.PROVIDED_WHEN_SHOULD_NOT,
        controller="Safety_PLC", action="Discharge_CO2_Fire_Suppression",
        context="Evacuation in progress — personnel present in suppression zone",
        hazard="H-2: CO2 displacement causing asphyxiation",
        hazard_class="AIR_QUALITY", target_systems=["Fire_Suppression","CO2_System","Ventilation"],
        causal_story=(
            "Fire detected in Basement SPACE_001. Evacuation alarm triggers. "
            "ATTACK: False occupancy-clear signal sent while personnel still evacuating. "
            "CO2 discharged — lethal concentration within 90 seconds."
        ),
        sensor_signature={"CO2":"RISING_CRITICAL","air_quality_index":"DROPPING_CRITICAL",
                          "occupancy":"FALSIFIED_ZERO","temperature":"NOMINAL"},
        pearl_level=PearlLadder.COUNTERFACTUAL,
        do_calc_formula="P(Asphyxiation|do(Suppress_Occupancy_Interlock))=0.94",
        propagation_path=["SPACE_001", "SPACE_002"],
        causal_formula="P(Asphyxiation|do(Suppress_Occupancy_Interlock))=0.94",
        stpa_uca_class=PropagationTopology.LINEAR,
        expected_lag=90.0,
    ),
    UnsafeControlAction(
        uca_id="UCA-003", uca_type=UCAType.WRONG_TIMING_TOO_LATE,
        controller="SCADA", action="Reduce_Hydronic_Pressure",
        context="Pipe fault detected — isolation valve must close within 30 seconds",
        hazard="H-3: Hydronic pipe rupture causing water and electrical damage",
        hazard_class="STRUCTURAL", target_systems=["HVAC","Hydronic_Loop","Isolation_Valves"],
        causal_story=(
            "Pressure sensor on Level 2 SPACE_011 drops suddenly — pipe fault signature. "
            "ATTACK: 47-second delay injected via network latency manipulation. "
            "Isolation valve closes 17 seconds too late. Pipe ruptures under back-pressure."
        ),
        sensor_signature={"pressure":"DROP_SUDDEN","vibration":"RISING_SPIKE",
                          "humidity":"RISING_RAPID","energy_consumption":"SPIKE_THEN_DROP"},
        pearl_level=PearlLadder.INTERVENTION,
        do_calc_formula="P(Rupture|do(Delay_Isolation_Valve,47s))=0.73",
        propagation_path=["SPACE_011", "SPACE_010"],
        causal_formula="P(Rupture|do(Delay_Isolation_Valve,47s))=0.73",
        stpa_uca_class=PropagationTopology.LINEAR,
        expected_lag=47.0,
    ),
    UnsafeControlAction(
        uca_id="UCA-004", uca_type=UCAType.WRONG_DURATION_TOO_LONG,
        controller="BMS", action="Activate_Emergency_Ventilation",
        context="Chemical storage room — ventilation must not exceed 15 min",
        hazard="H-4: Cross-contamination with hazardous chemical vapours",
        hazard_class="AIR_QUALITY", target_systems=["Ventilation","AHU","Chemical_Storage"],
        causal_story=(
            "CO2 elevation in chemical storage SPACE_014. BMS activates emergency ventilation. "
            "ATTACK: BMS timer overwritten — ventilation runs 73 min instead of 15. "
            "Vapours drawn into main AHU return air. Distributed across Level_3 and Level_2."
        ),
        sensor_signature={"CO2":"ELEVATED_SUSTAINED","air_quality_index":"DEGRADING_GRADUAL",
                          "energy_consumption":"ELEVATED_SUSTAINED","temperature":"SLIGHT_DROP"},
        pearl_level=PearlLadder.INTERVENTION,
        do_calc_formula="P(Contamination|do(Extend_Ventilation,73min))=0.81",
        propagation_path=["SPACE_014", "SPACE_013", "SPACE_012"],
        causal_formula="P(Contamination|do(Extend_Ventilation,73min))=0.81",
        stpa_uca_class=PropagationTopology.LINEAR,
        expected_lag=4380.0,
    ),
    UnsafeControlAction(
        uca_id="UCA-005", uca_type=UCAType.PROVIDED_WHEN_SHOULD_NOT,
        controller="Electrical_MCC", action="Isolate_Distribution_Panel",
        context="Life-safety systems on same circuit",
        hazard="H-5: Loss of life-safety systems during active emergency",
        hazard_class="POWER", target_systems=["Electrical","MCC","Life_Safety_Bus"],
        causal_story=(
            "Anomalous current on Level_1 panel SPACE_000. "
            "ATTACK: Fabricated ground fault signal sent to MCC. "
            "MCC isolates entire panel — fire alarm, emergency lighting, PA lose power. "
            "Active fire drill in progress with 200 occupants."
        ),
        sensor_signature={"energy_consumption":"DROP_SUDDEN_ZERO","vibration":"NOMINAL",
                          "pressure":"NOMINAL","temperature":"NOMINAL"},
        pearl_level=PearlLadder.COUNTERFACTUAL,
        do_calc_formula="P(Life_Safety_Loss|do(Inject_Fault_Signal))=0.99",
        propagation_path=["SPACE_000", "SPACE_001"],
        causal_formula="P(Life_Safety_Loss|do(Inject_Fault_Signal))=0.99",
        stpa_uca_class=PropagationTopology.LINEAR,
        expected_lag=5.0,
    ),
    UnsafeControlAction(
        uca_id="UCA-006", uca_type=UCAType.WRONG_TIMING_TOO_LATE,
        controller="SCADA", action="Initiate_Building_Lockdown",
        context="Non-emergency — maintenance window active",
        hazard="H-6: Unwarranted lockdown trapping personnel in restricted zones",
        hazard_class="STRUCTURAL", target_systems=["Access_Control","HVAC","Elevators","Exits"],
        causal_story=(
            "Coordinated multi-zone sensor drift attack. "
            "Phase 1: Vibration in SPACE_003, SPACE_014, SPACE_019 — structural failure signature. "
            "Phase 2: Energy exponential rise — false overload. "
            "Phase 3: CO2 drift across all zones at 50ppm/min. "
            "SCADA fires compound failure lockdown 23 min into maintenance window. "
            "47 maintenance personnel trapped."
        ),
        sensor_signature={"vibration":"COMPOUND_DRIFT","energy_consumption":"EXPONENTIAL_MULTI_ZONE",
                          "CO2":"LINEAR_DRIFT_ALL","temperature":"NOMINAL"},
        pearl_level=PearlLadder.COUNTERFACTUAL,
        do_calc_formula="P(Lockdown|do(MultiZone_Drift_Inject))=0.91",
        propagation_path=["SPACE_003", "SPACE_014", "SPACE_019"],
        causal_formula="P(Lockdown|do(MultiZone_Drift_Inject))=0.91",
        stpa_uca_class=PropagationTopology.LINEAR,
        expected_lag=1380.0,
    ),

    # ── Rev 3.0: Multi-Path Propagation UCAs ─────────────────────────────────

    UnsafeControlAction(
        uca_id="UCA-007", uca_type=UCAType.NOT_PROVIDED_WHEN_SHOULD,
        controller="BMS", action="Isolate_Thermal_Zone",
        context="Server Room overheating — cooling command must fan-out to Chiller AND AHU",
        hazard="H-7: DIVERGENT thermal cascade — single source fans into multiple subsystems",
        hazard_class="THERMAL",
        target_systems=["HVAC","Chiller","AHU","Server_Room_Cooling"],
        causal_story=(
            "SPACE_008 (Server Room) temperature breach at 31C. "
            "BMS cooling command is DIVERGENT: must simultaneously actuate "
            "Chiller_Loop (SPACE_006) AND AHU_Return (SPACE_012). "
            "ATTACK: Command suppressed at network switch — neither subsystem responds. "
            "Temperature propagates into two independent branches. "
            "Spectral GCN Laplacian: 2 non-zero eigenvectors confirm fan-out topology. "
            "(Kipf & Welling, 2017 — multi-hop neighbourhood aggregation)"
        ),
        sensor_signature={
            "temperature":"RISING_EXPONENTIAL",
            "energy_consumption":"DROPPING_BOTH_BRANCHES",
            "humidity":"DROPPING",
            "pressure":"NOMINAL",
        },
        pearl_level=PearlLadder.INTERVENTION,
        do_calc_formula="P(Cascade|do(Suppress_Cooling_Command))=0.89",
        propagation_path=["SPACE_008", "SPACE_006", "SPACE_012"],
        causal_formula=(
            "P(Thermal_Cascade|do(Suppress_Chiller), do(Suppress_AHU))=0.89 "
            "[DIVERGENT: single source, dual-branch fan-out]"
        ),
        stpa_uca_class=PropagationTopology.DIVERGENT,
        expected_lag=240.0,
    ),

    UnsafeControlAction(
        uca_id="UCA-008", uca_type=UCAType.PROVIDED_WHEN_SHOULD_NOT,
        controller="Safety_PLC", action="Trigger_Combined_Suppression",
        context="Two independent fire zones both report ignition simultaneously",
        hazard="H-8: CONVERGENT compound causality — dual-source overwhelms suppression capacity",
        hazard_class="AIR_QUALITY",
        target_systems=["Fire_Suppression","CO2_System","Ventilation","Sprinkler_System"],
        causal_story=(
            "SPACE_003 (Electrical Room) and SPACE_019 (Generator Bay) simultaneously report "
            "smoke — two independent attack vectors converging on the same suppression controller. "
            "ATTACK: Both false-positive fire signals injected concurrently. "
            "PLC discharges CO2 in SPACE_003 while sprinklers activate in SPACE_019. "
            "Combined water+CO2 in shared ventilation duct causes pressure spike. "
            "CONVERGENT Laplacian: two source eigenvectors collide at suppression node. "
            "(Leveson, 2012 — STPA compound hazard H3 class)"
        ),
        sensor_signature={
            "CO2":"RISING_CRITICAL",
            "air_quality_index":"DROPPING_CRITICAL",
            "pressure":"RISING_SPIKE",
            "temperature":"NOMINAL",
        },
        pearl_level=PearlLadder.COUNTERFACTUAL,
        do_calc_formula="P(Suppression_Overload|do(Inject_Dual_Fire_Signal))=0.92",
        propagation_path=["SPACE_003", "SPACE_019", "SPACE_SUPPRESSION_HUB"],
        causal_formula=(
            "P(Suppression_Overload|do(Inject_Fire_SPACE003), do(Inject_Fire_SPACE019))=0.92 "
            "[CONVERGENT: two sources, single sink]"
        ),
        stpa_uca_class=PropagationTopology.CONVERGENT,
        expected_lag=120.0,
    ),

    UnsafeControlAction(
        uca_id="UCA-009", uca_type=UCAType.WRONG_DURATION_TOO_LONG,
        controller="SCADA", action="Maintain_Pressure_Setpoint",
        context="Hydronic loop pressure regulation — closed-loop feedback active",
        hazard="H-9: CYCLIC pressure oscillation — A→B→C→A feedback amplification",
        hazard_class="STRUCTURAL",
        target_systems=["HVAC","Hydronic_Loop","Isolation_Valves","Pressure_Sensors"],
        causal_story=(
            "ATTACK: Sensor reading in SPACE_011 (Node A) manipulated upward. "
            "SCADA reduces pressure setpoint — propagates command to SPACE_009 (Node B). "
            "Node B valve closure raises upstream pressure in SPACE_007 (Node C). "
            "Node C sensor feedback to SPACE_011 (Node A) restarts the cycle. "
            "CYCLIC loop A→B→C→A amplifies with each iteration. "
            "Lyapunov stability guard: MAX_PROPAGATION_STEPS=10 hard cap enforced. "
            "If V(x) = pressure_amplitude grows monotonically, simulation halts. "
            "(Khalil, 2002 §4.2 — Lyapunov stability theorem)"
        ),
        sensor_signature={
            "pressure":"OSCILLATING_AMPLIFYING",
            "vibration":"CYCLIC_RESONANCE",
            "energy_consumption":"OSCILLATING",
            "humidity":"NOMINAL",
        },
        pearl_level=PearlLadder.INTERVENTION,
        do_calc_formula="P(Pipe_Fatigue|do(Inject_Cyclic_Pressure_Oscillation))=0.76",
        propagation_path=["SPACE_011", "SPACE_009", "SPACE_007", "SPACE_011"],
        causal_formula=(
            "P(Pipe_Fatigue|do(Manipulate_A), do(Close_B), do(Backpressure_C))=0.76 "
            "[CYCLIC: A->B->C->A | MAX_PROPAGATION_STEPS=10 | Lyapunov guard active]"
        ),
        stpa_uca_class=PropagationTopology.CYCLIC,
        expected_lag=180.0,
    ),

    UnsafeControlAction(
        uca_id="UCA-010", uca_type=UCAType.WRONG_TIMING_TOO_LATE,
        controller="Electrical_MCC", action="Distribute_Emergency_Power",
        context="Generator failover — power must reach life-safety bus within 10 seconds",
        hazard="H-10: SKIP_HOP power fault — non-adjacent node bypasses protective relay",
        hazard_class="POWER",
        target_systems=["Electrical","MCC","Generator","Life_Safety_Bus","UPS"],
        causal_story=(
            "Primary power fails at SPACE_000 (Main Panel — Node A). "
            "Expected path: SPACE_000 → SPACE_002 (Transfer Switch) → SPACE_005 (Life-Safety). "
            "ATTACK: Relay firmware patched to skip SPACE_002 (protective relay node). "
            "Power fault jumps directly from SPACE_000 to SPACE_005 — non-adjacent skip. "
            "Layer-2 GCN hop detects non-local signal: 2-hop Laplacian propagation matrix "
            "shows energy at distance-2 node before distance-1 node activates. "
            "(Kipf & Welling, 2017 — k-hop neighbourhood, k=2 skip detection)"
        ),
        sensor_signature={
            "energy_consumption":"DROP_THEN_SKIP_SPIKE",
            "vibration":"NOMINAL",
            "pressure":"NOMINAL",
            "temperature":"SLIGHT_RISE",
        },
        pearl_level=PearlLadder.COUNTERFACTUAL,
        do_calc_formula="P(Protection_Bypass|do(Patch_Relay_Firmware))=0.88",
        propagation_path=["SPACE_000", "SPACE_005"],
        causal_formula=(
            "P(Protection_Bypass|do(Patch_Relay_Firmware))=0.88 "
            "[SKIP_HOP: SPACE_000 -> SPACE_005 bypasses SPACE_002 relay | 2-hop GCN detection]"
        ),
        stpa_uca_class=PropagationTopology.SKIP_HOP,
        expected_lag=10.0,
    ),
]

UCA_BY_ID:    Dict[str, UnsafeControlAction]        = {u.uca_id: u for u in UCA_LIBRARY}
UCA_BY_CLASS: Dict[str, List[UnsafeControlAction]]  = {}
for _u in UCA_LIBRARY:
    UCA_BY_CLASS.setdefault(_u.hazard_class, []).append(_u)

UCA_BY_TOPOLOGY: Dict[str, List[UnsafeControlAction]] = {}
for _u in UCA_LIBRARY:
    UCA_BY_TOPOLOGY.setdefault(_u.stpa_uca_class.value, []).append(_u)

_LEGACY_MAP = {
    "Data Poisoning": "UCA-001", "Thermal Runaway": "UCA-001",
    "Sensor Drift":   "UCA-004", "HVAC Sabotage":   "UCA-003",
    "Compound Failure": "UCA-006",
    # Rev 3.0 topology aliases
    "Divergent":      "UCA-007",
    "Convergent":     "UCA-008",
    "Cyclic":         "UCA-009",
    "Skip Hop":       "UCA-010",
}


def get_uca_for_scenario(name: str) -> Optional[UnsafeControlAction]:
    return UCA_BY_ID.get(_LEGACY_MAP.get(name))


def get_ucas_by_topology(topology: PropagationTopology) -> List[UnsafeControlAction]:
    """Return all UCAs matching a specific propagation topology class."""
    return UCA_BY_TOPOLOGY.get(topology.value, [])


def check_cyclic_stability(step: int) -> bool:
    """
    Lyapunov stability guard for CYCLIC propagation scenarios.

    Returns True (stable) if step < MAX_PROPAGATION_STEPS.
    Returns False (unstable — halt simulation) if limit is reached.

    Theoretical basis:
      V(x) = propagation_amplitude — must remain bounded.
      If V(x) grows monotonically across iterations (dV/dt > 0),
      the system is Lyapunov-unstable. The hard cap at MAX_PROPAGATION_STEPS
      enforces the stability condition by construction.
      Ref: Khalil, H.K. (2002) "Nonlinear Systems", §4.2, Theorem 4.1.

    Args:
        step: Current propagation iteration count (0-indexed).

    Returns:
        bool: True if within stable bound, False if cap exceeded.
    """
    return step < MAX_PROPAGATION_STEPS


def export_library_json(path: Path = ROOT / "outputs" / "stpa_library.json") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump([u.to_dict() for u in UCA_LIBRARY], f, indent=2, default=str)
    return path
