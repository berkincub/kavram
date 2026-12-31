"""
mocker/causal_sequencer.py — Judea Pearl Causal Story Builder
=============================================================
Implements Pearl's Ladder of Causation to build realistic, logically-
sequenced physical failure narratives for each STPA UCA.

Level 1 (Association):  What sensors correlate with this UCA?
Level 2 (Intervention): If we do(X), what Y results? — inject attack
Level 3 (Counterfactual): Had X not occurred, Y would not have happened.
"""
from __future__ import annotations
import math, random, time
from dataclasses import dataclass
from typing import Dict, List, Tuple
from .stpa_engine import UnsafeControlAction, ScenarioArc, PearlLadder


@dataclass
class SensorDelta:
    """How to perturb a sensor channel at a given elapsed time."""
    channel: str
    mode:    str     # LINEAR | EXPONENTIAL | SPIKE | PLATEAU | ZERO | DRIFT
    params:  Dict    # mode-specific params


def build_deltas_for_uca(uca: UnsafeControlAction, elapsed: float) -> Dict[str, float]:
    """
    Given a UCA and elapsed time (seconds since scenario start), compute
    the sensor perturbation deltas to apply to the baseline reading.

    This is the core of Pearl's INTERVENTION layer:
        For each sensor channel, compute  delta_y = f(do(action), elapsed)
    """
    sig  = uca.sensor_signature
    out: Dict[str, float] = {}

    for channel, pattern in sig.items():
        match pattern:
            case "RISING_EXPONENTIAL":
                out[channel] = 10.0 + 2.5 * math.exp(elapsed * 0.15)
            case "DROPPING":
                out[channel] = -0.5 * elapsed
            case "RISING_RAPID":
                out[channel] = 1.5 * elapsed
            case "RISING_SPIKE":
                out[channel] = random.uniform(0.3, 0.8) * elapsed
            case "DROP_SUDDEN":
                out[channel] = -80.0 if elapsed > 2 else -elapsed * 20.0
            case "RISING_CRITICAL":
                out[channel] = 400.0 * math.log1p(elapsed * 0.5)
            case "DROPPING_CRITICAL":
                out[channel] = -30 * math.log1p(elapsed * 0.2)
            case "ELEVATED_SUSTAINED":
                out[channel] = 120.0 + random.gauss(0, 5)
            case "DEGRADING_GRADUAL":
                out[channel] = -elapsed * 0.5
            case "SLIGHT_DROP":
                out[channel] = -0.05 * elapsed
            case "DROP_SUDDEN_ZERO":
                out[channel] = -100.0 if elapsed > 2 else 0.0
            case "COMPOUND_DRIFT":
                out[channel] = elapsed * 0.1 + math.sin(elapsed * 0.3) * 0.5
            case "EXPONENTIAL_MULTI_ZONE":
                out[channel] = 0.5 * math.exp(elapsed * 0.05)
            case "LINEAR_DRIFT_ALL":
                out[channel] = elapsed * 0.8
            case "SPIKE_THEN_DROP":
                if elapsed < 10:
                    out[channel] = elapsed * 0.5
                else:
                    out[channel] = max(0, 5.0 - (elapsed - 10) * 0.3)
            case "FALSIFIED_ZERO":
                out[channel] = -100.0   # Force reading to near-zero
            case _:
                out[channel] = 0.0      # NOMINAL — no perturbation

    return out


def compute_counterfactual(arc: ScenarioArc) -> Tuple[str, float]:
    """
    Pearl Ladder Level 3: Counterfactual reasoning.
    Returns (narrative_string, p_do_x) after a scenario completes.

    Logic: "Had the attacker NOT performed action X at time T,
           the hazard Y would NOT have occurred with probability P."
    """
    uca = arc.uca
    # Extract probability from do_calc_formula string, e.g. "P(Fire|do(...))=0.87"
    try:
        p_val = float(uca.do_calc_formula.split("=")[-1])
    except Exception:
        p_val = 0.75

    narrative = (
        f"COUNTERFACTUAL ANALYSIS [Pearl Level 3]\n"
        f"Scenario: {arc.scenario_id}\n"
        f"UCA: {uca.uca_id} — {uca.action}\n"
        f"Causal Formula: {uca.do_calc_formula}\n\n"
        f"Had the attacker NOT executed '{uca.action}' at T+0, the hazard "
        f"'{uca.hazard}' would NOT have materialized with probability {p_val:.2%}.\n\n"
        f"Intervention Point: The {uca.controller} would have maintained "
        f"nominal control authority over {', '.join(uca.target_systems)}.\n"
        f"Expected state: All sensor channels within safe operating bounds.\n"
        f"Actual state: {', '.join(f'{k}={v}' for k,v in uca.sensor_signature.items())}\n\n"
        f"Root Cause: {uca.causal_story[:200]}..."
    )
    return narrative, p_val


def get_phase(elapsed: float, duration: float) -> str:
    """Map elapsed time to scenario phase label."""
    ratio = elapsed / max(duration, 1)
    if ratio < 0.2:   return "BUILDUP"
    if ratio < 0.6:   return "PEAK"
    if ratio < 0.85:  return "DECAY"
    return "RESOLVED"
