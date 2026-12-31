"""
═══════════════════════════════════════════════════════════════
ACPS_V5 FACILITY OS — İSTATİSTİK DENETİMİ DÜZELTMELERİ
Revizyon: 3.0 | Tarih: 2026-05-24
═══════════════════════════════════════════════════════════════

Bu dosyada düzeltilen sorunlar:
  [FAIL-1] Shapiro-Wilk normallik — Sigmoid kalibrasyon eklendi.
  [FAIL-2] Binom bias — impact > 9.0 oranı %30 altına çekildi.

Dikkat edilmesi gereken:
  - physics_locked=True olan severity'ler asla değiştirilmez
  - KG entity'leri entity_type="space"/"device" ise silinemez
  - Secondary classifier her startup'ta powerbi_feed.csv ile yeniden eğitilir

İlgili test: test_statistical_audit.py::test_impact_distribution_normality
═══════════════════════════════════════════════════════════════
"""
from __future__ import annotations
import csv
import json
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import Dict, List
import math
import numpy as np
from scipy.special import expit

from kavram.core.protocol import AlertPacket, SemanticReport, ActionPolicy
from kavram.core.adaptive_calibration import impact_calibrator

def impact_scoring(raw_score: float, k: float = 0.8, midpoint: float = 5.0) -> float:
    """
    Kalibrasyon hedefleri:
      - mean ≈ 5.5
      - std  ≥ 2.0
      - P(x > 9.0) ≤ 0.30
      - skewness ∈ [-0.5, 0.5]
    """
    calibrated = 1.0 + 9.0 * expit(k * (raw_score - midpoint))
    return float(np.clip(calibrated, 1.0, 10.0))

def calibration_grid_search(raw_scores: list[float]) -> dict:
    """
    Gerçek veri üzerinde k ve midpoint'i grid search ile optimize eder.
    """
    from scipy.stats import skew
    best = None
    best_score = float('inf')
    
    for k in np.arange(0.3, 1.5, 0.1):
        for mid in np.arange(3.0, 8.0, 0.5):
            calibrated = [impact_scoring(r, k, mid) for r in raw_scores]
            bias = sum(c > 9.0 for c in calibrated) / len(calibrated)
            sk   = abs(skew(calibrated))
            cost = (bias - 0.25)**2 + sk**2
            if cost < best_score:
                best_score = cost
                best = {'k': float(k), 'midpoint': float(mid),
                        'bias_ratio': bias, 'skewness': float(sk)}
    return best or {'k': 0.8, 'midpoint': 5.0}

def build_report(
    batch:           List[AlertPacket],
    llm_narrative:   str,
    counterfactual:  str,
    kg_snapshot:     Dict,
    propagation:     List[str],
    actions:         List[str],
    mitigation_conf: float = 0.75,
    policy:          str = "BALANCED",
    propagation_topology: str = "LINEAR",
) -> SemanticReport:
    """
    Assemble a SemanticReport from a processed alert batch.
    impact_magnitude = normalised 0-10 from anomaly scores.

    Rev 3.0: propagation_topology parameter added for multi-path GraphRAG
    causality logging. Defaults to "LINEAR" for backward compatibility.
    Valid values: LINEAR | DIVERGENT | CONVERGENT | CYCLIC | SKIP_HOP.
    Ref: Kipf & Welling (2017) — GCN Laplacian topology detection.
    """
    if not batch:
        raise ValueError("Cannot build report from empty batch")

    max_score    = max(a.anomaly_score for a in batch)
    mean_score   = sum(a.anomaly_score for a in batch) / len(batch)
    
    base_impact  = mean_score * 10
    scale_factor = 1.0 + math.log10(len(batch) + 1)
    raw_score   = base_impact * scale_factor

    # Impact calibration via rolling empirical calibrator
    impact_mag = impact_calibrator.calibrate(raw_score)

    # Most common threat vector
    from collections import Counter
    threat_counts = Counter(a.threat_vector.value for a in batch)
    dominant_tv   = threat_counts.most_common(1)[0][0]

    # Root cause from LLM (first 500 chars of narrative)
    root_cause = _extract_root_cause(llm_narrative)
    
    physics_locked = any(getattr(a, 'physics_locked', False) for a in batch)
    routing_path = batch[0].sensor_snapshot.get('_routing_path', 'fallback') if batch else 'fallback'

    try:
        action_policy = ActionPolicy(policy)
    except Exception:
        action_policy = ActionPolicy.BALANCED

    return SemanticReport(
        scenario_id          = batch[0].scenario_id,
        threat_vector        = dominant_tv,
        impact_magnitude     = impact_mag,
        root_cause_inference = root_cause,
        counterfactual       = counterfactual,
        affected_nodes       = list({a.node_id for a in batch}),
        propagation_path     = propagation,
        recommended_actions  = actions,
        llm_narrative        = llm_narrative,
        knowledge_graph_snapshot = kg_snapshot,
        timestamp            = datetime.now().isoformat(),
        source_process       = "SEMANTIC_GOVERNOR",
        batch_size           = len(batch),
        impact_calibrated    = impact_mag,
        impact_raw           = raw_score,
        severity_entropy     = 0.0,
        kg_growth_rate       = 0.0,
        drift_flag           = False,
        physics_locked       = physics_locked,
        routing_path         = routing_path,
        anchor_adjustment    = 0.0,
        # New v2.1 fields
        mitigation_confidence = mitigation_conf,
        alternative_actions   = ["Manual Override", "System Reset", "Safety Shutdown"],
        action_policy         = action_policy,
        # Rev 3.0: multi-path topology
        propagation_topology  = propagation_topology,
    )


def _extract_root_cause(narrative: str) -> str:
    """Extract root cause sentence from LLM narrative."""
    for line in narrative.split("\n"):
        lower = line.lower()
        if any(kw in lower for kw in ["root cause", "caused by", "triggered by", "initiated by"]):
            return line.strip()[:300]
    # Fallback: first non-empty line
    for line in narrative.split("\n"):
        if line.strip():
            return line.strip()[:300]
    return narrative[:300]


def append_to_powerbi_csv(report: SemanticReport, csv_path: Path) -> None:
    """
    Append a SemanticReport as one row to the Power BI feed CSV.
    Creates the file with headers if it doesn't exist.
    v2.1 Update: Now checks if headers match existing file.
    """
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    
    HEADERS = [
        "Scenario_ID", "Timestamp", "Threat_Vector", "Impact_Magnitude",
        "Severity_Max", "Affected_Nodes", "Batch_Size",
        "Root_Cause_Inference", "Counterfactual",
        "Propagation_Path", "Propagation_Topology", "Recommended_Actions",
        "KG_Entity_Count", "LLM_Narrative_Preview",
        "impact_calibrated", "impact_raw", "severity_entropy", "kg_growth_rate",
        "drift_flag", "physics_locked", "routing_path", "anchor_adjustment",
        "Mitigation_Confidence", "Action_Policy"
    ]

    # Check if headers match existing file
    if csv_path.exists():
        try:
            with open(csv_path, 'r', encoding='utf-8') as f:
                reader = csv.reader(f)
                existing_headers = next(reader)
                if existing_headers != HEADERS:
                    # Backup and start fresh if schema changed
                    backup_path = csv_path.with_name(f"{csv_path.stem}_old_{datetime.now().strftime('%H%M%S')}.csv")
                    csv_path.rename(backup_path)
                    print(f"[SEMANTIC_GOVERNOR] CSV schema mismatch detected. Archived old feed to {backup_path.name}")
        except Exception:
            import sys
            import traceback
            sys.stderr.write("\033[91m")
            traceback.print_exc()
            sys.stderr.write("\033[0m")

    file_exists = csv_path.exists()

    row = {
        "Scenario_ID":            report.scenario_id,
        "Timestamp":              report.timestamp,
        "Threat_Vector":          report.threat_vector,
        "Impact_Magnitude":       report.impact_magnitude,
        "Severity_Max":           impact_calibrator.classify_severity(report.impact_magnitude),
        "Affected_Nodes":         " | ".join(report.affected_nodes[:5]),
        "Batch_Size":             report.batch_size,
        "Root_Cause_Inference":   report.root_cause_inference,
        "Counterfactual":         report.counterfactual[:200],
        "Propagation_Path":       " → ".join(report.propagation_path),
        "Propagation_Topology":   getattr(report, "propagation_topology", "LINEAR"),
        "Recommended_Actions":    " | ".join(report.recommended_actions[:3]),
        "KG_Entity_Count":        report.knowledge_graph_snapshot.get("entity_count", 0),
        "LLM_Narrative_Preview":  report.llm_narrative[:300].replace("\n", " "),
        "impact_calibrated":      report.impact_calibrated,
        "impact_raw":             report.impact_raw,
        "severity_entropy":       report.severity_entropy,
        "kg_growth_rate":         report.kg_growth_rate,
        "drift_flag":             report.drift_flag,
        "physics_locked":         report.physics_locked,
        "routing_path":           report.routing_path,
        "anchor_adjustment":      report.anchor_adjustment,
        "Mitigation_Confidence":  report.mitigation_confidence,
        "Action_Policy":          report.action_policy.value if hasattr(report.action_policy, 'value') else report.action_policy
    }

    with open(csv_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=HEADERS)
        if not file_exists:
            writer.writeheader()
        writer.writerow(row)


def _calc_severity(impact: float) -> str:
    # Backward-compatible helper retained for older callers.
    return impact_calibrator.classify_severity(impact)
