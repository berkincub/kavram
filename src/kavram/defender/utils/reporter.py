"""
utils/reporter.py — Inference Results Reporter
===============================================
Appends one row per building node to outputs/results.csv after every
inference run.

CSV columns
-----------
timestamp       ISO-8601 UTC timestamp of the run
node_id         GlobalId string (or integer index in mock mode)
anomaly_score   float  – raw score from the anomaly head
prediction_1 … prediction_6   float – six-step-ahead forecast values
flagged         true / false  – whether score ≥ anomaly_threshold
work_order_id   8-char hex id if a CMMS ticket was raised, else ""

Dependencies: csv, datetime, pathlib  (stdlib only)
"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from pathlib import Path
from typing import List, Optional

# Output file lives at <project_root>/outputs/results.csv
_OUTPUT_DIR  = Path(__file__).parent.parent / "outputs"
_OUTPUT_FILE = _OUTPUT_DIR / "results.csv"

_HEADER = [
    "timestamp",
    "node_id",
    "anomaly_score",
    "prediction_1",
    "prediction_2",
    "prediction_3",
    "prediction_4",
    "prediction_5",
    "prediction_6",
    "flagged",
    "work_order_id",
]


def _ensure_output_dir() -> None:
    """Create outputs/ and write CSV header if the file is new."""
    _OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if not _OUTPUT_FILE.exists():
        with _OUTPUT_FILE.open("w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerow(_HEADER)


def _build_work_order_map(final_state: Optional[dict]) -> dict[str, str]:
    """
    Returns {node_id: work_order_id} from the agent's final_state.
    Tolerates None or missing keys gracefully.
    """
    if not final_state:
        return {}
    work_orders: list[dict] = final_state.get("work_orders", []) or []
    return {
        wo["element_id"]: wo["id"]
        for wo in work_orders
        if isinstance(wo, dict) and "element_id" in wo and "id" in wo
    }


def _build_flagged_set(final_state: Optional[dict]) -> set[str]:
    """Returns the set of node_id strings that were flagged by the agent."""
    if not final_state:
        return set()
    return set(final_state.get("flagged_nodes", []) or [])


def save(
    model_output: dict,
    node_ids: List[str],
    final_state: Optional[dict] = None,
) -> Path:
    """
    Append inference results for all nodes to outputs/results.csv.

    Parameters
    ----------
    model_output : dict
        As returned by ``FacilityHybridModel.infer()``.
        Expected keys: ``"anomaly_scores"`` [N, 1] and
        ``"predictions"`` [N, pred_horizon] – both torch.Tensor.
    node_ids : list[str]
        Per-node identifier strings (length N).
    final_state : dict | None
        Agent final state (may be None when the agent was skipped).
        Used to populate ``flagged`` and ``work_order_id`` columns.

    Returns
    -------
    Path
        Absolute path to the CSV file that was written.
    """
    _ensure_output_dir()

    # ── Unpack tensors ─────────────────────────────────────────────────────
    scores: list[float] = (
        model_output["anomaly_scores"].squeeze(-1).tolist()
    )
    preds: list[list[float]] = model_output["predictions"].tolist()

    # Pad predictions to exactly 6 columns (in case pred_horizon < 6)
    pred_horizon = len(preds[0]) if preds else 0
    pad_count    = max(0, 6 - pred_horizon)

    # ── Build lookup maps from agent state ────────────────────────────────
    work_order_map = _build_work_order_map(final_state)
    flagged_set    = _build_flagged_set(final_state)

    # ── Write rows ─────────────────────────────────────────────────────────
    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    with _OUTPUT_FILE.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)

        for node_id, score, pred in zip(node_ids, scores, preds):
            node_str = str(node_id)
            pred_padded = pred + [0.0] * pad_count      # ensure 6 values
            pred_padded = pred_padded[:6]                # cap at 6

            flagged      = node_str in flagged_set
            work_order   = work_order_map.get(node_str, "")

            writer.writerow([
                ts,
                node_str,
                f"{score:.6f}",
                *[f"{v:.6f}" for v in pred_padded],
                str(flagged).lower(),
                work_order,
            ])

    return _OUTPUT_FILE.resolve()
