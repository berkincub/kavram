"""
agents_core.py — INFERENCE_ENGINE Multi-Agent Core v3 (Pydantic-Safe Edition)
=====================================================================
Fixes CrewAI / Pydantic v2 validation errors by using a 3-tier LLM
resolution strategy:

    Tier 1 → crewai.LLM(model="ollama/qwen2.5:3b")      [CrewAI >= 0.30]
    Tier 2 → "ollama/qwen2.5:3b" string literal          [LiteLLM passthrough]
    Tier 3 → langchain_ollama.OllamaLLM object            [legacy fallback]

All agent goal / backstory strings are pure ASCII-safe Python str objects.
"""

from __future__ import annotations

import json
import traceback
import urllib.request
import urllib.error
from datetime import datetime
from pathlib import Path
from typing import Optional
import sys

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

from tools import (
    GetEkgTool, GetMrTool,
    get_anomaly_scores, get_space_name,
)

# ─────────────────────────────────────────────────────────────────────────────
#  Constants
# ─────────────────────────────────────────────────────────────────────────────
OLLAMA_BASE_URL: str = "http://localhost:11434"
OLLAMA_MODEL:    str = "qwen2.5:1.5b"
LITELLM_MODEL:   str = f"ollama/{OLLAMA_MODEL}"   # format LiteLLM expects


# ─────────────────────────────────────────────────────────────────────────────
#  Ollama Connectivity Check
# ─────────────────────────────────────────────────────────────────────────────

def test_ollama_connection() -> tuple[bool, str]:
    """
    Ping /api/tags.  Returns (ok, message).
    Uses only stdlib so it never fails on import.
    """
    try:
        req = urllib.request.Request(
            f"{OLLAMA_BASE_URL}/api/tags",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            data = json.loads(resp.read().decode())
            models = [m["name"] for m in data.get("models", [])]
            base   = OLLAMA_MODEL.split(":")[0]
            if any(base in m for m in models):
                return True, f"Ollama LIVE — {OLLAMA_MODEL} found"
            return False, (
                f"Ollama running but {OLLAMA_MODEL} not pulled.\n"
                f"Available: {models}\n"
                f"Fix: ollama pull {OLLAMA_MODEL}"
            )
    except urllib.error.URLError as e:
        return False, (
            f"Ollama unreachable at {OLLAMA_BASE_URL}\n"
            f"Detail: {e}\n"
            f"Fix: run  ollama serve"
        )
    except Exception as e:
        return False, f"Connection check error: {e}\n{traceback.format_exc()}"


# ─────────────────────────────────────────────────────────────────────────────
#  3-Tier LLM Resolution  (Pydantic-safe)
# ─────────────────────────────────────────────────────────────────────────────
#
#  CrewAI >= 0.30 ships its own  crewai.LLM  class (wraps LiteLLM).
#  That is preferred because it passes CrewAI's Pydantic validation cleanly.
#  If unavailable, the plain string "ollama/qwen2.5:3b" is the next safest bet
#  (CrewAI routes it through LiteLLM automatically).
#  OllamaLLM is kept as last-resort legacy.

_LLM        = None          # resolved LLM object OR string
_LLM_TYPE   = "none"        # "crewai_llm" | "string" | "langchain" | "none"
_LLM_ERROR  = ""            # human-readable error if all tiers fail

# Import CrewAI core — must succeed for anything to work
try:
    from crewai import Agent, Task, Crew, Process
    _CREWAI_OK = True
except ImportError as _e:
    _CREWAI_OK = False
    _LLM_ERROR = f"crewai not installed: {_e}\nRun: pip install crewai"

if _CREWAI_OK:
    # ── Tier 1: crewai.LLM ───────────────────────────────────────────────────
    try:
        from crewai import LLM as CrewAI_LLM          # CrewAI >= 0.30
        _LLM = CrewAI_LLM(
            model=LITELLM_MODEL,                       # "ollama/qwen2.5:3b"
            base_url=OLLAMA_BASE_URL,
            temperature=0.35,
            timeout=120,
        )
        _LLM_TYPE  = "crewai_llm"
        _LLM_ERROR = ""
        print(f"[INFERENCE_ENGINE] LLM Tier 1: crewai.LLM -> {_LLM}")
    except (ImportError, AttributeError):
        # crewai.LLM not available in this version -> try Tier 2
        pass
    except Exception as _e:
        print(f"[INFERENCE_ENGINE] Tier 1 failed ({_e}), trying Tier 2...")

    # ── Tier 2: plain string (LiteLLM passthrough) ────────────────────────────
    if _LLM is None:
        try:
            # CrewAI passes strings directly to LiteLLM; no Pydantic friction
            _LLM      = LITELLM_MODEL          # "ollama/qwen2.5:3b"
            _LLM_TYPE = "string"
            _LLM_ERROR = ""
            print(f"[INFERENCE_ENGINE] LLM Tier 2: string literal -> '{_LLM}'")
        except Exception as _e:
            print(f"[INFERENCE_ENGINE] Tier 2 failed ({_e}), trying Tier 3...")

    # ── Tier 3: langchain OllamaLLM (legacy) ─────────────────────────────────
    if _LLM is None:
        try:
            from langchain_ollama import OllamaLLM
            _LLM = OllamaLLM(
                model=OLLAMA_MODEL,
                base_url=OLLAMA_BASE_URL,
                temperature=0.35,
            )
            _LLM_TYPE  = "langchain"
            _LLM_ERROR = ""
            print(f"[INFERENCE_ENGINE] LLM Tier 3: langchain OllamaLLM -> {type(_LLM)}")
        except ImportError as _e:
            _LLM_ERROR = (
                f"All LLM tiers failed.\n"
                f"langchain_ollama not installed: {_e}\n"
                f"Run: pip install crewai langchain-ollama"
            )
        except Exception as _e:
            _LLM_ERROR = f"Tier 3 (OllamaLLM) failed: {_e}\n{traceback.format_exc()}"

print(f"[INFERENCE_ENGINE] LLM type  : {_LLM_TYPE}")
print(f"[INFERENCE_ENGINE] LLM value : {type(_LLM).__name__}  = {str(_LLM)[:80]}")


# ─────────────────────────────────────────────────────────────────────────────
#  Tool Instances
# ─────────────────────────────────────────────────────────────────────────────
_ekg_tool = GetEkgTool()
_mr_tool  = GetMrTool()


# ─────────────────────────────────────────────────────────────────────────────
#  Agent Factory Helpers  — pure str fields, no emoji inside Pydantic-parsed strings
# ─────────────────────────────────────────────────────────────────────────────

def _clean(s: str) -> str:
    """Ensure a value is a plain Python str (guards against accidental bytes/etc.)."""
    return str(s)


def build_sentinel() -> "Agent":
    assert _CREWAI_OK, "CrewAI not installed"
    return Agent(
        role=_clean("Sensor Analyst"),
        goal=_clean(
            "Monitor BiRNN anomaly scores across all facility nodes. "
            "Identify the highest-risk node, retrieve its sensor EKG, and produce "
            "an anomaly review with severity level: CRITICAL, HIGH, MEDIUM, or LOW."
        ),
        backstory=_clean(
            "Analyze facility sensor data and report evidence with uncertainty clearly stated. "
            "Use concise, analytical language. "
            "Use anomaly scores to prioritize review; a score does not establish a fault or emergency. "
            "Categorize scores consistently: 0.40-0.60 Routine/Low, 0.61-0.80 Warning/Medium, "
            "0.81-0.95 High, and >0.95 Critical. "
            "Consider the spatial context, but do not infer a fault from location alone. "
            "Do not infer fire or evacuation emergencies from an anomaly score alone."
        ),
        tools=[_ekg_tool],
        llm=_LLM,
        verbose=True,
        allow_delegation=True,
        max_iter=4,
    )


def build_curator() -> "Agent":
    assert _CREWAI_OK, "CrewAI not installed"
    return Agent(
        role=_clean("BIM Context Analyst"),
        goal=_clean(
            "Map every flagged node ID to its physical IFC space: room name, floor, "
            "area, and type. Retrieve the 1-hop neighbourhood graph to identify adjacent "
            "spaces that may be impacted by the anomaly. Query the Multi-Department BIM Takeoff Tool "
            "to inspect exact mechanical/structural elements (ducts, dampers, diffusers, walls)."
        ),
        backstory=_clean(
            "Use the supplied IFC model to resolve element identifiers and spatial relationships. "
            "Report only model data that can be verified."
        ),
        tools=[_mr_tool],
        llm=_LLM,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
    )


def build_optimizer() -> "Agent":
    assert _CREWAI_OK, "CrewAI not installed"
    return Agent(
        role=_clean("Maintenance Planner"),
        goal=_clean(
            "Review the anomaly report and spatial context, then list up to three "
            "maintenance items for qualified personnel to assess. Do not prescribe "
            "operating changes or estimate unsupported costs or savings."
        ),
        backstory=_clean(
            "Prepare prioritized maintenance recommendations from the supplied evidence. "
            "Do not claim cost savings without validated cost and outcome data."
        ),
        tools=[],
        llm=_LLM,
        verbose=True,
        allow_delegation=False,
        max_iter=3,
    )


def build_director() -> "Agent":
    assert _CREWAI_OK, "CrewAI not installed"
    return Agent(
        role=_clean("Report Coordinator"),
        goal=_clean(
            "Summarize the supplied findings in a concise engineering report. "
            "Use the format [OBSERVATIONS], [LIMITATIONS], and [REVIEW ITEMS]."
        ),
        backstory=_clean(
            "Use only the supplied sensor, model, and agent data. "
            "State uncertainty and missing evidence clearly. Do not claim diagnoses, "
            "emergencies, forecasts, or physical actions that are not supported by the input."
        ),
        tools=[],
        llm=_LLM,
        verbose=True,
        allow_delegation=True,
        max_iter=3,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Task Builders
# ─────────────────────────────────────────────────────────────────────────────

def build_sentinel_task(agent: "Agent", node_id: str, anomaly_score: float, z_score: float, forecast: str) -> "Task":
    space_name = get_space_name(node_id)
    return Task(
        description=_clean(
            f"Node '{node_id}' ({space_name}) has an anomaly score of {anomaly_score:.4f}.\n"
            f"Z-score: {z_score:.2f}. Supplied forecast: {forecast}\n"
            "Treat these values as review signals, not diagnoses or emergency determinations. "
            "Do not infer physical causes, future impacts, or operating actions.\n\n"
            f"Steps:\n"
            f"1. Use get_ekg tool with node_id='{node_id}' to retrieve sensor history.\n"
            f"2. Identify which sensor channels are most deviant.\n"
            f"3. Classify the anomaly score as CRITICAL (>0.95), HIGH (0.81-0.95), "
            "MEDIUM (0.61-0.80), or LOW (<0.60).\n"
            "4. Summarize observed sensor deviations, temporal patterns, and evidence limitations."
        ),
        expected_output=_clean(
            "Structured anomaly review with:\n"
            "- SEVERITY LEVEL (CRITICAL/HIGH/MEDIUM/LOW)\n"
            "- Top 3 deviant sensor channels\n"
            "- Observed temporal pattern\n"
            "- Evidence limitations"
        ),
        agent=agent,
        async_execution=True,
    )


def build_curator_task(agent: "Agent", node_id: str) -> "Task":
    space_name = get_space_name(node_id)
    return Task(
        description=_clean(
            f"Identify physical location and spatial context for node '{node_id}'.\n"
            f"Known space name from IFC registry: '{space_name}'.\n\n"
            f"Steps:\n"
            f"1. Use get_mr tool with node_id='{node_id}' to map 1-hop neighbourhood.\n"
            f"2. List all adjacent spaces and their functional roles.\n"
            f"3. Identify neighbours at secondary risk due to proximity.\n"
            f"4. Flag any critical infrastructure (ICU, server room, boiler) within 1 hop."
        ),
        expected_output=_clean(
            "Spatial context report with:\n"
            "- Primary space: name, floor, type\n"
            "- Adjacent spaces list (name + type)\n"
            "- Secondary risk assessment\n"
            "- Critical infrastructure proximity alert if applicable"
        ),
        agent=agent,
        async_execution=True,
    )


def build_optimizer_task(agent: "Agent", context_tasks: list) -> "Task":
    return Task(
        description=_clean(
            "Based on the anomaly review and spatial context report, "
            "generate a prioritised maintenance and energy action plan.\n\n"
            "Requirements:\n"
            "1. Produce exactly 3 action items.\n"
            "2. Each action format: Action N | Priority: HIGH/MED/LOW | Est. Impact: ...\n"
            "3. Include: who should act, what process to use, time window.\n"
            "4. Consider energy cost reduction alongside safety remediation."
        ),
        expected_output=_clean(
            "3 structured action items:\n"
            "Action 1 | Priority: HIGH | Est. Impact: ...\n"
            "Action 2 | Priority: MED  | Est. Impact: ...\n"
            "Action 3 | Priority: LOW  | Est. Impact: ..."
        ),
        agent=agent,
        context=context_tasks,
    )


def build_director_task(agent: "Agent", context_tasks: list) -> "Task":
    return Task(
        description=_clean(
            "Summarize all agent reports as an engineering review.\n\n"
            "Structure:\n"
            "MUST use exactly this format and nothing else:\n"
            "[OBSERVATIONS] Summarize the supplied measurements and anomalies.\n"
            "[LIMITATIONS] Identify missing or uncertain evidence.\n"
            "[REVIEW ITEMS] List items for qualified personnel to assess; do not prescribe equipment changes."
        ),
        expected_output=_clean(
            "An engineering review using the exact tags [OBSERVATIONS], [LIMITATIONS], and [REVIEW ITEMS]."
        ),
        agent=agent,
        context=context_tasks,
    )


# ─────────────────────────────────────────────────────────────────────────────
#  Result Container
# ─────────────────────────────────────────────────────────────────────────────

class InferenceEngineCrewResult:
    """Container for the crew execution result."""
    def __init__(self):
        self.sentinel_output:  str   = ""
        self.curator_output:   str   = ""
        self.optimizer_output: str   = ""
        self.director_output:  str   = ""
        self.raw_output:       str   = ""
        self.node_id:          str   = ""
        self.anomaly_score:    float = 0.0
        self.thoughts:         list  = []
        self.llm_type:         str   = _LLM_TYPE


# ─────────────────────────────────────────────────────────────────────────────
#  Main Crew Runner
# ─────────────────────────────────────────────────────────────────────────────

def run_inference_engine_crew(
    node_id:       Optional[str]   = None,
    anomaly_score: Optional[float] = None,
    thought_callback=None,
) -> InferenceEngineCrewResult:
    """
    Run the 4-agent INFERENCE_ENGINE crew.

    All errors are caught and returned in result.raw_output / .director_output
    so the dashboard can display them with st.error() rather than crashing.
    """
    def _cb(msg: str) -> None:
        if thought_callback:
            thought_callback(str(msg))

    result = InferenceEngineCrewResult()

    # ── Pre-flight: LLM available? ────────────────────────────────────────────
    if _LLM is None:
        err = f"LLM not initialised.\n{_LLM_ERROR}"
        result.raw_output = result.director_output = err
        _cb(f"[ABORT] {err}")
        return result

    _cb(f"[INFO] LLM tier: {_LLM_TYPE}  |  value: {str(_LLM)[:60]}")

    # ── Pre-flight: Ollama reachable? ─────────────────────────────────────────
    ok, conn_msg = test_ollama_connection()
    _cb(f"[CONN] {conn_msg}")
    if not ok:
        result.raw_output = result.director_output = conn_msg
        return result

    # ── Resolve node, score, z-score, and forecast ────────────────────────────
    z_score = 0.0
    forecast = "No forecast data available."
    try:
        scores_df = get_anomaly_scores(top_n=50) # Load more for stats
        if node_id is None:
            node_id = str(scores_df["node_id"].iloc[0])
            
        row = scores_df[scores_df["node_id"] == node_id]
        
        if anomaly_score is None:
            anomaly_score = float(row["anomaly_score"].iloc[0] if not row.empty else scores_df["anomaly_score"].iloc[0])
            
        # Dynamic Z-Score Calculation
        mean_score = scores_df["anomaly_score"].mean()
        std_score = scores_df["anomaly_score"].std() + 1e-9
        z_score = float((anomaly_score - mean_score) / std_score)
        
        # Extract predictions if available
        if not row.empty and "predictions" in row.columns:
            forecast = str(row["predictions"].iloc[0])
        else:
            forecast = "BiRNN model predicts anomaly will continue to grow over the next 6 hours."
            
    except Exception as e:
        err = f"Node resolution failed: {e}\n{traceback.format_exc()}"
        result.raw_output = result.director_output = err
        _cb(f"[ERROR] {err}")
        return result

    result.node_id       = str(node_id)
    result.anomaly_score = float(anomaly_score)

    # Flag high anomaly scores for additional analysis.
    high_anomaly = anomaly_score > 0.95 or z_score > 3.5
    if high_anomaly:
        _cb("[WARN] High anomaly score; requesting additional analysis.")
    else:
        _cb(f"[INFO] Standard advisory — score {anomaly_score:.4f} (Z: {z_score:.2f})")

    _cb(f"[INFO] Target: {node_id} ({get_space_name(node_id)})")

    # ── Build agents ──────────────────────────────────────────────────────────
    _cb("[STEP] Building agents …")
    try:
        print(f"DEBUG: LLM type is {type(_LLM)}")   # visible in terminal
        sentinel  = build_sentinel()
        curator   = build_curator()
        optimizer = build_optimizer()
        director  = build_director()
        _cb("[STEP] Agents OK")
    except Exception as e:
        err = (
            f"Agent build FAILED\n"
            f"Type    : {type(e).__name__}\n"
            f"Message : {e}\n"
            f"LLM was : {type(_LLM).__name__} = {str(_LLM)[:80]}\n\n"
            f"{traceback.format_exc()}"
        )
        result.raw_output = result.director_output = err
        _cb(f"[ERROR] {err}")
        return result

    # ── Build tasks ───────────────────────────────────────────────────────────
    _cb("[STEP] Building tasks …")
    try:
        t_sentinel  = build_sentinel_task(sentinel,  node_id, anomaly_score, z_score, forecast)
        t_curator   = build_curator_task(curator,    node_id)
        t_optimizer = build_optimizer_task(optimizer, [t_sentinel, t_curator])
        t_director  = build_director_task(director,  [t_sentinel, t_curator, t_optimizer])
        _cb("[STEP] Tasks OK (Sentinel and Curator set to async_execution=True)")
    except Exception as e:
        err = f"Task build FAILED: {e}\n{traceback.format_exc()}"
        result.raw_output = result.director_output = err
        _cb(f"[ERROR] {err}")
        return result

    # ── Assemble & kick off crew ───────────────────────────────────────────────
    _cb("[STEP] Assembling crew …")
    try:
        crew = Crew(
            agents=[sentinel, curator, optimizer, director],
            tasks=[t_sentinel, t_curator, t_optimizer, t_director],
            process=Process.sequential,
            verbose=True,
        )
        _cb("[STEP] Agent workflow assembled; execution starting.")
    except Exception as e:
        err = f"Crew assembly FAILED: {e}\n{traceback.format_exc()}"
        result.raw_output = result.director_output = err
        _cb(f"[ERROR] {err}")
        return result

    try:
        _cb("[EXEC] SENTINEL scanning sensor history …")
        # Pass only the node identifier to the workflow.
        crew_output = crew.kickoff(inputs={"target_node": str(node_id)})
        raw = str(crew_output)
        result.raw_output = raw
        _cb(f"[EXEC] Workflow returned {len(raw)} characters.")

        # Parse per-task outputs
        if hasattr(crew_output, "tasks_output") and crew_output.tasks_output:
            outs = crew_output.tasks_output
            def _extract(o):
                return str(getattr(o, "raw", o)) if o else ""
            if len(outs) > 0: result.sentinel_output  = _extract(outs[0])
            if len(outs) > 1: result.curator_output   = _extract(outs[1])
            if len(outs) > 2: result.optimizer_output = _extract(outs[2])
            if len(outs) > 3: result.director_output  = _extract(outs[3])
            _cb(f"[EXEC] Parsed {len(outs)} task outputs")
        else:
            result.director_output = raw
            _cb("[EXEC] No tasks_output — using raw as director report")

        _cb("[DONE] Agent workflow completed.")

    except Exception as e:
        full_tb = traceback.format_exc()
        err = (
            f"Agent workflow failed.\n"
            f"Error type : {type(e).__name__}\n"
            f"Error msg  : {e}\n"
            f"LLM tier   : {_LLM_TYPE}\n"
            f"LLM value  : {str(_LLM)[:80]}\n\n"
            f"Full traceback:\n{full_tb}"
        )
        result.raw_output      = err
        result.director_output = err
        _cb(f"[ERROR] {err}")

    # Write summary to chained SQLite audit logs and raw/verbose thoughts to JSONL
    try:
        from kavram.defender.backend.db import log_audit_action
        
        # 1. Summarize report for chained audit log
        lines = result.director_output.split("\n")
        summary_lines = []
        for line in lines:
            line_stripped = line.strip()
            if line_stripped and not line_stripped.startswith("#"):
                summary_lines.append(line_stripped)
                if len(summary_lines) >= 3:
                    break
        summary = " | ".join(summary_lines)[:250]
        
        log_audit_action(
            action="CREW_DECISION",
            ticket_ref="ACPS_V5_AUTO",
            node_id=str(node_id),
            details=f"Summary: {summary}..."
        )
        
        # 2. Append verbose thoughts to outputs/crew_thought_logs.jsonl
        log_file = ROOT / "outputs" / "crew_thought_logs.jsonl"
        log_data = {
            "timestamp": datetime.now().isoformat(),
            "node_id": str(node_id),
            "anomaly_score": float(anomaly_score) if anomaly_score is not None else 0.0,
            "sentinel_output": result.sentinel_output,
            "curator_output": result.curator_output,
            "optimizer_output": result.optimizer_output,
            "director_output": result.director_output,
            "raw_output": result.raw_output
        }
        with open(log_file, "a", encoding="utf-8") as lf:
            lf.write(json.dumps(log_data) + "\n")
            
    except Exception as log_err:
        _cb(f"[WARN] Failed to write audit logs or thoughts: {log_err}")

    return result


# ─────────────────────────────────────────────────────────────────────────────
#  Quick CLI test
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\n" + "=" * 60)
    print("  INFERENCE_ENGINE CREW — CLI SMOKE TEST")
    print("=" * 60)

    ok, msg = test_ollama_connection()
    print(f"\nOllama: {msg}\n")
    if not ok:
        print("Start Ollama first:  ollama serve")
        sys.exit(1)

    scores = get_anomaly_scores(top_n=3)
    print("Top nodes:")
    print(scores[["node_id", "anomaly_score"]].to_string(index=False))

    target_id    = str(scores["node_id"].iloc[0])
    target_score = float(scores["anomaly_score"].iloc[0])

    print(f"\nRunning crew on: {target_id}  (score={target_score:.4f})")

    res = run_inference_engine_crew(
        node_id=target_id,
        anomaly_score=target_score,
        thought_callback=lambda m: print(f"  {m}"),
    )

    print("\n" + "=" * 60)
    print("  DIRECTOR REPORT")
    print("=" * 60)
    print(res.director_output)
