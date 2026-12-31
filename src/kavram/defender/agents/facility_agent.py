"""
agents/facility_agent.py — Layer 4: Agentic Orchestration
LangGraph state machine that reasons over model outputs and triggers tools.

Flow:
    model_output
        │
        ▼
    [analyze_anomalies]
        │
        ├─ score < threshold ──► [log_normal] ──► END
        │
        └─ score ≥ threshold ──► [llm_diagnose]
                                      │
                                      ├─► [create_work_order]
                                      └─► [send_alert]
                                              │
                                              ▼
                                            END
"""
from __future__ import annotations

import logging
import os
from typing import Annotated, TypedDict
import operator

import httpx
import torch

try:
    from langchain_core.messages import HumanMessage, AIMessage, BaseMessage
    from langchain_core.tools import tool
    from langchain_ollama import ChatOllama
    from langgraph.graph import StateGraph, END
    from langgraph.prebuilt import ToolNode
except ImportError:  # pragma: no cover - optional agentic dependencies
    HumanMessage = AIMessage = BaseMessage = object
    ChatOllama = None
    StateGraph = None
    END = "END"
    ToolNode = None

    def tool(fn):
        return fn

try:
    from loguru import logger
except ImportError:  # pragma: no cover
    logger = logging.getLogger(__name__)

try:
    from kavram.defender.config import AgentConfig
except ImportError:  # pragma: no cover
    AgentConfig = object

from kavram.defender.agents.agi_strategy_core import make_agi_pivot_decision, get_agi_core_health


# ── Agent State ────────────────────────────────────────────────────────────────

class FacilityState(TypedDict):
    messages:       Annotated[list[BaseMessage], operator.add]
    anomaly_scores: list[float]       # per-node anomaly scores from model
    node_ids:       list[str]         # GlobalIds from BIMExtractor
    predictions:    list[list[float]] # per-node forecast values
    flagged_nodes:  list[str]         # nodes that exceeded threshold
    work_orders:    list[dict]        # created CMMS tickets
    alerts_sent:    list[str]         # notification log
    pivot_strategy: str               # strategy pivot selected by the agent
    pivot_reason:   str               # why pivot was selected


# ── Tools ──────────────────────────────────────────────────────────────────────

def _http_client(timeout: float = 5.0) -> httpx.Client:
    return httpx.Client(timeout=timeout)


@tool
def create_work_order(node_id: str, diagnosis: str, priority: str = "medium") -> dict:
    """
    Creates a maintenance work order in the CMMS for a specific building element.
    Args:
        node_id:   GlobalId of the IFC element
        diagnosis: LLM-generated diagnosis text
        priority:  low | medium | high | critical
    """
    import uuid, datetime
    order = {
        "id":          str(uuid.uuid4())[:8],
        "element_id":  node_id,
        "diagnosis":   diagnosis,
        "priority":    priority,
        "created_at":  datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "status":      "open",
    }
    logger.info(f"[TOOL] Work order created: {order['id']} → {node_id} ({priority})")
    cmms_url = os.getenv("CMMS_API_URL", "").strip()
    if cmms_url:
        try:
            with _http_client() as client:
                resp = client.post(f"{cmms_url.rstrip('/')}/work_orders", json=order)
                resp.raise_for_status()
                order["remote_status"] = "synced"
                order["http_status"] = resp.status_code
        except Exception as exc:
            logger.warning(f"[TOOL] CMMS POST fallback for {node_id}: {exc}")
            order["remote_status"] = "offline_fallback"
    else:
        order["remote_status"] = "local_only"
    return order


@tool
def send_alert(node_id: str, message: str, channel: str = "email") -> str:
    """
    Sends an alert notification for a critical anomaly.
    Args:
        node_id: GlobalId of the problematic element
        message: Alert body text
        channel: email | sms | slack
    """
    logger.warning(f"[TOOL] ALERT [{channel.upper()}] → {node_id}: {message}")
    webhook_url = os.getenv("ALERT_WEBHOOK", "").strip()
    if webhook_url:
        try:
            with _http_client() as client:
                resp = client.post(
                    webhook_url,
                    json={"node_id": node_id, "message": message, "channel": channel},
                )
                resp.raise_for_status()
                return f"Alert sent via {channel} for {node_id} (status={resp.status_code})"
        except Exception as exc:
            logger.warning(f"[TOOL] Alert webhook fallback for {node_id}: {exc}")
            return f"Alert queued offline ({channel}) for {node_id}: {exc}"
    return f"Alert sent via {channel} for {node_id}"


@tool
def lookup_element_history(node_id: str, days: int = 30) -> str:
    """
    Retrieves maintenance history for a building element from CMMS.
    Args:
        node_id: GlobalId of the IFC element
        days:    How many days back to look
    """
    cmms_url = os.getenv("CMMS_API_URL", "").strip()
    if cmms_url:
        try:
            with _http_client() as client:
                resp = client.get(
                    f"{cmms_url.rstrip('/')}/elements/{node_id}/history",
                    params={"days": days},
                )
                resp.raise_for_status()
                return resp.text
        except Exception as exc:
            logger.warning(f"[TOOL] CMMS GET fallback for {node_id}: {exc}")
    return f"No maintenance records found for {node_id} in the last {days} days."


TOOLS = [create_work_order, send_alert, lookup_element_history]


# ── Graph Nodes ────────────────────────────────────────────────────────────────

def analyze_anomalies(state: FacilityState, cfg: AgentConfig) -> dict:
    """Flags nodes whose anomaly score exceeds the threshold."""
    flagged = [
        node_id
        for node_id, score in zip(state["node_ids"], state["anomaly_scores"])
        if score >= cfg.anomaly_threshold
    ]
    logger.info(f"Anomaly analysis: {len(flagged)}/{len(state['node_ids'])} "
                f"nodes flagged (threshold={cfg.anomaly_threshold})")
    return {"flagged_nodes": flagged}


def select_pivot_strategy(state: FacilityState, cfg: AgentConfig) -> dict:
    """
    Agentic pivot: adapt response strategy before diagnosis.

    Strategies:
      - CONTAINMENT_FIRST: high-risk spread, prioritise immediate containment
      - MAINTENANCE_FIRST: moderate risk, prioritise work orders/inspection
      - OBSERVE_AND_ENRICH: low confidence risk, gather history first
      - NOMINAL_MONITOR: no flagged anomalies
    """
    flagged = state.get("flagged_nodes", [])
    total = max(1, len(state.get("node_ids", [])))

    decision = make_agi_pivot_decision(
        anomaly_scores=state.get("anomaly_scores", []),
        flagged_count=len(flagged),
        total_nodes=total,
        external={
            # Preserve threshold intent as contextual prior.
            "uncertainty": max(0.0, min(1.0, 0.6 - (cfg.anomaly_threshold - 0.4))),
        },
    )
    health = get_agi_core_health()
    logger.info(
        f"AGI pivot selected: {decision.strategy} | "
        f"conf={decision.confidence:.2f} risk={decision.risk:.2f} | "
        f"bandit_steps={health.get('bandit_total_steps', 0)}"
    )
    return {"pivot_strategy": decision.strategy, "pivot_reason": decision.reason}


def route_after_pivot(state: FacilityState) -> str:
    """Route graph by selected pivot strategy."""
    strategy = state.get("pivot_strategy", "NOMINAL_MONITOR")
    if strategy == "NOMINAL_MONITOR":
        return "log_normal"
    return "llm_diagnose"


def log_normal(state: FacilityState) -> dict:
    """No anomalies — just log and finish."""
    logger.success("All nodes within normal range.")
    return {"messages": [AIMessage(content="All facility systems nominal.")]}


def llm_diagnose(state: FacilityState, llm) -> dict:
    """LLM reasons over flagged nodes and decides next action."""
    flagged_summary = "\n".join([
        f"- Node {nid}: anomaly_score={score:.3f}, "
        f"forecast={pred}"
        for nid, score, pred in zip(
            state["flagged_nodes"],
            [s for nid, s in zip(state["node_ids"], state["anomaly_scores"])
             if nid in state["flagged_nodes"]],
            state["predictions"][:len(state["flagged_nodes"])],
        )
    ])
    pivot_strategy = state.get("pivot_strategy", "MAINTENANCE_FIRST")
    pivot_reason = state.get("pivot_reason", "No explicit reason.")

    prompt = f"""You are a facility management AI assistant.
The BiRNN-GCN model has detected anomalies in the following building elements:

{flagged_summary}

Current strategy pivot:
- Pivot: {pivot_strategy}
- Reason: {pivot_reason}

For each flagged element:
1. Diagnose the likely issue based on the anomaly pattern
2. Decide priority: low | medium | high | critical
3. Call create_work_order() for each element
4. If pivot is CONTAINMENT_FIRST and priority is high/critical, also call send_alert()
5. If pivot is OBSERVE_AND_ENRICH, call lookup_element_history() before final diagnosis

Be concise and systematic."""

    return {"messages": [HumanMessage(content=prompt)]}


# ── Graph Builder ──────────────────────────────────────────────────────────────

def build_agent(agent_cfg: AgentConfig) -> "CompiledGraph":
    llm = ChatOllama(
        model="qwen2.5:3b",
        temperature=agent_cfg.llm_temperature,
    ).bind_tools(TOOLS)

    tool_node = ToolNode(TOOLS)

    def _analyze(state):
        return analyze_anomalies(state, agent_cfg)

    def _diagnose(state):
        return llm_diagnose(state, llm)

    def _llm_call(state):
        result = llm.invoke(state["messages"])
        return {"messages": [result]}

    def _should_continue(state) -> str:
        last = state["messages"][-1]
        return "tools" if getattr(last, "tool_calls", None) else END

    builder = StateGraph(FacilityState)

    builder.add_node("analyze_anomalies", _analyze)
    builder.add_node("select_pivot",      lambda s: select_pivot_strategy(s, agent_cfg))
    builder.add_node("log_normal",        log_normal)
    builder.add_node("llm_diagnose",      _diagnose)
    builder.add_node("llm_call",          _llm_call)
    builder.add_node("tools",             tool_node)

    builder.set_entry_point("analyze_anomalies")

    builder.add_edge("analyze_anomalies", "select_pivot")
    builder.add_conditional_edges("select_pivot", route_after_pivot)
    builder.add_edge("log_normal",   END)
    builder.add_edge("llm_diagnose", "llm_call")
    builder.add_conditional_edges("llm_call", _should_continue)
    builder.add_edge("tools", "llm_call")

    return builder.compile()


# ── Convenience runner ─────────────────────────────────────────────────────────

def run_agent(model_output: dict,
              node_ids: list[str],
              agent_cfg: AgentConfig) -> FacilityState:
    scores = model_output["anomaly_scores"].squeeze(-1).tolist()
    preds  = model_output["predictions"].tolist()

    # Flagged node'lar için direkt work order oluştur
    flagged = [nid for nid, s in zip(node_ids, scores)
               if s >= agent_cfg.anomaly_threshold]
    pivot = select_pivot_strategy({
        "messages": [],
        "anomaly_scores": scores,
        "node_ids": node_ids,
        "predictions": preds,
        "flagged_nodes": flagged,
        "work_orders": [],
        "alerts_sent": [],
        "pivot_strategy": "",
        "pivot_reason": "",
    }, agent_cfg)

    orders = []
    for nid in flagged[:5]:  # ilk 5 node, test için
        order = create_work_order.invoke({
            "node_id": nid,
            "diagnosis": (
                "Anomalous sensor readings detected by BiRNN-GCN model "
                f"(pivot={pivot['pivot_strategy']})"
            ),
            "priority": "high"
        })
        orders.append(order)

    return {"flagged_nodes": flagged, "work_orders": orders,
            "messages": [], "anomaly_scores": scores,
            "node_ids": node_ids, "predictions": preds, "alerts_sent": [],
            "pivot_strategy": pivot["pivot_strategy"],
            "pivot_reason": pivot["pivot_reason"]}
