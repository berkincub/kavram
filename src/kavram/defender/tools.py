"""
tools.py — INFERENCE_ENGINE Diagnostic Action Tools
==========================================
Provides get_ekg() and get_mr() as CrewAI-compatible tool wrappers.

get_ekg(node_id) → Plotly line chart of sensor history for that node
get_mr(node_id)  → Plotly network graph showing 1-hop neighborhood
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import networkx as nx
from pydantic import BaseModel, Field

try:
    from crewai.tools import BaseTool
except ImportError:
    class BaseTool:
        """Optional fallback that keeps legacy modules importable without CrewAI."""

# ── Paths ──────────────────────────────────────────────────────────────────────
ROOT = Path(__file__).parent
SENSOR_CSV = ROOT / "outputs" / "mock_sensors.csv"
RESULTS_CSV = ROOT / "outputs" / "results.csv"

SENSOR_COLS = [
    "temperature", "humidity", "CO2", "energy_consumption",
    "occupancy", "air_quality_index", "vibration", "pressure",
]

# ── Mock IFC Space Registry ────────────────────────────────────────────────────
MOCK_SPACES = {
    f"SPACE_{i:03d}": {
        "name": name,
        "floor": floor,
        "area_m2": round(random.uniform(12.0, 95.0), 1),
        "type": stype,
    }
    for i, (name, floor, stype) in enumerate([
        ("ICU Bay 01", "Level 1", "IfcSpace"),
        ("ICU Bay 02", "Level 1", "IfcSpace"),
        ("Operating Room A", "Level 2", "IfcSpace"),
        ("Operating Room B", "Level 2", "IfcSpace"),
        ("MRI Suite", "Level 2", "IfcSpace"),
        ("Pharmacy", "Level 1", "IfcSpace"),
        ("Reception", "Ground Floor", "IfcSpace"),
        ("Server Room", "Basement", "IfcSpace"),
        ("HVAC Plant", "Roof", "IfcEquipment"),
        ("Main Corridor E", "Level 1", "IfcSpace"),
        ("Emergency Room 1", "Ground Floor", "IfcSpace"),
        ("Emergency Room 2", "Ground Floor", "IfcSpace"),
        ("Radiology Suite", "Level 3", "IfcSpace"),
        ("Patient Ward A", "Level 3", "IfcSpace"),
        ("Patient Ward B", "Level 3", "IfcSpace"),
        ("Cafeteria", "Ground Floor", "IfcSpace"),
        ("Lab - Pathology", "Level 2", "IfcSpace"),
        ("Boiler Room", "Basement", "IfcEquipment"),
        ("Electrical Sub-Station", "Basement", "IfcEquipment"),
        ("Staff Lounge", "Level 1", "IfcSpace"),
    ])
}

# Build adjacency for 1-hop graph
MOCK_EDGES = [
    ("SPACE_000", "SPACE_001"), ("SPACE_001", "SPACE_002"),
    ("SPACE_002", "SPACE_003"), ("SPACE_003", "SPACE_004"),
    ("SPACE_004", "SPACE_005"), ("SPACE_005", "SPACE_006"),
    ("SPACE_006", "SPACE_007"), ("SPACE_007", "SPACE_008"),
    ("SPACE_008", "SPACE_009"), ("SPACE_009", "SPACE_010"),
    ("SPACE_000", "SPACE_010"), ("SPACE_001", "SPACE_011"),
    ("SPACE_011", "SPACE_012"), ("SPACE_012", "SPACE_013"),
    ("SPACE_013", "SPACE_014"), ("SPACE_014", "SPACE_015"),
    ("SPACE_015", "SPACE_016"), ("SPACE_016", "SPACE_017"),
    ("SPACE_017", "SPACE_018"), ("SPACE_018", "SPACE_019"),
    ("SPACE_002", "SPACE_016"), ("SPACE_005", "SPACE_017"),
    ("SPACE_008", "SPACE_018"), ("SPACE_003", "SPACE_013"),
]

_MOCK_GRAPH = nx.Graph()
_MOCK_GRAPH.add_nodes_from(MOCK_SPACES.keys())
_MOCK_GRAPH.add_edges_from(MOCK_EDGES)

# ── Colour palette (Stark HUD) ─────────────────────────────────────────────────
NEON_BLUE  = "#00D4FF"
NEON_RED   = "#FF004C"
NEON_GREEN = "#00FF9C"
NEON_GOLD  = "#FFD700"
BG_DARK    = "#0D1117"
BG_PANEL   = "#161B22"
GRID_COLOR = "#21262D"


def _load_sensor_df() -> Optional[pd.DataFrame]:
    """Load mock_sensors.csv safely; return None if not found or corrupted."""
    if not SENSOR_CSV.exists():
        return None
    
    try:
        df = pd.read_csv(SENSOR_CSV, sep=',', on_bad_lines='skip')
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        return df
    except Exception as e:
        print(f"[!] INFERENCE_ENGINE UYARISI: Sensör verisi okunamadı ({e}). Sentetik veriye geçiliyor.")
        return None


def _resolve_node_id(node_id: str, df: pd.DataFrame) -> Optional[str]:
    """Resolve node ID cleanly."""
    node_id = node_id.strip()
    if node_id in df["node_id"].values:
        return node_id
        
    matches = df[df["node_id"].astype(str).str.contains(str(node_id), regex=False)]["node_id"].unique()
    if len(matches) > 0:
        return matches[0]
        
    return df["node_id"].iloc[0] if len(df) > 0 else None


# ══════════════════════════════════════════════════════════════════════════════
#  get_ekg — EKG / Sensor History Chart
# ══════════════════════════════════════════════════════════════════════════════

class GetEkgInput(BaseModel):
    node_id: str = Field(..., description="The node ID to retrieve sensor history for")

class GetEkgTool(BaseTool):
    name: str = "get_ekg"
    description: str = (
        "Returns a Plotly JSON line chart of sensor history (temperature, CO2, energy, "
        "vibration, etc.) for a given node_id. Use this to view the sensor EKG and "
        "identify anomalous activity."
    )
    args_schema: type[BaseModel] = GetEkgInput

    def _run(self, node_id: str) -> str:
        fig = get_ekg(node_id)
        return fig.to_json()


def get_ekg(node_id: str) -> go.Figure:
    """Build a dark-theme multi-channel sensor timeline (EKG view)."""
    df = _load_sensor_df()

    if df is not None and "node_id" in df.columns:
        resolved = _resolve_node_id(node_id, df)
        node_df = df[df["node_id"] == resolved].sort_values("timestamp").tail(168)
    else:
        # Synthetic fallback
        resolved = node_id
        rng = np.random.default_rng(abs(hash(node_id)) % (2**32))
        t = pd.date_range(end=pd.Timestamp.now(tz="UTC"), periods=168, freq="h")
        node_df = pd.DataFrame({
            "timestamp": t,
            "temperature": 21 + rng.normal(0, 1.5, 168).cumsum() * 0.05,
            "humidity": 45 + rng.normal(0, 3, 168).cumsum() * 0.03,
            "CO2": 400 + rng.normal(0, 10, 168).cumsum() * 0.2,
            "energy_consumption": 3.5 + rng.normal(0, 0.2, 168),
            "occupancy": np.clip(rng.poisson(5, 168).astype(float), 0, 30),
            "air_quality_index": 50 + rng.normal(0, 5, 168),
            "vibration": np.abs(rng.normal(0, 0.05, 168)),
            "pressure": 101.3 + rng.normal(0, 0.1, 168),
            "anomaly_label": (rng.random(168) < 0.03).astype(int),
        })

    fig = go.Figure()
    channel_colors = [NEON_BLUE, NEON_RED, NEON_GREEN, NEON_GOLD, "#FF6B35", "#A855F7", "#06B6D4", "#F59E0B"]

    for ch, (col, color) in enumerate(zip(SENSOR_COLS, channel_colors)):
        if col not in node_df.columns:
            continue
        y = node_df[col].values
        if y.max() == y.min():
            y_norm = np.zeros_like(y)
        else:
            y_norm = (y - y.min()) / (y.max() - y.min() + 1e-9)

        fig.add_trace(go.Scatter(
            x=node_df["timestamp"],
            y=y_norm,
            mode="lines",
            name=f"{col} ({y.min():.1f}–{y.max():.1f})",
            line=dict(color=color, width=1.5),
            opacity=0.85,
        ))

    if "anomaly_label" in node_df.columns:
        anomaly_rows = node_df[node_df["anomaly_label"] == 1]
        if not anomaly_rows.empty:
            fig.add_trace(go.Scatter(
                x=anomaly_rows["timestamp"],
                y=[0.5] * len(anomaly_rows),
                mode="markers",
                marker=dict(color=NEON_RED, size=10, symbol="x"),
                name="⚠ Anomaly Detected",
            ))

    fig.update_layout(
        title=dict(text=f"<b>⚡ SENTINEL EKG — Node: {resolved}</b>", font=dict(color=NEON_BLUE, size=16, family="monospace"), x=0.01),
        paper_bgcolor=BG_DARK, plot_bgcolor=BG_PANEL, font=dict(color="#C9D1D9", family="monospace"),
        legend=dict(bgcolor="rgba(22,27,34,0.8)", bordercolor=NEON_BLUE, borderwidth=1, font=dict(size=10)),
        xaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False, title="Timestamp"),
        yaxis=dict(gridcolor=GRID_COLOR, showgrid=True, zeroline=False, title="Normalised Value [0–1]"),
        margin=dict(l=50, r=20, t=60, b=50), height=420,
    )
    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  get_mr — 1-hop Network Graph
# ══════════════════════════════════════════════════════════════════════════════

class GetMrInput(BaseModel):
    node_id: str = Field(..., description="The node ID whose spatial neighbourhood to map")

class GetMrTool(BaseTool):
    name: str = "get_mr"
    description: str = (
        "Returns a Plotly JSON network graph showing the queried node and all its "
        "immediate neighbours (1-hop) in the BIM graph."
    )
    args_schema: type[BaseModel] = GetMrInput

    def _run(self, node_id: str) -> str:
        fig = get_mr(node_id)
        return fig.to_json()


def get_mr(node_id: str) -> go.Figure:
    """Build a dark-theme 1-hop ego-graph."""
    if node_id not in _MOCK_GRAPH:
        candidates = [n for n in _MOCK_GRAPH.nodes if node_id[-6:] in n]
        center = candidates[0] if candidates else list(_MOCK_GRAPH.nodes)[0]
    else:
        center = node_id

    ego = nx.ego_graph(_MOCK_GRAPH, center, radius=1)
    pos = nx.spring_layout(ego, seed=42, k=1.5)
    center_info = MOCK_SPACES.get(center, {"name": center, "floor": "?", "type": "IfcSpace"})

    edge_x, edge_y = [], []
    for u, v in ego.edges():
        edge_x += [pos[u][0], pos[v][0], None]
        edge_y += [pos[u][1], pos[v][1], None]

    node_x, node_y, node_text, node_color, node_size = [], [], [], [], []
    for node in ego.nodes():
        node_x.append(pos[node][0])
        node_y.append(pos[node][1])
        info = MOCK_SPACES.get(node, {"name": node, "floor": "?", "type": "IfcSpace", "area_m2": 0})
        node_text.append(f"<b>{info['name']}</b><br>Floor: {info['floor']}<br>Type: {info['type']}<br>Area: {info.get('area_m2', '?')} m²")
        
        if node == center:
            node_color.append(NEON_RED)
            node_size.append(22)
        else:
            node_color.append(NEON_BLUE)
            node_size.append(14)

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=edge_x, y=edge_y, mode="lines", line=dict(width=1.5, color=f"rgba(0,212,255,0.4)"), hoverinfo="none"))
    fig.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers+text",
        marker=dict(size=node_size, color=node_color, line=dict(width=2, color=BG_DARK)),
        text=[MOCK_SPACES.get(n, {"name": n})["name"] for n in ego.nodes()],
        textposition="top center", textfont=dict(color="#C9D1D9", size=9, family="monospace"),
        hovertext=node_text, hoverinfo="text"
    ))

    fig.update_layout(
        title=dict(text=f"<b>🗺 CURATOR MAP — {center_info['name']} +1-hop</b>", font=dict(color=NEON_BLUE, size=16, family="monospace"), x=0.01),
        paper_bgcolor=BG_DARK, plot_bgcolor=BG_PANEL, font=dict(color="#C9D1D9", family="monospace"),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        margin=dict(l=10, r=10, t=60, b=10), height=400, showlegend=False,
    )
    return fig


# ── Anomaly Score Loader ───────────────────────────────────────────────────────

def get_anomaly_scores(top_n: int = 20) -> pd.DataFrame:
    """Load from results.csv safely, fallback to synthetic data."""
    if RESULTS_CSV.exists():
        try:
            df = pd.read_csv(RESULTS_CSV, sep=',', on_bad_lines='skip')
            df = df.sort_values("anomaly_score", ascending=False).drop_duplicates("node_id")
            return df.head(top_n)
        except Exception as e:
            print(f"[!] INFERENCE_ENGINE UYARISI: results.csv okunamadı ({e}). Sentetik veriye geçiliyor.")

    # Synthetic fallback
    rng = np.random.default_rng(42)
    spaces = list(MOCK_SPACES.keys())[:top_n]
    return pd.DataFrame({
        "node_id": spaces,
        "anomaly_score": rng.uniform(0.1, 0.95, len(spaces)),
        "flagged": rng.choice([True, False], len(spaces), p=[0.3, 0.7]),
        "timestamp": pd.Timestamp.now(tz="UTC"),
    }).sort_values("anomaly_score", ascending=False)


def get_space_name(node_id: str) -> str:
    """Resolve a node_id to a human-readable IFC space name."""
    if node_id in MOCK_SPACES:
        return MOCK_SPACES[node_id]["name"]
        
    for k, v in MOCK_SPACES.items():
        if node_id[-6:] in k or k in node_id:
            return v["name"]
            
    if RESULTS_CSV.exists():
        try:
            df = pd.read_csv(RESULTS_CSV, sep=',', on_bad_lines='skip')
            match = df[df["node_id"].str.contains(node_id[-8:], regex=False, na=False)]
            if not match.empty:
                return match["node_id"].iloc[0]
        except Exception:
            pass
            
    return f"Space [{node_id[:12]}…]"