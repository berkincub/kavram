"""Legacy Streamlit dashboard for facility research and analysis."""

from __future__ import annotations

import time
import traceback
import threading
from pathlib import Path
from html import escape
import sys

ROOT = Path(__file__).parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

from tools import (
    get_ekg, get_mr, get_anomaly_scores, get_space_name,
    MOCK_SPACES, SENSOR_CSV, RESULTS_CSV,
    NEON_BLUE, NEON_RED, NEON_GREEN, NEON_GOLD,
    BG_DARK, BG_PANEL, GRID_COLOR,
)

# ── Ollama connectivity check (runs once at startup) ───────────────────────────
@st.cache_data(ttl=30, show_spinner=False)
def _check_ollama() -> tuple[bool, str]:
    """Ping Ollama — cached for 30s so it doesn't run on every interaction."""
    try:
        import urllib.request, urllib.error, json
        req = urllib.request.Request(
            "http://localhost:11434/api/tags",
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=4) as resp:
            data = json.loads(resp.read().decode())
            models = [m["name"] for m in data.get("models", [])]
            if any("qwen2.5" in m for m in models):
                return True, f"✅ Ollama LIVE — qwen2.5:3b ready"
            return False, (
                f"⚠️ Ollama running but qwen2.5:3b not pulled.\n"
                f"Run: ollama pull qwen2.5:3b\nAvailable: {models}"
            )
    except Exception as e:
        return False, (
            f"❌ Ollama unreachable at localhost:11434\n"
            f"Run: ollama serve\nDetail: {e}"
        )

# ── Page Config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Kavram — Facility Research Dashboard",
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ══════════════════════════════════════════════════════════════════════════════
#  Global CSS — Dark Neon Theme
# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
  /* ── Fonts ── */
  @import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Rajdhani:wght@300;400;600;700&display=swap');

  /* ── Global background ── */
  html, body, [data-testid="stAppViewContainer"] {
    background-color: #0D1117 !important;
    color: #C9D1D9 !important;
    font-family: 'Rajdhani', sans-serif !important;
  }
  [data-testid="stSidebar"] {
    background-color: #010409 !important;
    border-right: 1px solid #00D4FF33;
  }
  [data-testid="stSidebar"] * {
    color: #C9D1D9 !important;
  }

  /* ── Headers ── */
  h1, h2, h3 {
    font-family: 'Share Tech Mono', monospace !important;
    color: #00D4FF !important;
    letter-spacing: 2px;
  }
  h1 { font-size: 2rem !important; text-shadow: 0 0 20px #00D4FF88; }
  h2 { font-size: 1.4rem !important; color: #00FF9C !important; }
  h3 { font-size: 1.1rem !important; color: #FFD700 !important; }

  /* ── Metric cards ── */
  [data-testid="stMetric"] {
    background: #161B22;
    border: 1px solid #21262D;
    border-radius: 8px;
    padding: 16px !important;
    position: relative;
    overflow: hidden;
  }
  [data-testid="stMetric"]::before {
    content: '';
    position: absolute;
    top: 0; left: 0;
    width: 3px; height: 100%;
    background: linear-gradient(180deg, #00D4FF, #FF004C);
  }
  [data-testid="stMetricLabel"] { color: #8B949E !important; font-size: 0.75rem; letter-spacing: 1px; }
  [data-testid="stMetricValue"] { color: #00D4FF !important; font-family: 'Share Tech Mono', monospace; font-size: 2rem !important; }

  /* ── Buttons ── */
  .stButton > button {
    background: linear-gradient(135deg, #00D4FF22, #FF004C22) !important;
    border: 1px solid #00D4FF !important;
    color: #00D4FF !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1rem !important;
    letter-spacing: 2px !important;
    border-radius: 4px !important;
    transition: all 0.2s ease !important;
    padding: 0.6rem 2rem !important;
  }
  .stButton > button:hover {
    background: linear-gradient(135deg, #00D4FF44, #FF004C44) !important;
    box-shadow: 0 0 20px #00D4FF66 !important;
    transform: translateY(-1px) !important;
  }

  /* ── Selectbox / radio ── */
  .stSelectbox > div, .stRadio > div {
    background-color: #161B22 !important;
    border: 1px solid #21262D !important;
    border-radius: 4px !important;
  }

  /* ── Text input ── */
  .stTextInput input {
    background-color: #161B22 !important;
    border: 1px solid #00D4FF44 !important;
    color: #00D4FF !important;
    font-family: 'Share Tech Mono', monospace !important;
  }

  /* ── Code / pre blocks ── */
  code, pre {
    background-color: #161B22 !important;
    color: #00FF9C !important;
    font-family: 'Share Tech Mono', monospace !important;
    border: 1px solid #21262D !important;
  }

  /* ── Dividers ── */
  hr { border-color: #21262D !important; }

  /* ── Scroll area for thoughts ── */
  .thought-box {
    background: #010409;
    border: 1px solid #00D4FF33;
    border-radius: 6px;
    padding: 12px 16px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.8rem;
    color: #00FF9C;
    height: 320px;
    overflow-y: auto;
    white-space: pre-wrap;
    line-height: 1.6;
  }

  /* ── Agent cards ── */
  .agent-card {
    background: #161B22;
    border: 1px solid #21262D;
    border-left: 3px solid #00D4FF;
    border-radius: 6px;
    padding: 16px;
    margin: 8px 0;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.85rem;
    white-space: pre-wrap;
    color: #C9D1D9;
  }

  /* ── Status badge ── */
  .status-critical { color: #FF004C !important; font-weight: bold; }
  .status-advisory { color: #FFD700 !important; font-weight: bold; }
  .status-nominal  { color: #00FF9C !important; font-weight: bold; }

  /* ── Sidebar brand ── */
  .sidebar-brand {
    text-align: center;
    padding: 16px 0 24px;
    border-bottom: 1px solid #00D4FF22;
    margin-bottom: 16px;
  }
  .sidebar-brand h2 {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1.4rem !important;
    color: #00D4FF !important;
    text-shadow: 0 0 14px #00D4FF55;
    margin: 0;
  }
  .sidebar-brand p {
    font-size: 0.7rem;
    color: #8B949E;
    letter-spacing: 3px;
    margin: 4px 0 0;
  }

  /* ── Plotly fix ── */
  .js-plotly-plot .plotly .main-svg {
    border-radius: 6px;
  }

  /* ── Tabs ── */
  .stTabs [data-baseweb="tab"] {
    background-color: #161B22 !important;
    color: #8B949E !important;
    border-radius: 4px 4px 0 0 !important;
  }
  .stTabs [aria-selected="true"] {
    background-color: #00D4FF22 !important;
    color: #00D4FF !important;
    border-bottom: 2px solid #00D4FF !important;
  }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  Sidebar
# ══════════════════════════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("""
    <div class="sidebar-brand">
      <h2>KAVRAM</h2>
      <p>FACILITY DATA ANALYSIS</p>
    </div>
    """, unsafe_allow_html=True)

    page = st.radio(
        "Kavram Dashboard",
        [
            "Overview",
            "Anomaly overview",
            "Spatial context",
            "Maintenance review",
            "Inference analysis",
        ],
        label_visibility="hidden",
    )

    st.markdown("---")
    st.markdown("**System Status**")

    sensor_ok  = SENSOR_CSV.exists()
    results_ok = RESULTS_CSV.exists()
    ollama_ok, ollama_msg = _check_ollama()

    col_a, col_b = st.columns(2)
    col_a.metric("Sensor CSV", "✅ LIVE" if sensor_ok  else "⚠️ MOCK")
    col_b.metric("Results",   "✅ LIVE" if results_ok else "⚠️ MOCK")

    # Ollama status banner
    if ollama_ok:
        st.markdown(
            f'<div style="background:#0D2600; border:1px solid #00FF9C44; border-radius:4px; '
            f'padding:8px; font-family:monospace; font-size:0.7rem; color:#00FF9C; margin-top:8px">'
            f'{ollama_msg}</div>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<div style="background:#2D0000; border:1px solid #FF004C66; border-radius:4px; '
            f'padding:8px; font-family:monospace; font-size:0.7rem; color:#FF004C; margin-top:8px">'
            f'{ollama_msg.replace(chr(10),"<br>")}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown("""
    <div style="font-family: 'Share Tech Mono', monospace; font-size: 0.7rem; color: #8B949E; text-align: center;">
    BiRNN-GCN v2.0<br>
    CrewAI + Ollama<br>
    qwen2.5:3b
    </div>
    """, unsafe_allow_html=True)

# ── Global Ollama warning banner (shown on every page if Ollama is down) ───────
if not _check_ollama()[0]:
    st.warning(
        f"🔌 **Ollama is unreachable!** Run `ollama serve` and `ollama pull qwen2.5:3b` "
        f"before running inference analysis. Detail: {_check_ollama()[1]}",
        icon="⚠️",
    )



# ══════════════════════════════════════════════════════════════════════════════
#  Helper utilities
# ══════════════════════════════════════════════════════════════════════════════

def section_header(icon: str, title: str, subtitle: str = ""):
    st.markdown(f"# {icon} {title}")
    if subtitle:
        st.markdown(f"<p style='color:#8B949E; font-size:0.9rem; margin-top:-12px'>{subtitle}</p>",
                    unsafe_allow_html=True)
    st.markdown("---")


def agent_card(title: str, content: str, border_color: str = NEON_BLUE):
    safe_title = escape(str(title))
    safe_content = escape(str(content or "")).replace("\n", "<br>")
    safe_border_color = escape(str(border_color))
    st.markdown(f"""
    <div class="agent-card" style="border-left-color: {safe_border_color}">
    <strong style="color:{safe_border_color}; letter-spacing:1px">{safe_title}</strong><br><br>
    {safe_content}
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 1 — Global Overview
# ══════════════════════════════════════════════════════════════════════════════

if page == "Overview":
    section_header(" ", "OVERVIEW",
                   "Facility sensor and anomaly data")

    scores_df = get_anomaly_scores(top_n=20)

    # KPI row
    n_elevated = int((scores_df["anomaly_score"] > 0.80).sum())
    n_moderate = int(((scores_df["anomaly_score"] > 0.60) & (scores_df["anomaly_score"] <= 0.80)).sum())
    n_flagged  = int(scores_df["flagged"].sum()) if "flagged" in scores_df.columns else 0
    avg_score  = float(scores_df["anomaly_score"].mean())

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Scores > 0.80", n_elevated,
              delta=f"{n_elevated} require review" if n_elevated else "None",
              delta_color="inverse")
    k2.metric("Scores 0.61–0.80", n_moderate)
    k3.metric("⚠️ Total Flagged", n_flagged)
    k4.metric("📊 Avg Anomaly Score", f"{avg_score:.3f}")

    st.markdown("")

    col_left, col_right = st.columns([1.6, 1])

    with col_left:
        st.markdown("### 📡 Anomaly Score Heatbar")

        # Horizontal bar chart — sorted
        df_sorted = scores_df.sort_values("anomaly_score", ascending=True)
        bar_colors = [
            NEON_RED if s > 0.80 else NEON_GOLD if s > 0.60 else NEON_BLUE
            for s in df_sorted["anomaly_score"]
        ]
        node_labels = [get_space_name(n)[:22] for n in df_sorted["node_id"]]

        fig_bar = go.Figure(go.Bar(
            x=df_sorted["anomaly_score"],
            y=node_labels,
            orientation="h",
            marker=dict(
                color=bar_colors,
                line=dict(color=BG_DARK, width=0.5),
            ),
            text=[f"{s:.3f}" for s in df_sorted["anomaly_score"]],
            textposition="outside",
            textfont=dict(color="#C9D1D9", size=10, family="monospace"),
        ))
        fig_bar.add_vline(x=0.40, line_dash="dash", line_color=NEON_BLUE, opacity=0.5,
                          annotation_text="threshold", annotation_font_color=NEON_BLUE)
        fig_bar.add_vline(x=0.60, line_dash="dash", line_color=NEON_GOLD, opacity=0.5)
        fig_bar.add_vline(x=0.80, line_dash="dash", line_color=NEON_RED, opacity=0.5)
        fig_bar.update_layout(
            paper_bgcolor=BG_DARK, plot_bgcolor=BG_PANEL,
            font=dict(color="#C9D1D9", family="monospace"),
            xaxis=dict(
                range=[0, 1.05], gridcolor=GRID_COLOR,
                title="Anomaly Score", tickfont=dict(size=10)
            ),
            yaxis=dict(gridcolor=GRID_COLOR, tickfont=dict(size=10)),
            margin=dict(l=10, r=60, t=20, b=40),
            height=460,
            showlegend=False,
        )
        st.plotly_chart(fig_bar, use_container_width=True)

    with col_right:
        st.markdown("### Highest anomaly scores")
        top5 = scores_df.head(5)
        for _, row in top5.iterrows():
            sc = row["anomaly_score"]
            color = NEON_RED if sc > 0.80 else NEON_GOLD if sc > 0.60 else NEON_BLUE
            name  = get_space_name(row["node_id"])
            st.markdown(f"""
            <div style="background:#161B22; border:1px solid #21262D;
                        border-left:3px solid {color}; border-radius:6px;
                        padding:10px 14px; margin:6px 0; font-family:monospace; font-size:0.8rem">
              <span style="color:{color}; font-weight:bold">ANOMALY SCORE</span>
              <span style="color:#8B949E; float:right">{sc:.4f}</span><br>
              <span style="color:#C9D1D9">{escape(str(name)[:30])}</span><br>
              <span style="color:#484F58; font-size:0.7rem">{escape(str(row['node_id'])[:24])}</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### 📈 Score Distribution")
        fig_hist = go.Figure(go.Histogram(
            x=scores_df["anomaly_score"],
            nbinsx=12,
            marker=dict(
                color=NEON_BLUE,
                line=dict(color=BG_DARK, width=0.8),
                pattern=dict(shape=""),
            ),
            opacity=0.8,
        ))
        fig_hist.add_vrect(x0=0.80, x1=1.05,
                           fillcolor=NEON_RED, opacity=0.08, line_width=0)
        fig_hist.add_vrect(x0=0.60, x1=0.80,
                           fillcolor=NEON_GOLD, opacity=0.06, line_width=0)
        fig_hist.update_layout(
            paper_bgcolor=BG_DARK, plot_bgcolor=BG_PANEL,
            font=dict(color="#C9D1D9", family="monospace", size=10),
            margin=dict(l=10, r=10, t=10, b=30),
            height=200,
            xaxis=dict(gridcolor=GRID_COLOR, title="Score"),
            yaxis=dict(gridcolor=GRID_COLOR, title="Count"),
            showlegend=False,
        )
        st.plotly_chart(fig_hist, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 2 — Sentinel (EKG Viewer)
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Anomaly overview":
    section_header(" ", "ANOMALY OVERVIEW",
                   "Sensor history and statistical screening scores")

    scores_df = get_anomaly_scores(top_n=20)
    node_options = scores_df["node_id"].tolist()
    labels = [f"{get_space_name(n)} [{n[:16]}]" for n in node_options]
    label_to_id = dict(zip(labels, node_options))

    col_ctrl, col_score = st.columns([2, 1])
    with col_ctrl:
        chosen_label = st.selectbox("Select node", labels)
        chosen_id    = label_to_id[chosen_label]

    with col_score:
        row = scores_df[scores_df["node_id"] == chosen_id]
        sc  = float(row["anomaly_score"].iloc[0]) if not row.empty else 0.0
        st.metric("Anomaly score", f"{sc:.4f}")

    # Manual node ID input
    custom_id = st.text_input("Or enter node ID manually:", placeholder="e.g. 1IjDNnD1b6tenKMZR0qHkx")
    target_id = custom_id.strip() if custom_id.strip() else chosen_id

    if st.button("Review sensor history"):
        with st.spinner(f"Loading sensor history for {target_id}…"):
            fig = get_ekg(target_id)
        st.plotly_chart(fig, use_container_width=True)

        # Inline summary
        space = get_space_name(target_id)
        st.markdown(f"""
        <div class="agent-card" style="border-left-color: {NEON_BLUE}">
        <strong style="color:{NEON_BLUE}">ANOMALY REVIEW</strong><br><br>
        Node: <code>{escape(str(target_id))}</code><br>
        Space: <strong>{escape(str(space))}</strong><br>
        Anomaly Score: <strong style="color:{NEON_RED if sc > 0.60 else NEON_GOLD}">{sc:.4f}</strong><br>
        <em>Run inference analysis to review the selected facility data.</em>
        </div>
        """, unsafe_allow_html=True)
    else:
        st.info("Select a node to view its sensor history.")

    # Always show top nodes table
    st.markdown("### 📋 Active Node Registry")
    display_df = scores_df.copy()
    display_df["Space Name"] = display_df["node_id"].apply(get_space_name)
    st.dataframe(
        display_df[["Space Name", "node_id", "anomaly_score"]]
        .rename(columns={"node_id": "Node ID", "anomaly_score": "Score"}),
        use_container_width=True,
        hide_index=True,
    )


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 3 — Spatial context
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Spatial context":
    section_header(" ", "SPATIAL CONTEXT",
                   "IFC space and adjacency mapping")

    scores_df = get_anomaly_scores(top_n=20)
    node_options = scores_df["node_id"].tolist()
    labels = [f"{get_space_name(n)} [{n[:16]}]" for n in node_options]
    label_to_id = dict(zip(labels, node_options))

    col_a, col_b = st.columns([2, 1])
    with col_a:
        chosen_label = st.selectbox("Select node", labels)
        chosen_id    = label_to_id[chosen_label]
    with col_b:
        space_info_key = None
        for k, v in MOCK_SPACES.items():
            if v["name"] in chosen_label or k in chosen_id:
                space_info_key = k
                break
        if space_info_key:
            info = MOCK_SPACES[space_info_key]
            st.metric("Floor", info["floor"])

    custom_id = st.text_input("Or enter node ID manually:", placeholder="SPACE_000",
                              key="curator_manual")
    target_id = custom_id.strip() if custom_id.strip() else chosen_id

    if st.button("Load spatial context"):
        with st.spinner("Loading IFC topology…"):
            fig = get_mr(target_id)
        st.plotly_chart(fig, use_container_width=True)

        # Show neighbour table
        space_name = get_space_name(target_id)
        st.markdown(f"### 📍 {space_name} — Neighbourhood Details")

        import networkx as nx
        from tools import _MOCK_GRAPH, MOCK_SPACES

        center = target_id if target_id in _MOCK_GRAPH else list(_MOCK_GRAPH.nodes)[0]
        neighbors = list(_MOCK_GRAPH.neighbors(center))

        rows = []
        for nb in neighbors:
            info = MOCK_SPACES.get(nb, {"name": nb, "floor": "?", "type": "?", "area_m2": "?"})
            sc_row = scores_df[scores_df["node_id"].str.contains(nb[-6:], regex=False)]
            score  = float(sc_row["anomaly_score"].iloc[0]) if not sc_row.empty else None
            rows.append({
                "Space": info["name"],
                "Floor": info["floor"],
                "Type": info["type"],
                "Area (m²)": info.get("area_m2", "?"),
                "Risk Score": f"{score:.4f}" if score else "N/A",
            })

        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No neighbours found for this node in the mock topology.")
    else:
        # Show the full IFC registry
        st.info("☝️ Select a node and click MAP to view its spatial neighbours.")
        st.markdown("### 🏛️ IFC Space Registry (Mock)")
        registry_rows = []
        for k, v in MOCK_SPACES.items():
            registry_rows.append({
                "ID": k,
                "Space Name": v["name"],
                "Floor": v["floor"],
                "Type": v["type"],
                "Area (m²)": v["area_m2"],
            })
        st.dataframe(pd.DataFrame(registry_rows), use_container_width=True, hide_index=True)


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 4 — Maintenance review
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Maintenance review":
    section_header(" ", "MAINTENANCE REVIEW",
                   "Anomaly scores for engineering review")

    scores_df = get_anomaly_scores(top_n=10)
    top3 = scores_df.head(3)

    st.markdown("### Anomaly scores for review")
    for i, (_, row) in enumerate(top3.iterrows()):
        sc   = row["anomaly_score"]
        name = get_space_name(row["node_id"])

        with st.expander(f"Node {i + 1} — {name} | Score: {sc:.4f}", expanded=(i == 0)):
            st.markdown(f"**Node ID:** `{row['node_id'][:24]}`")
            st.markdown(f"**Anomaly score:** `{sc:.4f}`")
            st.info(
                "This statistical indicator does not confirm a fault or determine "
                "maintenance actions. Verify the source data before review."
            )

    st.markdown("---")
    st.markdown("### Energy impact")
    st.info("Not estimated: no validated baseline or counterfactual energy model is configured.")


# ══════════════════════════════════════════════════════════════════════════════
#  PAGE 5 — Inference analysis
# ══════════════════════════════════════════════════════════════════════════════

elif page == "Inference analysis":
    section_header(" ", "Inference analysis",
                   "Multi-agent analysis with streamed status updates")

    # State init
    if "acps_v5_running"  not in st.session_state: st.session_state.acps_v5_running  = False
    if "acps_v5_result"   not in st.session_state: st.session_state.acps_v5_result   = None
    if "acps_v5_thoughts" not in st.session_state: st.session_state.acps_v5_thoughts = []
    if "acps_v5_error"    not in st.session_state: st.session_state.acps_v5_error    = None

    scores_df = get_anomaly_scores(top_n=10)
    node_options = scores_df["node_id"].tolist()
    labels = [f"{get_space_name(n)} [{n[:16]}]" for n in node_options]
    label_to_id = dict(zip(labels, node_options))

    col_cfg1, col_cfg2, col_cfg3 = st.columns([2, 1, 1])
    with col_cfg1:
        chosen_label = st.selectbox("Select node", labels)
        chosen_id    = label_to_id[chosen_label]
    with col_cfg2:
        row = scores_df[scores_df["node_id"] == chosen_id]
        sc  = float(row["anomaly_score"].iloc[0]) if not row.empty else 0.0
        st.metric("Anomaly score", f"{sc:.4f}")
    with col_cfg3:
        st.caption("Screening indicator only")

    st.markdown("---")

    # Agent manifest display
    st.markdown("### Analysis components")
    a1, a2, a3, a4 = st.columns(4)
    manifest = [
        (a1, "Sensor review", "Sensor history and anomaly scores", NEON_BLUE,
         "Screens recorded readings\nLists deviating channels"),
        (a2, "Spatial context", "IFC model mapping", NEON_GREEN,
         "Maps nodes to IFC spaces\nLists adjacent spaces"),
        (a3, "Maintenance review", "Evidence review", NEON_GOLD,
         "Lists items for personnel review\nDoes not estimate cost or savings"),
        (a4, "Engineering summary", "Evidence synthesis", "#A855F7",
         "Summarizes supplied findings\nStates limitations"),
    ]
    for col, name, role, color, desc in manifest:
        col.markdown(f"""
        <div style="background:#161B22; border:1px solid {color}44;
                    border-top:3px solid {color}; border-radius:6px;
                    padding:12px; text-align:center; font-family:monospace; font-size:0.8rem">
          <div style="color:{color}; font-weight:bold; font-size:0.95rem">{name}</div>
          <div style="color:#8B949E; font-size:0.7rem; margin:4px 0 8px">{role}</div>
          <div style="color:#C9D1D9; text-align:left">{desc.replace(chr(10),'<br>')}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown("")

    # Run button
    run_col, _ = st.columns([1, 3])
    with run_col:
        run_clicked = st.button("RUN ANALYSIS", disabled=st.session_state.acps_v5_running)

    if run_clicked:
        st.session_state.acps_v5_running  = True
        st.session_state.acps_v5_result   = None
        st.session_state.acps_v5_thoughts = []
        st.session_state.acps_v5_error    = None

    # ── Streaming execution ────────────────────────────────────────────────
    if st.session_state.acps_v5_running and st.session_state.acps_v5_result is None:

        # Display a review notice for elevated anomaly scores.
        if sc > 0.40:
            st.markdown("""
            <div style="background: linear-gradient(135deg,#2D0000,#1A0000);
                        border: 2px solid #FF004C; border-radius:6px;
                        padding:14px 18px; margin:12px 0;
                        font-family:'Share Tech Mono',monospace; font-size:0.9rem">
              <strong style="color:#FF6B6B">HIGH ANOMALY SCORE</strong><br>
              <span style="color:#FF6B6B">Review the source data. This indicator does not determine an emergency.</span><br>
              <span style="color:#FF6B6B">No physical action is initiated by this analysis.</span>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("### Agent status updates")
        thought_area = st.empty()
        progress     = st.progress(0, text="Initializing analysis…")

        thought_log: list[str] = []

        def _update_ui(msg: str):
            thought_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
            display = "\n".join(thought_log[-50:])
            thought_area.text(display)

        _update_ui("Starting analysis workflow.")
        _update_ui(f"Selected node: {chosen_id}")
        _update_ui(f"Anomaly score: {sc:.4f}")
        _update_ui("Checking local model availability.")
        progress.progress(10, text="Connecting to Ollama…")

        # Confirm Ollama availability before analysis.
        _ollama_ok, _ollama_msg = _check_ollama()
        if not _ollama_ok:
            _update_ui(f"❌ ABORT: {_ollama_msg}")
            st.session_state.acps_v5_error = _ollama_msg
            st.session_state.acps_v5_running = False
            st.rerun()

        _update_ui(f"✅ {_ollama_msg}")
        progress.progress(15, text="Ollama connected…")

        try:
            # Force-reload agents_core to pick up any code changes
            # (avoids Streamlit's module cache serving a broken version)
            import importlib
            import agents_core as _ac_mod
            importlib.reload(_ac_mod)
            run_inference_engine_crew  = _ac_mod.run_inference_engine_crew
            InferenceEngineCrewResult = _ac_mod.InferenceEngineCrewResult

            _update_ui(f"[INFO] agents_core loaded  |  LLM tier: {_ac_mod._LLM_TYPE}")
            _update_ui(f"[INFO] LLM value: {str(_ac_mod._LLM)[:60]}")
            if _ac_mod._LLM_ERROR:
                _update_ui(f"[WARN] LLM error log: {_ac_mod._LLM_ERROR}")
            progress.progress(20, text="Reviewing sensor data...")

            # error_container catches thread exceptions
            result_container: list = []
            error_container:  list = []

            def _run():
                try:
                    def _cb(msg):
                        thought_log.append(f"[{time.strftime('%H:%M:%S')}] {msg}")
                    res = run_inference_engine_crew(
                        node_id=chosen_id,
                        anomaly_score=sc,
                        thought_callback=_cb,
                    )
                    result_container.append(res)
                except Exception as _thread_exc:
                    # Full traceback captured from the worker thread
                    full_tb = traceback.format_exc()
                    error_container.append(
                        f"❌ Thread crashed: {type(_thread_exc).__name__}: {_thread_exc}\n"
                        f"{full_tb}"
                    )

            t = threading.Thread(target=_run, daemon=True)
            t.start()

            # Poll while running — flush thoughts every second
            dots = 0
            while t.is_alive():
                time.sleep(1)
                dots = (dots + 1) % 4
                pct = min(20 + (dots * 10), 92)
                progress.progress(pct, text=f"Agents working{'.' * (dots + 1)}")
                if thought_log:
                    display = "\n".join(thought_log[-50:])
                    thought_area.text(display)

            t.join()
            progress.progress(100, text="Processing complete.")

            # ── Result triage: thread error > bad result > success ────────────
            if error_container:
                st.session_state.acps_v5_error    = error_container[0]
                st.session_state.acps_v5_thoughts = thought_log
            elif result_container:
                res = result_container[0]
                # agents_core signals errors via director_output starting with keyword
                raw = res.raw_output or ""
                is_error = (
                    raw.startswith("[ERROR]") or
                    raw.startswith("[ABORT]") or
                    "FAILED" in raw[:120] or
                    "not initialised" in raw[:120]
                )
                if is_error:
                    st.session_state.acps_v5_error    = raw
                    st.session_state.acps_v5_thoughts = thought_log
                else:
                    st.session_state.acps_v5_result   = res
                    st.session_state.acps_v5_thoughts = thought_log
            else:
                st.session_state.acps_v5_error = (
                    "Agent thread returned no result and no exception.\n"
                    "Possible cause: run_inference_engine_crew() returned early or \n"
                    "Ollama stopped responding mid-generation.\n"
                    "Check the terminal for [DEBUG] output."
                )

        except ImportError as ie:
            st.session_state.acps_v5_error = (
                f"ImportError loading agents_core: {ie}\n\n"
                f"{traceback.format_exc()}\n\n"
                "Fix: pip install crewai langchain-ollama"
            )
        except Exception as e:
            st.session_state.acps_v5_error = (
                f"Unexpected dashboard error: {type(e).__name__}: {e}\n"
                f"{traceback.format_exc()}"
            )
        finally:
            st.session_state.acps_v5_running = False
            st.rerun()

    # ── Display results ─────────────────────────────────────────────────────
    if st.session_state.acps_v5_error:
        st.error(str(st.session_state.acps_v5_error))

        st.markdown("### Troubleshooting")
        st.code("""
# 1. Ensure Ollama is running:
ollama serve

# 2. Pull the required model:
ollama pull qwen2.5:3b

# 3. Install / upgrade dependencies:
py -3.12 -m pip install --upgrade crewai langchain-ollama

# 4. If Pydantic Validation Error persists, try:
py -3.12 -m pip install crewai[tools] --upgrade

# 5. Re-launch dashboard:
py -3.12 -m streamlit run dashboard_v2.py
        """, language="bash")
        # Show LLM diagnostic
        try:
            import agents_core as _diag
            st.markdown("**LLM Diagnostic:**")
            st.code(
                f"LLM tier  : {_diag._LLM_TYPE}\n"
                f"LLM type  : {type(_diag._LLM).__name__}\n"
                f"LLM value : {str(_diag._LLM)[:120]}\n"
                f"LLM error : {_diag._LLM_ERROR or 'none'}",
                language="text",
            )
        except Exception:
            pass


        # Inform users that the preview is not generated from facility data.
        st.markdown("---")
        st.info(
            "Static preview only. No facility measurements, diagnosis, or maintenance "
            "recommendations are represented."
        )

    elif st.session_state.acps_v5_result is not None:
        res = st.session_state.acps_v5_result

        # Thoughts replay
        st.markdown("### Execution log")
        with st.expander("View Agent Thought Stream", expanded=False):
            log_text = "\n".join(st.session_state.acps_v5_thoughts)
            st.text(log_text)

        st.markdown("---")
        st.markdown("### Agent reports")

        tab1, tab2, tab3, tab4 =         st.tabs(
            ["Sensor review", "Spatial context", "Maintenance review", "Engineering summary"]
        )

        with tab1:
            if res.sentinel_output:
                agent_card("Sensor review", res.sentinel_output, NEON_BLUE)
            else:
                st.info("Sensor review was not captured separately. See the engineering summary.")

        with tab2:
            if res.curator_output:
                agent_card("Spatial context", res.curator_output, NEON_GREEN)
            else:
                st.info("Spatial context was not captured separately. See the engineering summary.")

            # Show the spatial map too
            st.markdown("**Visual Map:**")
            fig_mr = get_mr(res.node_id)
            st.plotly_chart(fig_mr, use_container_width=True)

        with tab3:
            if res.optimizer_output:
                agent_card("Maintenance review", res.optimizer_output, NEON_GOLD)
            else:
                st.info("Maintenance review not captured. See the engineering summary.")

        with tab4:
            # Display the generated engineering summary.
            director_text = res.director_output or res.raw_output
            st.info("Generated text is not a safety or operating-status determination.")
            agent_card("Engineering summary", director_text)

        # EKG snapshot
        st.markdown("---")
        st.markdown("### ⚡ Sensor EKG Snapshot")
        fig_ekg = get_ekg(res.node_id)
        st.plotly_chart(fig_ekg, use_container_width=True)

    else:
        # Idle state
        st.markdown("""
        <div style="text-align:center; padding:60px 20px; color:#484F58;
                    font-family:'Share Tech Mono', monospace; font-size:0.9rem">
          <div style="font-size:3rem; margin-bottom:16px">🤖</div>
          <div style="color:#8B949E">Kavram is ready.</div>
          <div style="margin-top:8px">Select a node and run the analysis.</div>
          <div style="margin-top:4px; font-size:0.75rem">
            Requires: Ollama running locally with qwen2.5:3b
          </div>
        </div>
        """, unsafe_allow_html=True)

        # Still show demo visuals
        st.markdown("### 📡 Preview Visuals")
        demo_col1, demo_col2 = st.columns(2)
        with demo_col1:
            scores_df = get_anomaly_scores(top_n=5)
            demo_node = scores_df["node_id"].iloc[0]
            st.markdown(f"**EKG — {get_space_name(demo_node)}**")
            st.plotly_chart(get_ekg(demo_node), use_container_width=True)
        with demo_col2:
            st.markdown("**Spatial map — highest anomaly score**")
            st.plotly_chart(get_mr(demo_node), use_container_width=True)
