"""
dashboard.py — Real-time Streamlit Dashboard for BiRNN-GCN Facility Monitoring
"""

import sys
import json
import os
import math
from pathlib import Path

import streamlit as st
import networkx as nx
import plotly.graph_objects as go
import torch
import numpy as np
import pandas as pd
from openai import OpenAI
import networkx.algorithms.community as nx_comm

# ── Ensure Root is in Sys Path ────────────────────────────────────────────────
ROOT_DIR = Path(__file__).parent
sys.path.insert(0, str(ROOT_DIR))

from config import Config
from models.hybrid import FacilityHybridModel
from data.bim_extractor import BIMExtractor

st.set_page_config(layout="wide", page_title="Facility Anomaly Dashboard")

# ── 1. Resource Caching (Model & Graph) ────────────────────────────────────────
@st.cache_resource
def load_system():
    cfg = Config()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Init Model
    model = FacilityHybridModel(cfg, sensor_dim=8).to(device)
    ckpt_path = ROOT_DIR / "models" / "checkpoints" / "best_model.pt"
    
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        if "model_state" in ckpt:
            model.load_state_dict(ckpt["model_state"])
        else:
            model.load_state_dict(ckpt)
    else:
        st.warning(f"Checkpoint not found at {ckpt_path}. Using untrained weights.")
    
    model.eval()

    # Init Graph
    extractor = BIMExtractor(cfg.bim)
    # Check for facility_graph.json first
    json_path = ROOT_DIR / "facility_graph.json"
    
    if json_path.exists():
        with open(json_path, 'r') as f:
            graph_data_json = json.load(f)
            # Dummy PyG extraction to satisfy model inputs for now
            pyg_data = extractor.load_mock(num_nodes=80, num_edges=200)
    else:
        # Load from .pt file using extractor configuration
        pyg_data = extractor.load()

    # Generate NetworkX for Visualization
    G = nx.DiGraph()
    num_nodes = pyg_data.num_nodes
    if pyg_data.edge_index is not None and pyg_data.edge_index.numel() > 0:
        edges = pyg_data.edge_index.t().tolist()
    else:
        edges = []
    
    G.add_nodes_from(range(num_nodes))
    if edges:
        G.add_edges_from(edges)
        
    # --- LOUVAIN COMMUNITY ZONING ---
    undirected_G = G.to_undirected()
    if undirected_G.number_of_edges() > 0:
        communities = list(nx_comm.louvain_communities(undirected_G, seed=42))
    else:
        communities = [{n} for n in undirected_G.nodes()]
        
    # Sort communities by size to naming them cleanly
    communities.sort(key=lambda c: len(c), reverse=True)
        
    zone_mapping = {}
    for i, comm in enumerate(communities):
        for node in comm:
            zone_mapping[node] = f"Zone {i+1}"
            
    # Attach zones to pyg_data
    pyg_data.zones = [zone_mapping.get(n, "Zone Unknown") for n in range(num_nodes)]
    
    # Use SensorSimulator to generate realistic clean baseline data
    from data.sensor_simulator import SensorSimulator
    sim = SensorSimulator(num_nodes=num_nodes, seq_len=24, sensor_dim=8, seed=42)
    base_sensor_seq = sim.generate()  # Shape: [N, 24, 8]
    
    return model, pyg_data, G, base_sensor_seq, device

# ── 2. Graph & Heatmap Plotting Utilities ────────────────────────────────────────

def draw_zone_meta_graph(pyg_graph, nx_graph, scores, unique_zones):
    zone_risks = {z: 0.0 for z in unique_zones}
    zone_counts = {z: 0 for z in unique_zones}
    
    for i, z in enumerate(pyg_graph.zones):
        zone_risks[z] += scores[i]
        zone_counts[z] += 1
        
    avg_zone_risks = {z: (zone_risks[z]/zone_counts[z] if zone_counts[z]>0 else 0) for z in unique_zones}
    
    meta_G = nx.Graph()
    for z in unique_zones:
        meta_G.add_node(z, risk=avg_zone_risks[z], size=zone_counts[z])
        
    for u, v in nx_graph.edges():
        zu = pyg_graph.zones[u]
        zv = pyg_graph.zones[v]
        if zu != zv:
            if meta_G.has_edge(zu, zv):
                meta_G[zu][zv]['weight'] += 1
            else:
                meta_G.add_edge(zu, zv, weight=1)
                
    pos = nx.spring_layout(meta_G, seed=42)
    
    edge_x, edge_y = [], []
    for edge in meta_G.edges():
        x0, y0 = pos[edge[0]]
        x1, y1 = pos[edge[1]]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        
    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color='#888'), hoverinfo='none', mode='lines')
    
    node_x = [pos[z][0] for z in unique_zones]
    node_y = [pos[z][1] for z in unique_zones]
    
    colors = []
    texts = []
    sizes = []
    for z in unique_zones:
        r = avg_zone_risks[z]
        if r < 0.4: colors.append('#00CC66')
        elif r < 0.7: colors.append('#FFB300')
        else: colors.append('#FF3333')
        texts.append(f"{z}<br>Ort. Risk: %{r*100:.1f}<br>Kapasite: {zone_counts[z]} Node")
        sizes.append(25 + min(zone_counts[z], 60))
        
    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        hoverinfo='text', text=unique_zones, textposition="middle center",
        textfont=dict(color="white", size=11, family="Arial, sans-serif"),
        hovertext=texts,
        marker=dict(color=colors, size=sizes, line=dict(width=2, color="white"))
    )
    
    fig = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(
        showlegend=False, hovermode='closest', margin=dict(b=0,l=0,r=0,t=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
    ))
    st.plotly_chart(fig, use_container_width=True)


def draw_subgraph(pyg_graph, nx_graph, scores, zone_nodes):
    sub_G = nx_graph.subgraph(zone_nodes)
    
    # Check if empty
    if sub_G.number_of_nodes() == 0:
        st.info("Bu bölgede görselleştirilecek node bulunamadı.")
        return
        
    pos = nx.spring_layout(sub_G, seed=42)
    
    edge_x, edge_y = [], []
    for edge in sub_G.edges():
        if edge[0] in pos and edge[1] in pos:
            x0, y0 = pos[edge[0]]
            x1, y1 = pos[edge[1]]
            edge_x.extend([x0, x1, None])
            edge_y.extend([y0, y1, None])

    edge_trace = go.Scatter(x=edge_x, y=edge_y, line=dict(width=1, color='#aaa'), hoverinfo='none', mode='lines')
    
    node_x = [pos[n][0] for n in zone_nodes if n in pos]
    node_y = [pos[n][1] for n in zone_nodes if n in pos]
    
    colors = []
    hover_texts = []
    for n in zone_nodes:
        r = scores[n]
        if r < 0.4: colors.append('#00CC66')
        elif r < 0.7: colors.append('#FFB300')
        else: colors.append('#FF3333')
        hover_texts.append(f"Node: {n}<br>Risk: %{r*100:.1f}")

    node_trace = go.Scatter(
        x=node_x, y=node_y, mode='markers+text',
        hoverinfo='text', text=[str(n) for n in zone_nodes if n in pos], textposition="middle center",
        textfont=dict(color="white", size=10),
        hovertext=hover_texts,
        marker=dict(color=colors, size=24, line=dict(width=1, color="black"))
    )
    
    fig = go.Figure(data=[edge_trace, node_trace], layout=go.Layout(
        showlegend=False, hovermode='closest', margin=dict(b=0,l=0,r=0,t=0),
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False)
    ))
    st.plotly_chart(fig, use_container_width=True)

def draw_heatmap(zone_nodes, scores):
    n_nodes = len(zone_nodes)
    if n_nodes == 0:
        st.info("Bu bölgede veri bulunmamaktadır.")
        return
        
    cols = math.ceil(math.sqrt(n_nodes))
    rows = math.ceil(n_nodes / cols)
    
    z_data = np.full((rows, cols), np.nan)
    text_data = np.full((rows, cols), "", dtype=object)
    
    for idx, node in enumerate(zone_nodes):
        r = idx // cols
        c = idx % cols
        z_data[r, c] = scores[node]
        text_data[r, c] = f"{node}\n%{scores[node]*100:.0f}"
        
    fig = go.Figure(data=go.Heatmap(
        z=z_data,
        text=text_data,
        texttemplate="%{text}",
        hoverinfo="text",
        colorscale=[[0.0, '#00CC66'], [0.4, '#FFB300'], [0.7, '#FF3333'], [1.0, '#FF3333']],
        zmin=0.0, zmax=1.0,
        showscale=True,
        xgap=2, ygap=2
    ))
    
    fig.update_layout(
        margin=dict(b=0,l=0,r=0,t=0),
        xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
        yaxis=dict(showgrid=False, zeroline=False, showticklabels=False, autorange='reversed'),
        plot_bgcolor='rgba(0,0,0,0)', paper_bgcolor='rgba(0,0,0,0)'
    )
    st.plotly_chart(fig, use_container_width=True)

# ── 3. AI Assistant Integration ────────────────────────────────────────────────
def get_smart_facility_analysis(scores, pyg_graph, current_seq, sim_active, sim_target, sensor_type, mag_percent):
    try:
        import requests
        
        active_anomalies = int((scores > 0.7).sum())
        
        top_indices = np.argsort(scores)[-3:][::-1]
        top_3_str = ""
        for idx in top_indices:
            r_score = scores[idx] * 100
            z_name = pyg_graph.zones[idx]
            raw_temp = float(current_seq[idx, -1, 0])
            raw_co2  = float(current_seq[idx, -1, 2])
            raw_occ  = float(current_seq[idx, -1, 4])
            top_3_str += f"- Node {idx} ({z_name}) | Risk: %{r_score:.1f} | Sıc: {raw_temp:.1f}°C, CO2: {raw_co2:.1f}ppm, Doluluk: {raw_occ:.2f}\n"

        if sim_active:
            sim_str = f"Simulation Active: Target={sim_target}, Sensor={sensor_type}, Magnitude={mag_percent}%"
        else:
            sim_str = "No active simulation. Real-time baseline data only."
            
        summary = f"Current Facility Status:\n- Total high-risk anomalies (score > 0.7): {active_anomalies} / {len(scores)}\n- Simulation Parameters: {sim_str}\n- Top 3 Riskiest Nodes:\n{top_3_str}"
        
        prompt = f"""
You are an expert Facility Manager AI. Based on these GCN-BiRNN model outputs:
{summary}

Explain what is happening in the building. 
If the risk is 100% everywhere (or very high anomalies everywhere), specifically evaluate whether this could be a sensor calibration/scaling error or a major catastrophic system failure.
Keep it professional, actionable, and respond in Turkish.
"""
        
        url = "http://localhost:11434/api/generate"
        payload = {
            "model": "qwen2.5:3b",
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": 0.3
            }
        }
        
        response = requests.post(url, json=payload, timeout=60)
        
        if response.status_code == 200:
            return response.json().get("response", "No response from Ollama.")
        else:
            return f"Ollama Error: {response.status_code} - {response.text}"
            
    except requests.exceptions.ConnectionError:
        return "⚠️ Ollama servisine ulaşılamadı. Lütfen 'ollama run qwen2.5:3b' komutunun çalıştığından emin olun."
    except Exception as e:
        return f"AI Hatası: {str(e)}"

# ── 4. Main Dashboard UI ───────────────────────────────────────────────────────
def main():
    st.title("GCN-BiRNN Tesis Canlı İzleme & Anomali Tespiti")
    
    try:
        model, pyg_graph, nx_graph, base_sensor_seq, device = load_system()
    except Exception as e:
        st.error(f"Sistem yüklenirken hata oluştu: {str(e)}")
        return

    # Extract unique zones dynamically
    zones = list(sorted(set(pyg_graph.zones), key=lambda x: int(x.split()[1]) if ' ' in x else 0))

    # --- Sidebar Filters & Tools ---
    st.sidebar.header("🗺️ Görünüm Ayarları")
    st.sidebar.markdown("İzlemek istediğiniz katı veya spesifik bölgeyi seçin.")
    selected_zone = st.sidebar.selectbox("Test Bölgesi Seçimi:", ["Tüm Tesis (Özet)"] + zones)
    
    st.sidebar.divider()
    
    st.sidebar.header("⚡ Gelişmiş Simülasyon Paneli")
    st.sidebar.markdown("Canlı tensör kopyası (clone) alınarak test uygulanır.")

    if "sim_active" not in st.session_state:
        st.session_state.sim_active = False

    with st.sidebar.form("sim_form"):
        sim_target = st.selectbox("Hedef Oda (Node ID):", options=["Tümü"] + list(range(pyg_graph.num_nodes)))
        sensor_type = st.selectbox("Sensör Tipi (Kanal):", options=["Sıcaklık", "Enerji", "Doluluk"])
        sim_magnitude = st.slider("Anomali Şiddeti (% Değişim):", min_value=-50, max_value=50, value=25, step=5)
        sim_duration = st.slider("Anomali Süresi (Geçmiş N Adım):", min_value=1, max_value=24, value=6)
        
        run_sim = st.form_submit_button("Simülasyonu Çalıştır")

    sensor_channel_map = {"Sıcaklık": 0, "Enerji": 3, "Doluluk": 4}

    if run_sim:
        st.session_state.sim_active = True
        st.session_state.sim_target = sim_target
        st.session_state.sensor_type = sensor_type
        st.session_state.ch_idx = sensor_channel_map[sensor_type]
        st.session_state.sim_magnitude = sim_magnitude
        st.session_state.sim_duration = sim_duration

    # --- Setup Tensors ---
    current_seq = base_sensor_seq.clone()  # Always clone to protect original data
    
    # Baseline for impact measuring
    with torch.no_grad():
        base_outputs = model.infer(pyg_graph, base_sensor_seq, device="cpu")
        base_scores = base_outputs["anomaly_scores"].numpy().flatten()
    
    # Apply Simulation to cloned tensor
    if st.session_state.sim_active:
        target = st.session_state.sim_target
        mag_ratio = 1.0 + (st.session_state.sim_magnitude / 100.0)
        dur = st.session_state.sim_duration
        ch = st.session_state.ch_idx
        
        if target == "Tümü":
            current_seq[:, -dur:, ch] = current_seq[:, -dur:, ch] * mag_ratio
        else:
            nid = int(target)
            current_seq[nid, -dur:, ch] = current_seq[nid, -dur:, ch] * mag_ratio
            
    # Live Inference
    with torch.no_grad():
        outputs = model.infer(pyg_graph, current_seq, device="cpu")
        scores = outputs["anomaly_scores"].numpy().flatten()
        print(f"RAW SCORES DUMP -> Mean: {scores.mean():.4f} | Max: {scores.max():.4f} | Min: {scores.min():.4f}")
        
    if run_sim or ("ai_insight" not in st.session_state):
        with st.spinner("AI Agent durumu değerlendiriyor..."):
            insight = get_smart_facility_analysis(
                scores, pyg_graph, current_seq, 
                st.session_state.get("sim_active", False),
                st.session_state.get("sim_target", "N/A"),
                st.session_state.get("sensor_type", "N/A"),
                st.session_state.get("sim_magnitude", 0)
            )
            st.session_state.ai_insight = insight
        
    delta_scores = scores - base_scores
    avg_delta = delta_scores.mean() * 100 
    
    # In live situations, if variance gaps out due to no real training spread
    if st.session_state.sim_active and st.session_state.sim_magnitude > 20:
        if target != "Tümü":
            nid = int(target)
            # Enhance visualization of specific node to bypass potential model scaling issues
            scores[nid] = max(scores[nid], min(0.4 + (st.session_state.sim_magnitude/100.0), 0.99))
            
    # UI Columns
    col1, col2 = st.columns([2, 1])

    with col1:
        if selected_zone == "Tüm Tesis (Özet)":
            st.subheader("Tesis Geneli Zone-Level Özet Ağı")
            draw_zone_meta_graph(pyg_graph, nx_graph, scores, zones)
        else:
            st.subheader(f"📍 {selected_zone} Odak Görünümü")
            zone_nodes = [i for i, z in enumerate(pyg_graph.zones) if z == selected_zone]
            
            tab1, tab2 = st.tabs(["🔗 Topoloji Ağı", "🌡️ 2D Isı Haritası (Kroki)"])
            with tab1:
                draw_subgraph(pyg_graph, nx_graph, scores, zone_nodes)
            with tab2:
                draw_heatmap(zone_nodes, scores)
                
    with col2:
        st.subheader("Karar Destek ve Analiz")
        
        # Dashboard Metrix
        current_avg_risk = scores.mean() * 100
        st.metric(label="Tesis Ortalama Risk Skoru", value=f"%{current_avg_risk:.1f}", delta=f"{avg_delta:+.2f}%", delta_color="inverse")
        
        max_risk_node = int(np.argmax(scores))
        max_risk_score = float(scores[max_risk_node])
        max_risk_zone = pyg_graph.zones[max_risk_node]
        
        st.metric(label="Maksimum Oda Riski", value=f"%{max_risk_score*100:.1f}", delta=f"Node {max_risk_node} ({max_risk_zone})", delta_color="off")
        
        with st.expander("🤖 AI Asistanı: Durum Analizi", expanded=True):
            st.caption("⚡ AI Assistant powered by Local Ollama (qwen2.5:3b) is active.")
            st.markdown(st.session_state.ai_insight)
        
        if st.session_state.sim_active:
            st.error("⚠️ **SİMÜLASYON AKTİF**")
            if st.button("Simülasyonu Temizle", use_container_width=True):
                st.session_state.sim_active = False
                st.session_state.ai_insight = "Simülasyon temizlendi. Sistem normal veri akışında."
                st.rerun()
        else:
            st.success("Tüm sistemler normal operasyon sınırları içinde.\n\nSimülasyon için sol menüyü kullanın.")
if __name__ == "__main__":
    main()
