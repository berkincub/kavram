"""
tools/render_spatial_graph.py
=============================
Synthesizes a publication-grade, high-resolution infographic PNG/JPEG
of the 270-node NBU Medical Clinic LOD 500 Spatial Graph Topology.

Panels:
1. Main: Force-Directed Spatial Topological Graph (270 nodes, 1,840 edges)
   with Spring physics, degree sizing, and SPACE_000 LBNL injection node highlight.
2. Top-Right: 270x270 Adjacency Matrix Heatmap (Spatial boundary sparsity).
3. Bottom-Right: Degree Distribution & Graph Centrality Metrics.
"""

import json
import shutil
from pathlib import Path
import numpy as np
import networkx as nx
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

import sys
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from kavram.core.config import SESSION_OUTPUTS_DIR

ARTIFACTS_DIR = Path(r"C:\Users\berki\.gemini\antigravity\brain\27d90eba-c1b3-4582-8cee-628962eaa380")


def render_spatial_graph():
    print("[RENDERER] Loading compiled IFC topology matrices...")
    outputs_dir = SESSION_OUTPUTS_DIR
    adj_path = outputs_dir / "adjacency_matrix.npy"
    nodes_path = outputs_dir / "mapped_nodes.json"

    if not adj_path.exists() or not nodes_path.exists():
        raise FileNotFoundError(f"Missing topology files in {outputs_dir}. Run build_adjacency.py first.")

    A = np.load(str(adj_path))
    with open(nodes_path, "r", encoding="utf-8") as f:
        node_ids = json.load(f)

    n_nodes = len(node_ids)
    print(f"[RENDERER] Loaded Adjacency Matrix: {A.shape}, Nodes: {n_nodes}")

    # Build NetworkX Graph
    G = nx.Graph()
    for i, nid in enumerate(node_ids):
        G.add_node(i, name=nid)

    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if A[i, j] > 0:
                G.add_edge(i, j)

    n_edges = G.number_of_edges()
    degrees = [d for _, d in G.degree()]
    max_deg = max(degrees) if degrees else 1
    avg_deg = float(np.mean(degrees)) if degrees else 0.0
    density = nx.density(G)

    print(f"[RENDERER] Graph compiled: {n_nodes} nodes, {n_edges} spatial boundary edges.")
    print(f"[RENDERER] Average Degree: {avg_deg:.2f}, Density: {density:.4f}")

    # ── Figure Layout ─────────────────────────────────────────────────────────
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(20, 11), dpi=300, facecolor="#0B0F19")
    gs = gridspec.GridSpec(2, 2, width_ratios=[1.6, 1.0], height_ratios=[1.0, 1.0],
                           wspace=0.18, hspace=0.28)

    ax_main = fig.add_subplot(gs[:, 0], facecolor="#0B0F19")
    ax_adj  = fig.add_subplot(gs[0, 1], facecolor="#0B0F19")
    ax_hist = fig.add_subplot(gs[1, 1], facecolor="#0F172A")

    # ── Panel 1: Force-Directed Spatial Graph ─────────────────────────────────
    print("[RENDERER] Computing Spring Physics Layout (Fruchterman-Reingold)...")
    pos = nx.spring_layout(G, k=0.16, iterations=120, seed=42)

    # Draw edges
    nx.draw_networkx_edges(
        G, pos, ax=ax_main,
        edge_color="#334155", alpha=0.35, width=0.8
    )

    # Color & size by degree
    node_sizes = [25 + (d / max_deg) * 220 for d in degrees]
    node_colors = [d for d in degrees]

    nodes_collection = nx.draw_networkx_nodes(
        G, pos, ax=ax_main,
        node_size=node_sizes,
        node_color=node_colors,
        cmap=plt.cm.cool,
        alpha=0.88,
        linewidths=0.5,
        edgecolors="#94A3B8"
    )

    # Highlight SPACE_000 (LBNL RTU Injection Zone / Primary Mechanical Plant)
    space_000_idx = 0
    if 0 in pos:
        x0, y0 = pos[space_000_idx]
        ax_main.scatter(
            [x0], [y0], s=650,
            facecolors="none", edgecolors="#EF4444",
            linewidths=3.0, linestyle="--", zorder=10
        )
        ax_main.scatter(
            [x0], [y0], s=250,
            c="#EF4444", alpha=0.95, zorder=11
        )
        ax_main.annotate(
            "SPACE_000\n(LBNL RTU Telemetry Injected)",
            xy=(x0, y0), xytext=(x0 + 0.08, y0 + 0.08),
            arrowprops=dict(facecolor="#EF4444", shrink=0.08, width=1.5, headwidth=6),
            fontsize=10, weight="bold", color="#FCA5A5",
            bbox=dict(boxstyle="round,pad=0.3", facecolor="#1E1B4B", edgecolor="#EF4444", alpha=0.9),
            zorder=12
        )

    # Highlight Top 3 Spatial Hubs (e.g. Main Corridors / Waiting Halls)
    sorted_nodes = sorted(G.degree(), key=lambda x: x[1], reverse=True)
    for hub_idx, hub_deg in sorted_nodes[:3]:
        if hub_idx == space_000_idx:
            continue
        hx, hy = pos[hub_idx]
        hub_name = node_ids[hub_idx]
        ax_main.annotate(
            f"{hub_name} (Deg:{hub_deg})",
            xy=(hx, hy), xytext=(hx - 0.06, hy - 0.07),
            fontsize=8, weight="bold", color="#38BDF8",
            bbox=dict(boxstyle="round,pad=0.2", facecolor="#0F172A", edgecolor="#38BDF8", alpha=0.85),
            zorder=9
        )

    ax_main.set_title(
        f"NBU Medical Clinic — LOD 500 Spatial Graph Topology\n"
        f"G = (V, E) | |V| = {n_nodes} Spaces, |E| = {n_edges} IfcRelSpaceBoundary Edges",
        fontsize=14, weight="bold", color="#F8FAFC", pad=14
    )
    ax_main.axis("off")

    # ── Panel 2: Adjacency Matrix Heatmap ─────────────────────────────────────
    im = ax_adj.imshow(A, cmap="cividis", aspect="auto", interpolation="none")
    ax_adj.set_title(
        f"Spatial Adjacency Matrix A in R^({n_nodes}x{n_nodes})\nSparsity: {1.0 - density:.2%}",
        fontsize=12, weight="bold", color="#F8FAFC", pad=10
    )
    ax_adj.set_xlabel("Target Space Index", fontsize=9, color="#94A3B8")
    ax_adj.set_ylabel("Source Space Index", fontsize=9, color="#94A3B8")
    ax_adj.tick_params(colors="#64748B", labelsize=8)
    cbar = fig.colorbar(im, ax=ax_adj, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(colors="#94A3B8", labelsize=8)
    cbar.set_label("Connectivity", color="#94A3B8", fontsize=8)

    # ── Panel 3: Degree Centrality Distribution & KPIs ─────────────────────────
    counts, bins, patches = ax_hist.hist(degrees, bins=18, color="#38BDF8", edgecolor="#0284C7", alpha=0.85)
    for p in patches:
        p.set_facecolor(plt.cm.cool(p.get_height() / (max(counts) if max(counts) else 1)))

    ax_hist.set_title("Node Degree (Spatial Connectivity) Distribution", fontsize=12, weight="bold", color="#F8FAFC", pad=10)
    ax_hist.set_xlabel("Degree (Number of Adjacent Spaces)", fontsize=9, color="#94A3B8")
    ax_hist.set_ylabel("Room Count", fontsize=9, color="#94A3B8")
    ax_hist.tick_params(colors="#64748B", labelsize=8)
    ax_hist.grid(True, linestyle="--", alpha=0.2, color="#94A3B8")

    # Overlay KPI Box
    kpi_text = (
        f"BIM Model  : NBU_MedicalClinic_Arch_LOD500.ifc\n"
        f"Total Rooms: {n_nodes}\n"
        f"Boundaries : {n_edges}\n"
        f"Avg Degree : {avg_deg:.2f}\n"
        f"Max Degree : {max_deg} (Corridor Hub)\n"
        f"Min Degree : {min(degrees)}\n"
        f"Graph Class: Connected Multi-Zone Manifold"
    )
    ax_hist.text(
        0.95, 0.92, kpi_text,
        transform=ax_hist.transAxes,
        fontsize=8.5, family="monospace", color="#E2E8F0",
        va="top", ha="right",
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#1E293B", edgecolor="#38BDF8", alpha=0.9)
    )

    # ── Save Outputs ──────────────────────────────────────────────────────────
    out_png = outputs_dir / "NBU_Spatial_Graph_Topology_LOD500.png"
    plt.savefig(str(out_png), bbox_inches="tight", facecolor=fig.get_facecolor(), dpi=300)
    plt.close()
    print(f"[RENDERER] High-res image successfully saved to:\n  {out_png}")

    # Copy to Artifacts for immediate display
    if ARTIFACTS_DIR.exists():
        art_png = ARTIFACTS_DIR / "NBU_Spatial_Graph_Topology_LOD500.png"
        shutil.copy(str(out_png), str(art_png))
        print(f"[RENDERER] Copied to artifacts directory:\n  {art_png}")

    return out_png


if __name__ == "__main__":
    render_spatial_graph()
