import json
import numpy as np
from pathlib import Path
import math

ROOT = Path(__file__).parent

def generate_topology_visuals():
    print("[VISUALIZER] Generating spatial topology visualization and report...")
    
    from kavram.core.config import SESSION_OUTPUTS_DIR
    outputs_dir = SESSION_OUTPUTS_DIR
    mapping_path = outputs_dir / "asset_mapping.json"
    adj_path = outputs_dir / "adjacency_matrix.npy"
    nodes_path = outputs_dir / "mapped_nodes.json"
    
    if not (mapping_path.exists() and adj_path.exists() and nodes_path.exists()):
        print("[VISUALIZER] Error: Topology matrices or asset mappings are missing in outputs/.")
        return
        
    # Load files
    with open(nodes_path, "r", encoding="utf-8") as f:
        node_ids = json.load(f)
    with open(mapping_path, "r", encoding="utf-8") as f:
        mapping = json.load(f)
    A = np.load(str(adj_path))
    
    n_nodes = len(node_ids)
    id2idx = {nid: i for i, nid in enumerate(node_ids)}
    
    # Map GID to Sensor/Name
    gid_to_sensor = {item["ifc_space_guid"]: item["dataset_sensor_id"] for item in mapping}
    sensor_to_gid = {item["dataset_sensor_id"]: item["ifc_space_guid"] for item in mapping}
    
    # 1. Compile Connectivity (excluding self-loops)
    connectivity = {nid: [] for nid in node_ids}
    edge_list = []
    
    for i in range(n_nodes):
        for j in range(i+1, n_nodes):
            if A[i, j] > 0.0:
                u, v = node_ids[i], node_ids[j]
                connectivity[u].append(v)
                connectivity[v].append(u)
                edge_list.append((u, v))
                
    # 2. Draw Graph using Matplotlib
    try:
        import matplotlib
        matplotlib.use('Agg')  # headless mode
        import matplotlib.pyplot as plt
        
        plt.figure(figsize=(12, 10))
        ax = plt.gca()
        
        # Calculate positions in a circle (Circular Layout)
        positions = {}
        for idx, nid in enumerate(node_ids):
            angle = (2 * math.pi * idx) / n_nodes
            x = math.cos(angle)
            y = math.sin(angle)
            positions[nid] = (x, y)
            
        # Draw edges
        for u, v in edge_list:
            x_coords = [positions[u][0], positions[v][0]]
            y_coords = [positions[u][1], positions[v][1]]
            plt.plot(x_coords, y_coords, color='#b0c4de', alpha=0.7, linewidth=1.5, zorder=1)
            
        # Draw nodes
        x_nodes = [positions[nid][0] for nid in node_ids]
        y_nodes = [positions[nid][1] for nid in node_ids]
        
        # Color nodes by connectivity degree
        degrees = [len(connectivity[nid]) for nid in node_ids]
        max_deg = max(degrees) if degrees else 1
        colors = [plt.cm.plasma(deg / max_deg) for deg in degrees]
        
        plt.scatter(x_nodes, y_nodes, s=600, color=colors, edgecolors='#2f4f4f', linewidths=2, zorder=2)
        
        # Label nodes
        for nid in node_ids:
            x, y = positions[nid]
            # Offset text slightly to prevent overlap
            offset_x = x * 1.15
            offset_y = y * 1.15
            
            # Draw node label
            plt.text(x, y, str(node_ids.index(nid)), color='white', weight='bold',
                     ha='center', va='center', zorder=3, fontsize=9)
            plt.text(offset_x, offset_y, nid, color='#2f4f4f', weight='bold',
                     ha='center', va='center', fontsize=8, zorder=4,
                     bbox=dict(boxstyle='round,pad=0.2', facecolor='white', alpha=0.8, edgecolor='none'))
                     
        plt.title(f"ACPS_V5 Spatial Graph Topology Map ({n_nodes} Nodes, {len(edge_list)} Connections)",
                  fontsize=14, weight='bold', pad=20, color='#1c1c1c')
        plt.axis('off')
        
        # Save plot
        img_path = outputs_dir / "topology_graph.png"
        plt.savefig(str(img_path), bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[VISUALIZER] Graph image saved successfully: {img_path}")
    except Exception as img_err:
        print(f"[VISUALIZER] Failed to generate Matplotlib plot: {img_err}")

    # 3. Generate Markdown Analysis Report
    report_path = outputs_dir / "topology_analysis_report.md"
    
    # Identify hubs and isolated components
    sorted_by_degree = sorted(connectivity.items(), key=lambda item: len(item[1]), reverse=True)
    hubs = [f"`{nid}` ({len(neighbors)} neighbors)" for nid, neighbors in sorted_by_degree[:3] if len(neighbors) > 0]
    isolated = [f"`{nid}`" for nid, neighbors in connectivity.items() if len(neighbors) == 0]
    
    density = (2 * len(edge_list)) / (n_nodes * (n_nodes - 1)) if n_nodes > 1 else 0.0
    
    report_content = []
    report_content.append(f"# ACPS_V5 Spatial Graph Topology Analysis Report\n")
    report_content.append(f"**Report Generated at:** {np.datetime64('now')}\n")
    
    report_content.append(f"## 📊 Graph Metrics")
    report_content.append(f"*   **Total Mapped Nodes (Rooms):** {n_nodes}")
    report_content.append(f"*   **Total Spatial Connections (Edges):** {len(edge_list)}")
    report_content.append(f"*   **Graph Density:** {density:.4f}")
    report_content.append(f"*   **Highly Connected Hubs:** {', '.join(hubs) if hubs else 'None'}")
    report_content.append(f"*   **Isolated/Disconnected Rooms:** {', '.join(isolated) if isolated else 'None'}\n")
    
    report_content.append(f"## 🗺️ Asset Mapping & Connectivity Registry")
    report_content.append(f"The following table maps the CSV sensor dataset keys to the physical IFC spaces and documents their neighboring rooms inside the compiled GCN topology:\n")
    
    report_content.append(f"| Index | Sensor ID | IFC Space GlobalID | Neighbors (Connected Rooms) |")
    report_content.append(f"|---|---|---|---|")
    
    for idx, nid in enumerate(node_ids):
        gid = sensor_to_gid.get(nid, "N/A")
        neighbors_formatted = ", ".join([f"`{nbr}`" for nbr in connectivity[nid]]) if connectivity[nid] else "*None*"
        report_content.append(f"| {idx} | `{nid}` | `{gid}` | {neighbors_formatted} |")
        
    report_content.append(f"\n## ⚠️ Topology Integrity Check")
    if isolated:
        report_content.append(f"> [!WARNING]")
        report_content.append(f"> There are disconnected spaces in the model: {', '.join(isolated)}. These spaces will be unable to propagate anomaly message-passing to their neighbors.")
    else:
        report_content.append(f"> [!NOTE]")
        report_content.append(f"> Graph topology is fully connected. Spectral propagation algorithms (Laplacian Gap) will calculate correctly across all rooms.")
        
    try:
        with open(report_path, "w", encoding="utf-8") as rf:
            rf.write("\n".join(report_content))
        print(f"[VISUALIZER] Detailed markdown report saved: {report_path}")
    except Exception as rep_err:
        print(f"[VISUALIZER] Failed to write markdown report: {rep_err}")

if __name__ == "__main__":
    generate_topology_visuals()
