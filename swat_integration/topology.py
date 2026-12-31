"""
swat_integration/topology.py — SWaT P1-P6 Linear Directed Graph Topology
=========================================================================
Builds the 6-stage linear process topology (P1 -> P2 -> P3 -> P4 -> P5 -> P6)
using NetworkX DiGraph.
"""

import networkx as nx
from typing import List, Tuple

# ── Node and Edge Definitions ─────────────────────────────────────────────────
NODES: List[str] = ["P1", "P2", "P3", "P4", "P5", "P6"]

EDGES: List[Tuple[str, str]] = [
    ("P1", "P2"),
    ("P2", "P3"),
    ("P3", "P4"),
    ("P4", "P5"),
    ("P5", "P6")
]


def build_swat_topology() -> nx.DiGraph:
    """
    Constructs and returns the directed graph for SWaT P1-P6 processes.
    
    Returns:
        nx.DiGraph: Directed graph with 6 nodes and 5 sequential flow edges.
    """
    G = nx.DiGraph()
    G.add_nodes_from(NODES)
    G.add_edges_from(EDGES)
    return G


if __name__ == "__main__":
    g = build_swat_topology()
    print("[SWAT_TOPOLOGY] Successfully constructed NetworkX DiGraph:")
    print(f"  Nodes ({len(g.nodes)}): {list(g.nodes)}")
    print(f"  Edges ({len(g.edges)}): {list(g.edges)}")
