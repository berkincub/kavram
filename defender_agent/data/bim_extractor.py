"""
data/bim_extractor.py — Layer 1: BIM → Lightweight Graph
IFC file  ──IfcOpenShell──►  NetworkX DiGraph
NetworkX  ──PyG────────────►  torch_geometric.data.Data

Usage:
    from data.bim_extractor import BIMExtractor
    extractor = BIMExtractor(cfg.bim)
    pyg_data  = extractor.load("path/to/model.ifc")
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

import networkx as nx
import numpy as np
import torch
from loguru import logger
from torch_geometric.data import Data
from torch_geometric.utils import from_networkx

from config import BIMConfig

try:
    import ifcopenshell
    import ifcopenshell.util.element as ifc_util
    IFC_AVAILABLE = True
except ImportError:
    IFC_AVAILABLE = False
    logger.warning("ifcopenshell not installed — BIMExtractor in MOCK mode")


class NodeEncoder:
    """
    Converts raw IFC property strings → fixed-length float vectors.
    Swap with a proper embedding model (e.g. sentence-transformers) when ready.
    """
    OBJECT_TYPES = [
        "IfcWall", "IfcSlab", "IfcColumn", "IfcBeam", "IfcDoor", "IfcWindow",
        "IfcSpace", "IfcBuildingStorey", "IfcBuilding", "IfcSite",
        "IfcFlowSegment", "IfcFlowTerminal", "IfcSensor", "UNKNOWN",
    ]

    def __init__(self, feature_dim: int = 64):
        self.feature_dim = feature_dim
        self._type2idx = {t: i for i, t in enumerate(self.OBJECT_TYPES)}

    def encode(self, props: dict) -> np.ndarray:
        vec = np.zeros(self.feature_dim, dtype=np.float32)

        # one-hot: object type  (first 14 dims)
        obj_type = props.get("ObjectType", "UNKNOWN")
        idx = self._type2idx.get(obj_type, self._type2idx["UNKNOWN"])
        vec[idx] = 1.0

        # binary flags  (dims 14-17)
        vec[14] = float(props.get("LoadBearing", False))
        vec[15] = float(props.get("IsExternal", False))

        # continuous props — normalised heuristically  (dims 18-19)
        vec[18] = min(float(props.get("ThermalTransmittance", 0.0)) / 5.0, 1.0)

        # hash of GlobalId → stable pseudo-random dims (dims 20-31)
        gid = props.get("GlobalId", "")
        h = int(hashlib.md5(gid.encode()).hexdigest(), 16)
        for i in range(12):
            vec[20 + i] = ((h >> (i * 4)) & 0xF) / 15.0

        return vec


class BIMExtractor:
    """
    Main extraction pipeline.

    Steps:
        1. Parse IFC with IfcOpenShell
        2. Build NetworkX DiGraph (nodes = elements, edges = IFC relations)
        3. Encode node features
        4. Convert to torch_geometric.data.Data
    """

    def __init__(self, bim_cfg: BIMConfig):
        self.cfg = bim_cfg
        self.encoder = NodeEncoder()

    # ── Public API ─────────────────────────────────────────────────────────────

    def load(self, ifc_path: Optional[str] = None) -> Data:
        path = Path(ifc_path or self.cfg.ifc_path)
        cache_path = Path("data/graphs") / (path.stem + ".pt")

        if cache_path.exists():
            logger.info(f"Loading cached graph: {cache_path}")
            return torch.load(cache_path, weights_only=False)

        logger.info(f"Extracting graph from: {path}")
        nx_graph = self._ifc_to_networkx(path)
        pyg_data = self._networkx_to_pyg(nx_graph)

        torch.save(pyg_data, cache_path)
        logger.success(f"Graph saved → {cache_path}  "
                       f"[{pyg_data.num_nodes} nodes, {pyg_data.num_edges} edges]")
        return pyg_data

    def load_mock(self, num_nodes: int = 120, num_edges: int = 300) -> Data:
        """
        Returns a synthetic graph for testing without an IFC file.
        Node features match the real encoder's output dimensionality.
        """
        logger.warning("Using MOCK graph — no IFC file loaded")
        x = torch.randn(num_nodes, self.encoder.feature_dim)
        src = torch.randint(0, num_nodes, (num_edges,))
        dst = torch.randint(0, num_nodes, (num_edges,))
        edge_index = torch.stack([src, dst], dim=0)
        return Data(x=x, edge_index=edge_index, num_nodes=num_nodes)

    # ── Private helpers ────────────────────────────────────────────────────────

    def _ifc_to_networkx(self, path: Path) -> nx.DiGraph:
        if not IFC_AVAILABLE:
            raise RuntimeError("ifcopenshell not installed")

        model = ifcopenshell.open(str(path))
        G = nx.DiGraph()

        # ── Nodes: all IfcProduct elements ───────────────────────────────────
        for element in model.by_type("IfcProduct"):
            props = self._extract_properties(model, element)
            feat  = self.encoder.encode(props)
            G.add_node(
                element.GlobalId,
                x=feat,
                label=element.is_a(),
                name=getattr(element, "Name", "") or "",
                **{k: str(v) for k, v in props.items()},
            )

        # ── Edges: IFC spatial & connectivity relations ───────────────────────
        for rel_type in self.cfg.spatial_relations:
            for rel in model.by_type(rel_type):
                self._add_edges_from_relation(G, rel, rel_type)

        logger.debug(f"NetworkX graph: {G.number_of_nodes()} nodes, "
                     f"{G.number_of_edges()} edges")
        return G

    def _extract_properties(self, model, element) -> dict:
        props: dict = {
            "GlobalId":   element.GlobalId,
            "ObjectType": element.is_a(),
            "Name":       getattr(element, "Name", "") or "",
        }
        # Pull from PropertySets
        for key in self.cfg.node_feature_keys:
            try:
                val = ifc_util.get_pset(element, "Pset_WallCommon", key)
                if val is None:
                    val = ifc_util.get_pset(element, "Pset_SlabCommon", key)
                if val is not None:
                    props[key] = val
            except Exception:
                pass
        return props

    def _add_edges_from_relation(self, G: nx.DiGraph, rel, rel_type: str):
        try:
            if rel_type == "IfcRelAggregates":
                parent = rel.RelatingObject
                for child in rel.RelatedObjects:
                    if G.has_node(parent.GlobalId) and G.has_node(child.GlobalId):
                        G.add_edge(parent.GlobalId, child.GlobalId,
                                   relation=rel_type)

            elif rel_type == "IfcRelContainedInSpatialStructure":
                container = rel.RelatingStructure
                for elem in rel.RelatedElements:
                    if G.has_node(container.GlobalId) and G.has_node(elem.GlobalId):
                        G.add_edge(container.GlobalId, elem.GlobalId,
                                   relation=rel_type)

            elif rel_type == "IfcRelConnectsElements":
                a = rel.RelatingElement
                b = rel.RelatedElement
                if G.has_node(a.GlobalId) and G.has_node(b.GlobalId):
                    G.add_edge(a.GlobalId, b.GlobalId, relation=rel_type)

        except AttributeError:
            pass  # some relations have optional fields — skip gracefully

    def _networkx_to_pyg(self, G: nx.DiGraph) -> Data:
        # Build node feature matrix
        node_ids = list(G.nodes())
        id2idx   = {n: i for i, n in enumerate(node_ids)}

        x_list = [G.nodes[n].get("x", np.zeros(self.encoder.feature_dim))
                  for n in node_ids]
        x = torch.tensor(np.stack(x_list), dtype=torch.float)

        # Build edge_index
        edges = list(G.edges())
        if edges:
            src = [id2idx[u] for u, v in edges]
            dst = [id2idx[v] for u, v in edges]
            edge_index = torch.tensor([src, dst], dtype=torch.long)
        else:
            edge_index = torch.zeros((2, 0), dtype=torch.long)

        return Data(
            x=x,
            edge_index=edge_index,
            num_nodes=len(node_ids),
            node_ids=node_ids,  # keep GlobalIds for agent lookups
        )
