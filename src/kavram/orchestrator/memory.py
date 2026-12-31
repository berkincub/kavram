from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import networkx as nx
from networkx.readwrite import json_graph


PROTECTED_ENTITY_TYPES = frozenset({"space", "device"})


class AkashicMemoryStore:
    """Lightweight JSON-backed knowledge graph with Jaccard similarity retrieval."""

    def __init__(self, storage_path: Path):
        self.storage_path = Path(storage_path)
        self.graph: nx.DiGraph = nx.DiGraph()
        if self.storage_path.exists():
            self.load()

    def upsert_entity(
        self,
        entity_id: str,
        entity_type: str,
        attributes: dict[str, Any] | None = None,
    ) -> None:
        attrs = dict(attributes or {})
        attrs["entity_type"] = entity_type
        self.graph.add_node(entity_id, **attrs)

    def link_entities(self, src: str, dst: str, relation: str = "relates_to") -> None:
        self.graph.add_edge(src, dst, relation=relation)

    def delete_entity(self, entity_id: str) -> bool:
        if entity_id not in self.graph:
            return False
        etype = self.graph.nodes[entity_id].get("entity_type", "")
        if etype in PROTECTED_ENTITY_TYPES:
            return False
        self.graph.remove_node(entity_id)
        return True

    def query_similar(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        q_tokens = {tok.lower() for tok in query.split() if tok.strip()}
        scored: list[tuple[float, dict[str, Any]]] = []
        for nid, data in self.graph.nodes(data=True):
            text_parts = [str(nid)] + [str(v) for v in data.values()]
            n_tokens = {tok.lower() for part in text_parts for tok in part.split() if tok.strip()}
            union = q_tokens | n_tokens
            score = (len(q_tokens & n_tokens) / len(union)) if union else 0.0
            scored.append((score, {"id": nid, "score": score, **data}))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [item[1] for item in scored[:top_k]]

    def save(self) -> None:
        self.storage_path.parent.mkdir(parents=True, exist_ok=True)
        payload = json_graph.node_link_data(self.graph)
        self.storage_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        raw = json.loads(self.storage_path.read_text(encoding="utf-8"))
        self.graph = json_graph.node_link_graph(raw, directed=True)
