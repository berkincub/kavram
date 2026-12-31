import networkx as nx
import logging
import os
import json
from typing import List, Dict

class AkashicRecordsLite:
    """
    DIET AKASHIC RECORDS (Edge Mode):
    Ağır FAISS vektör arama motoru çöpe atıldı. RAM düşmanı embedding'ler yok.
    Bunun yerine kelime örtüşmesi (Jaccard Similarity / Keyword Match) ve SQLite kullanılır.
    """
    def __init__(self, storage_dir: str = ".akashic_lite"):
        self.storage_dir = storage_dir
        os.makedirs(self.storage_dir, exist_ok=True)
        self.graph_path = os.path.join(self.storage_dir, "lite_graph.gpickle")
        self._load_or_create_graph()

    def _load_or_create_graph(self):
        if os.path.exists(self.graph_path):
            try:
                self.graph = nx.read_gpickle(self.graph_path)
            except Exception:
                self.graph = nx.DiGraph()
        else:
            self.graph = nx.DiGraph()

    def ingest_crisis(self, event_id: str, description: str, physical_node: str):
        """Krizi Graph'a (Topoloji) kaydeder."""
        if event_id in self.graph: return
        
        self.graph.add_node(event_id, type="CRISIS", desc=description)
        self.graph.add_edge(physical_node, event_id, relation="GROUND_ZERO")
        logging.info(f"💾 [HAFİF MÜHÜR] {event_id} -> {physical_node}")
        
        # RAM'i temiz tutmak için ara sıra diske yaz
        if len(self.graph) % 10 == 0:
            nx.write_gpickle(self.graph, self.graph_path)

    def keyword_search(self, query: str, top_k: int = 2) -> List[Dict]:
        """RAM-Dostu Semantik Arama (Kelime Kesişimi)"""
        if len(self.graph) == 0: return []
        
        query_words = set(query.lower().split())
        results = []
        
        for n, data in self.graph.nodes(data=True):
            if data.get('type') != 'CRISIS': continue
            desc_words = set(data.get('desc', '').lower().split())
            # Jaccard benzerliği (Kesişim / Birleşim)
            intersection = len(query_words.intersection(desc_words))
            if intersection > 0:
                score = intersection / len(query_words.union(desc_words))
                results.append((score, n, data['desc']))
                
        results.sort(reverse=True, key=lambda x: x[0])
        
        context = []
        for score, e_id, desc in results[:top_k]:
            ground_zeros = [u for u, v, d in self.graph.in_edges(e_id, data=True) if d.get('relation') == 'GROUND_ZERO']
            context.append({
                "event_id": e_id,
                "description": desc,
                "match_score": round(score, 2),
                "ground_zeros": ground_zeros
            })
            
        return context

# Test
if __name__ == "__main__":
    mem = AkashicRecordsLite()
    mem.ingest_crisis("EVT_1", "Yüksek basınç sebebiyle boru patladı", "VALF_12")
    mem.ingest_crisis("EVT_2", "Soğutma sistemi sıvı sızıntısı", "CHILLER_01")
    
    print("\n🔍 RAM-Dostu Arama: 'basınç patladı'")
    res = mem.keyword_search("basınç patladı")
    print(json.dumps(res, indent=2, ensure_ascii=False))
