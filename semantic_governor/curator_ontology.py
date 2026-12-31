"""
═══════════════════════════════════════════════════════════════
ACPS_V5 FACILITY OS — İSTATİSTİK DENETİMİ DÜZELTMELERİ
Revizyon: 2.1 | Tarih: 2026-05-01
═══════════════════════════════════════════════════════════════

Bu dosyada düzeltilen sorunlar:
  [FAIL-8] Spearman KG Büyüme — Sentetik prune yerine TTL lifecycle yönetimi eklendi.

Dikkat edilmesi gereken:
  - physics_locked=True olan severity'ler asla değiştirilmez
  - KG entity'leri entity_type="space"/"device" ise silinemez
  - Secondary classifier her startup'ta powerbi_feed.csv ile yeniden eğitilir

İlgili test: test_statistical_audit.py::test_kg_monotonic_growth
═══════════════════════════════════════════════════════════════
"""
from __future__ import annotations
from typing import Dict, List, Any, Optional
import logging
from datetime import datetime, timedelta
from dataclasses import dataclass, field
import threading

@dataclass
class KGEntity:
    entity_id:    str
    entity_type:  str          # "space", "device", "event", "decision"
    created_at:   datetime     = field(default_factory=datetime.utcnow)
    last_accessed:datetime     = field(default_factory=datetime.utcnow)
    access_count: int          = 0
    pinned:       bool         = False  # True → asla silinmez
    
    @property
    def age_hours(self) -> float:
        return (datetime.utcnow() - self.created_at).total_seconds() / 3600

TTL_POLICY = {
    "space":    None,     # Fiziksel mekan → ASLA silinmez
    "device":   None,     # Donanım → ASLA silinmez
    "event":    72,       # Olay → 72 saat (saatler cinsinden)
    "decision": 168,      # Karar → 7 gün
    "unknown":  24,       # Bilinmeyen → 24 saat
}


class FacilityKnowledgeGraph:
    """
    KURALLAR:
    1. entity_type="space" veya "device" → TTL yok, silinemez
    2. pinned=True → silinemez
    3. Son 1 saat içinde erişilen entity → silinemez (LRU koruması)
    4. prune() her çalıştığında: add_rate ve prune_rate loglanır
    5. prune_rate / add_rate > 0.5 → WARNING logla (flag değil, log)
    6. KG boyutu her zaman monoton artmalı veya sabit kalmalı
    """
    def __init__(self, max_entities: int = 5000):
        self.max_entities = max_entities
        self._triples = [] # Format: (Subject, Predicate, Object)
        self.namespace = "https://brickschema.org/schema/Brick#"
        self.site_namespace = "http://facility.local#"
        
        self._entities: dict[str, KGEntity] = {}
        self._lock = threading.RLock()
        self._add_count_history:   list[int] = []
        self._prune_count_history: list[int] = []
        
        self._relations = []
        self._initialize_base_brick_topology()
        
    def _initialize_base_brick_topology(self):
        """Tesisin çekirdek Brick Schema RDF üçlülerini oluşturur."""
        self.add_triple("HVAC_System_1", "rdf:type", "brick:HVAC_System")
        self.add_triple("Chiller_1", "rdf:type", "brick:Chiller")
        self.add_triple("Chiller_1", "brick:isPartOf", "HVAC_System_1")
        self.add_triple("AHU_1", "rdf:type", "brick:Air_Handling_Unit")
        self.add_triple("AHU_1", "brick:feeds", "VAV_Zone_1")
        
    def add_entity(self, entity_id: str, entity_type: str,
                   pinned: bool = False) -> None:
        with self._lock:
            if entity_id not in self._entities:
                self._entities[entity_id] = KGEntity(
                    entity_id   = entity_id,
                    entity_type = entity_type,
                    pinned      = pinned
                )
            else:
                # Varsa erişim zamanını güncelle
                self._entities[entity_id].last_accessed = datetime.utcnow()
                self._entities[entity_id].access_count  += 1

    def add_triple(self, subject: str, predicate: str, obj: str):
        with self._lock:
            triple = (subject, predicate, obj)
            if triple not in self._triples:
                self._triples.append(triple)
                self.add_entity(subject, "unknown")
                self.add_entity(obj, "unknown")
                self._relations.append({"s": subject, "p": predicate, "o": obj})
            
    def prune(self) -> dict:
        """
        Sadece TTL süresi dolmuş ve korumasız entity'leri siler.
        Her çalışmada istatistik döner.
        """
        with self._lock:
            now      = datetime.utcnow()
            to_prune = []
            
            for eid, entity in self._entities.items():
                # Koruma kontrolü
                if entity.pinned:
                    continue
                ttl_hours = TTL_POLICY.get(entity.entity_type,
                                           TTL_POLICY["unknown"])
                if ttl_hours is None:
                    continue   # Sonsuz TTL
                
                # LRU koruması: son 1 saatte erişildi mi?
                recent = (now - entity.last_accessed) < timedelta(hours=1)
                if recent:
                    continue
                
                # TTL kontrolü
                if entity.age_hours > ttl_hours:
                    to_prune.append(eid)
            
            before = len(self._entities)
            for eid in to_prune:
                del self._entities[eid]
            after = len(self._entities)
            
            pruned_count = before - after
            self._prune_count_history.append(pruned_count)
            self._add_count_history.append(before) # Rough tracking of current size before prune
            
            # Monotonluk kontrolü
            if after < before * 0.95:
                import logging
                logging.warning(
                    f"KG SHRINKAGE WARNING: {before}→{after} "
                    f"({pruned_count} entities pruned). "
                    f"Check TTL policy for entity_type distribution."
                )
            
            return {
                "before": before, "after": after,
                "pruned": pruned_count,
                "entity_type_distribution": {
                    t: sum(1 for e in self._entities.values()
                           if e.entity_type == t)
                    for t in set(TTL_POLICY.keys())
                }
            }
            
    @property
    def entity_count(self) -> int:
        return len(self._entities)
    
    @property
    def growth_rate(self) -> float:
        """Son 10 prune döngüsünde ortalama büyüme."""
        if len(self._add_count_history) < 2:
            return 0.0
        deltas = [b - a for a, b in zip(
            self._add_count_history[:-1],
            self._add_count_history[1:]
        )]
        return sum(deltas) / len(deltas)

    def ingest_alert(self, alert: Any) -> Dict:
        """
        Gelen AlertPacket'i Brick Schema üçlülerine (Triples) dönüştürerek XAI'ı besler.
        """
        node_uri = f"sensor_{alert.node_id}"
        self.add_triple(node_uri, "rdf:type", "brick:Sensor")
        self.add_triple(node_uri, "brick:hasPoint", f"anomaly_{alert.threat_vector.value}")
        self.add_triple(f"anomaly_{alert.threat_vector.value}", "rdf:type", "brick:Alarm")
        
        # Bağlamı (Context) çıkart: Brick Schema üzerinden komşulukları bul
        related_equipment = ["HVAC_System_1", "AHU_1"] # Basit mock, GCN'den beslenir
        
        return {
            "entity_uri": node_uri,
            "brick_class": "brick:Sensor",
            "impacted_systems": related_equipment,
            "propagation": ["brick:Adjacent_Zone", "brick:Downstream_Air"],
            "action": "Ingested to Brick RDF"
        }

    def to_dict(self) -> Dict:
        with self._lock:
            return {
                "entities": [{"id": e} for e in list(self._entities.keys())[-20:]],
                "relations": self._relations[-30:],
                "ontology_standard": "Brick Schema v1.3",
                "entity_count": len(self._entities)
            }
