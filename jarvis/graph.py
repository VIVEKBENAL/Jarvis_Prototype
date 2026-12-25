"""In-memory weighted typed knowledge graph with dirty tracking, lifecycle, and persistence hooks."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

from .models import (
    ConceptNode,
    ContradictionRecord,
    KnowledgeEdge,
    Triple,
    clamp_unit,
    normalize_concept,
    normalize_relation,
    to_utc_timestamp,
)

DEFAULT_EXCLUSIVE_RELATIONS: frozenset[str] = frozenset(
    {
        "age",
        "born_in",
        "capital_of",
        "ceo_of",
        "founded_in",
        "has_age",
        "headquartered_in",
        "is_located_in",
        "lives_in",
        "located_in",
        "married_to",
        "spouse",
    }
)

DEFAULT_ANTONYM_RELATIONS: dict[str, str] = {
    "likes": "dislikes",
    "dislikes": "likes",
    "loves": "hates",
    "hates": "loves",
    "trusts": "distrusts",
    "distrusts": "trusts",
    "supports": "opposes",
    "opposes": "supports",
    "is_a": "is_not_a",
    "is_not_a": "is_a",
    "contains": "lacks",
    "lacks": "contains",
    "causes": "prevents",
    "prevents": "causes",
}

VALID_CONTRADICTION_POLICIES: frozenset[str] = frozenset(
    {"replace_weaker", "recency_wins", "weaken_existing", "keep_both"}
)


@dataclass
class GraphConfig:
    """Hyperparameters controlling edge weights, decay, pruning, and conflicts."""

    initial_weight: float = 1.0
    max_weight: float = 5.0
    min_weight: float = 0.1
    reinforce_delta: float = 0.5
    query_reinforce_delta: float = 0.1
    decay_factor: float = 0.9
    contradiction_penalty: float = 0.5
    contradiction_policy: str = "replace_weaker"
    exclusive_relations: frozenset[str] = DEFAULT_EXCLUSIVE_RELATIONS
    antonym_relations: dict[str, str] = field(
        default_factory=lambda: dict(DEFAULT_ANTONYM_RELATIONS)
    )

    def __post_init__(self) -> None:
        if self.contradiction_policy not in VALID_CONTRADICTION_POLICIES:
            raise ValueError(
                f"Unsupported contradiction_policy {self.contradiction_policy!r}; "
                f"expected one of {sorted(VALID_CONTRADICTION_POLICIES)}"
            )
        if not (0.0 < self.decay_factor <= 1.0):
            raise ValueError("decay_factor must be in (0.0, 1.0]")
        if self.min_weight < 0.0 or self.initial_weight <= 0.0 or self.max_weight < self.initial_weight:
            raise ValueError("Invalid weight bounds in GraphConfig")


class KnowledgeGraph:
    """Directed typed weighted concept graph supporting dynamic memory lifecycle."""

    def __init__(self, config: GraphConfig | None = None) -> None:
        self.config = config or GraphConfig()
        self.nodes: dict[str, ConceptNode] = {}
        self.edges: dict[tuple[str, str, str], KnowledgeEdge] = {}
        self.contradictions: list[ContradictionRecord] = []
        self._outgoing: dict[str, set[tuple[str, str, str]]] = {}
        self._incoming: dict[str, set[tuple[str, str, str]]] = {}
        self._alias_index: dict[str, str] = {}

        # Incremental change tracking for persistence
        self._dirty_nodes: set[str] = set()
        self._deleted_nodes: set[str] = set()
        self._dirty_edges: set[tuple[str, str, str]] = set()
        self._deleted_edges: set[tuple[str, str, str]] = set()
        self._persisted_contradiction_count: int = 0
        self._config_dirty: bool = True
        self._sync_origin: str | None = None

    @property
    def is_dirty(self) -> bool:
        """Whether the graph has unpersisted mutations."""
        return (
            bool(self._dirty_nodes)
            or bool(self._deleted_nodes)
            or bool(self._dirty_edges)
            or bool(self._deleted_edges)
            or self._config_dirty
            or len(self.contradictions) > self._persisted_contradiction_count
        )

    @property
    def dirty_count(self) -> int:
        """Number of unpersisted node, edge, and contradiction mutations."""
        new_contradictions = max(0, len(self.contradictions) - self._persisted_contradiction_count)
        return (
            len(self._dirty_nodes)
            + len(self._deleted_nodes)
            + len(self._dirty_edges)
            + len(self._deleted_edges)
            + new_contradictions
        )

    def mark_clean(self, sync_origin: str | None = None) -> None:
        """Clear dirty/deleted change trackers after a successful storage commit."""
        self._dirty_nodes.clear()
        self._deleted_nodes.clear()
        self._dirty_edges.clear()
        self._deleted_edges.clear()
        self._persisted_contradiction_count = len(self.contradictions)
        self._config_dirty = False
        if sync_origin is not None:
            self._sync_origin = sync_origin

    def _mark_node_dirty(self, node_id: str) -> None:
        self._deleted_nodes.discard(node_id)
        self._dirty_nodes.add(node_id)

    def _mark_node_deleted(self, node_id: str) -> None:
        self._dirty_nodes.discard(node_id)
        self._deleted_nodes.add(node_id)

    def _mark_edge_dirty(self, key: tuple[str, str, str]) -> None:
        self._deleted_edges.discard(key)
        self._dirty_edges.add(key)

    def _mark_edge_deleted(self, key: tuple[str, str, str]) -> None:
        self._dirty_edges.discard(key)
        self._deleted_edges.add(key)

    def restore_node(self, node: ConceptNode) -> None:
        """Insert a preconstructed node during storage load without marking it dirty."""
        self.nodes[node.id] = node
        self._outgoing.setdefault(node.id, set())
        self._incoming.setdefault(node.id, set())
        self._alias_index[node.id] = node.id
        for alias in node.aliases:
            alias_id = normalize_concept(alias)
            if alias_id:
                self._alias_index[alias_id] = node.id

    def restore_edge(self, edge: KnowledgeEdge) -> None:
        """Insert a preconstructed edge during storage load without marking it dirty."""
        self.edges[edge.key] = edge
        self._outgoing.setdefault(edge.source, set()).add(edge.key)
        self._incoming.setdefault(edge.target, set()).add(edge.key)

    def add_node(
        self,
        label: str,
        aliases: Iterable[str] | None = None,
        metadata: dict[str, Any] | None = None,
        now: float | datetime | None = None,
    ) -> ConceptNode:
        """Create or update a concept node identified by its normalized label."""
        ts = to_utc_timestamp(now)
        node_id = normalize_concept(label)
        if not node_id:
            raise ValueError("Concept label cannot be empty")

        display = " ".join(label.strip().split())
        node = self.nodes.get(node_id)
        if node is None:
            node = ConceptNode(
                id=node_id,
                label=display,
                created_at=ts,
                updated_at=ts,
            )
            self.nodes[node_id] = node
            self._outgoing.setdefault(node_id, set())
            self._incoming.setdefault(node_id, set())
        else:
            node.updated_at = ts

        node.register_alias(display)
        self._alias_index[node_id] = node_id
        if aliases:
            for alias in aliases:
                alias_id = normalize_concept(alias)
                if alias_id:
                    node.register_alias(alias)
                    self._alias_index[alias_id] = node_id
        if metadata:
            node.metadata.update(metadata)
        self._mark_node_dirty(node_id)
        return node

    def record_node_access(
        self, node_id: str, now: float | datetime | None = None
    ) -> None:
        """Increment a node's access counter and mark it dirty."""
        resolved = self._resolve_node_id(node_id)
        node = self.nodes.get(resolved)
        if node is None:
            return
        node.access_count += 1
        node.updated_at = to_utc_timestamp(now)
        self._mark_node_dirty(resolved)

    def get_node(self, label_or_id: str) -> ConceptNode | None:
        """Look up a node by normalized id or registered alias."""
        key = normalize_concept(label_or_id)
        if not key:
            return None
        resolved = self._alias_index.get(key, key)
        return self.nodes.get(resolved)

    def get_edge(self, subject: str, relation: str, obj: str) -> KnowledgeEdge | None:
        """Return an edge by subject, relation, and object labels or ids."""
        s_id = self._resolve_node_id(subject)
        o_id = self._resolve_node_id(obj)
        rel = normalize_relation(relation)
        return self.edges.get((s_id, rel, o_id))

    def _resolve_node_id(self, label_or_id: str) -> str:
        norm = normalize_concept(label_or_id)
        return self._alias_index.get(norm, norm)

    def _store_edge(self, edge: KnowledgeEdge) -> None:
        self.edges[edge.key] = edge
        self._outgoing.setdefault(edge.source, set()).add(edge.key)
        self._incoming.setdefault(edge.target, set()).add(edge.key)
        self._mark_edge_dirty(edge.key)

    def _remove_edge(self, key: tuple[str, str, str]) -> KnowledgeEdge | None:
        edge = self.edges.pop(key, None)
        if edge is None:
            return None
        if key[0] in self._outgoing:
            self._outgoing[key[0]].discard(key)
        if key[2] in self._incoming:
            self._incoming[key[2]].discard(key)
        self._mark_edge_deleted(key)
        return edge

    def _apply_conflict_to_edge(
        self,
        existing: KnowledgeEdge,
        incoming: Triple,
        reason: str,
        incoming_strength: float,
        ts: float,
    ) -> tuple[bool, ContradictionRecord]:
        """Resolve a conflict against one existing edge according to policy."""
        policy = self.config.contradiction_policy
        existing_key = existing.key
        existing.contradiction_count += 1
        existing.updated_at = ts

        if policy == "keep_both":
            self._mark_edge_dirty(existing_key)
            record = ContradictionRecord(
                incoming=incoming,
                existing_edge_key=existing_key,
                reason=reason,
                resolution="kept_both",
                timestamp=ts,
            )
            return True, record

        if policy == "recency_wins":
            self._remove_edge(existing_key)
            record = ContradictionRecord(
                incoming=incoming,
                existing_edge_key=existing_key,
                reason=reason,
                resolution="superseded_existing",
                timestamp=ts,
            )
            return True, record

        if policy == "weaken_existing":
            existing.weight *= self.config.contradiction_penalty
            if existing.weight < self.config.min_weight:
                self._remove_edge(existing_key)
                resolution = "superseded_existing"
            else:
                self._mark_edge_dirty(existing_key)
                resolution = "weakened_existing"
            record = ContradictionRecord(
                incoming=incoming,
                existing_edge_key=existing_key,
                reason=reason,
                resolution=resolution,
                timestamp=ts,
            )
            return True, record

        # Default: "replace_weaker"
        if incoming_strength >= existing.weight:
            self._remove_edge(existing_key)
            resolution = "superseded_existing"
            allow_incoming = True
        else:
            existing.weight = max(
                self.config.min_weight,
                existing.weight * self.config.contradiction_penalty,
            )
            self._mark_edge_dirty(existing_key)
            resolution = "rejected_incoming"
            allow_incoming = False

        record = ContradictionRecord(
            incoming=incoming,
            existing_edge_key=existing_key,
            reason=reason,
            resolution=resolution,
            timestamp=ts,
        )
        return allow_incoming, record

    def _find_conflicting_edges(
        self, s_id: str, rel: str, o_id: str
    ) -> list[tuple[KnowledgeEdge, str]]:
        """Identify existing edges that conflict with an incoming positive triple."""
        conflicts: list[tuple[KnowledgeEdge, str]] = []

        antonym = self.config.antonym_relations.get(rel)
        if antonym and (s_id, antonym, o_id) in self.edges:
            conflicts.append((self.edges[(s_id, antonym, o_id)], "antonym_relation_conflict"))

        if rel in self.config.exclusive_relations:
            for key in list(self._outgoing.get(s_id, ())):
                if key[1] == rel and key[2] != o_id:
                    edge = self.edges.get(key)
                    if edge is not None:
                        conflicts.append((edge, "exclusive_relation_conflict"))

        return conflicts

    def _handle_negated_triple(
        self, triple: Triple, s_id: str, rel: str, o_id: str, ts: float
    ) -> list[ContradictionRecord]:
        """Handle an explicitly negated triple by weakening or removing matching facts."""
        records: list[ContradictionRecord] = []
        existing = self.edges.get((s_id, rel, o_id))
        if existing is None:
            return records

        incoming_strength = max(self.config.min_weight, self.config.initial_weight * triple.confidence)
        existing.contradiction_count += 1
        existing.updated_at = ts

        if self.config.contradiction_policy == "keep_both":
            self._mark_edge_dirty(existing.key)
            resolution = "kept_both"
        elif (
            self.config.contradiction_policy == "recency_wins"
            or incoming_strength >= existing.weight
        ):
            self._remove_edge(existing.key)
            resolution = "removed_negated"
        else:
            existing.weight *= self.config.contradiction_penalty
            if existing.weight < self.config.min_weight:
                self._remove_edge(existing.key)
                resolution = "removed_negated"
            else:
                self._mark_edge_dirty(existing.key)
                resolution = "weakened_existing"

        record = ContradictionRecord(
            incoming=triple,
            existing_edge_key=(s_id, rel, o_id),
            reason="explicit_negation",
            resolution=resolution,
            timestamp=ts,
        )
        records.append(record)
        self.contradictions.append(record)
        return records

    def add_triple(
        self, triple: Triple, now: float | datetime | None = None
    ) -> tuple[KnowledgeEdge | None, list[ContradictionRecord]]:
        """Insert or reinforce a triple while checking for contradictions."""
        ts = to_utc_timestamp(now)
        cleaned = triple.normalized()
        if not cleaned.subject or not cleaned.relation or not cleaned.object:
            raise ValueError("Triple subject, relation, and object must be non-empty")

        s_id = self._resolve_node_id(cleaned.subject)
        o_id = self._resolve_node_id(cleaned.object)
        rel = cleaned.relation

        if cleaned.negated:
            records = self._handle_negated_triple(cleaned, s_id, rel, o_id, ts)
            return None, records

        incoming_strength = max(
            self.config.min_weight,
            self.config.initial_weight * clamp_unit(cleaned.confidence),
        )

        conflicts = self._find_conflicting_edges(s_id, rel, o_id)
        records: list[ContradictionRecord] = []
        allow_insert = True
        for existing, reason in conflicts:
            allow_this, record = self._apply_conflict_to_edge(
                existing, cleaned, reason, incoming_strength, ts
            )
            records.append(record)
            self.contradictions.append(record)
            if not allow_this:
                allow_insert = False

        if not allow_insert:
            return None, records

        self.add_node(cleaned.subject, now=ts)
        self.add_node(cleaned.object, now=ts)
        s_id = self._resolve_node_id(cleaned.subject)
        o_id = self._resolve_node_id(cleaned.object)

        key = (s_id, rel, o_id)
        if key in self.edges:
            edge = self.reinforce_edge(
                key,
                confidence=cleaned.confidence,
                source_text=cleaned.source_text,
                now=ts,
            )
            return edge, records

        source_texts = [cleaned.source_text] if cleaned.source_text else []
        edge = KnowledgeEdge(
            source=s_id,
            relation=rel,
            target=o_id,
            weight=min(self.config.max_weight, incoming_strength),
            confidence=cleaned.confidence,
            reinforcement_count=1,
            created_at=ts,
            updated_at=ts,
            last_accessed=ts,
            source_texts=source_texts,
        )
        self._store_edge(edge)
        return edge, records

    def add_triples(
        self, triples: Iterable[Triple], now: float | datetime | None = None
    ) -> tuple[list[KnowledgeEdge], list[ContradictionRecord]]:
        """Insert a sequence of triples and return active/updated edges and conflicts."""
        edges: list[KnowledgeEdge] = []
        all_conflicts: list[ContradictionRecord] = []
        for triple in triples:
            edge, conflicts = self.add_triple(triple, now=now)
            if edge is not None:
                edges.append(edge)
            all_conflicts.extend(conflicts)
        return edges, all_conflicts

    def reinforce_edge(
        self,
        key: tuple[str, str, str],
        delta: float | None = None,
        confidence: float = 1.0,
        source_text: str = "",
        now: float | datetime | None = None,
    ) -> KnowledgeEdge | None:
        """Strengthen an existing edge asymptotically toward max_weight."""
        edge = self.edges.get(key)
        if edge is None:
            return None

        ts = to_utc_timestamp(now)
        step = self.config.reinforce_delta if delta is None else delta
        conf = clamp_unit(confidence)
        max_w = self.config.max_weight
        headroom = max(0.0, 1.0 - (edge.weight / max_w))
        edge.weight = min(max_w, edge.weight + max(0.0, step) * conf * headroom)
        edge.confidence = max(edge.confidence, conf)
        edge.reinforcement_count += 1
        edge.updated_at = ts
        edge.last_accessed = ts
        if source_text and source_text not in edge.source_texts:
            edge.source_texts.append(source_text)
        self._mark_edge_dirty(key)
        return edge

    def decay(
        self,
        steps: float = 1.0,
        rate: float | None = None,
        now: float | datetime | None = None,
    ) -> int:
        """Apply exponential weight decay across all edges in the graph."""
        if steps < 0:
            raise ValueError("Decay steps must be non-negative")
        factor = self.config.decay_factor if rate is None else rate
        if not (0.0 < factor <= 1.0):
            raise ValueError("Decay rate must be in (0.0, 1.0]")
        if steps == 0 or not self.edges:
            return 0

        ts = to_utc_timestamp(now)
        multiplier = factor ** steps
        for key, edge in self.edges.items():
            edge.weight *= multiplier
            edge.updated_at = ts
            self._mark_edge_dirty(key)
        return len(self.edges)

    def decay_elapsed(
        self,
        now: float | datetime | None = None,
        step_seconds: float = 86400.0,
        rate: float | None = None,
    ) -> int:
        """Decay each edge proportionally to elapsed UTC seconds since its last update."""
        if step_seconds <= 0:
            raise ValueError("step_seconds must be positive")
        factor = self.config.decay_factor if rate is None else rate
        if not (0.0 < factor <= 1.0):
            raise ValueError("Decay rate must be in (0.0, 1.0]")
        if not self.edges:
            return 0

        ts = to_utc_timestamp(now)
        decayed = 0
        for key, edge in self.edges.items():
            elapsed = ts - edge.updated_at
            if elapsed <= 0:
                continue
            steps = elapsed / step_seconds
            edge.weight *= factor ** steps
            edge.updated_at = ts
            self._mark_edge_dirty(key)
            decayed += 1
        return decayed

    def prune(
        self, min_weight: float | None = None, prune_orphans: bool = True
    ) -> tuple[int, int]:
        """Remove edges below min_weight and optionally remove isolated nodes."""
        threshold = self.config.min_weight if min_weight is None else min_weight
        stale_keys = [key for key, edge in self.edges.items() if edge.weight < threshold]
        for key in stale_keys:
            self._remove_edge(key)

        pruned_nodes = 0
        if prune_orphans:
            orphan_ids = [
                nid
                for nid in list(self.nodes)
                if not self._outgoing.get(nid) and not self._incoming.get(nid)
            ]
            for nid in orphan_ids:
                node = self.nodes.pop(nid, None)
                self._outgoing.pop(nid, None)
                self._incoming.pop(nid, None)
                if node is not None:
                    for alias in node.aliases:
                        alias_id = normalize_concept(alias)
                        if self._alias_index.get(alias_id) == nid:
                            self._alias_index.pop(alias_id, None)
                    self._alias_index.pop(nid, None)
                self._mark_node_deleted(nid)
                pruned_nodes += 1

        return len(stale_keys), pruned_nodes

    def decay_and_prune(
        self,
        steps: float = 1.0,
        rate: float | None = None,
        min_weight: float | None = None,
        prune_orphans: bool = True,
        now: float | datetime | None = None,
    ) -> tuple[int, int]:
        """Apply decay followed by pruning of edges and orphan nodes."""
        self.decay(steps=steps, rate=rate, now=now)
        return self.prune(min_weight=min_weight, prune_orphans=prune_orphans)

    def neighbors(
        self,
        node_id: str,
        include_incoming: bool = True,
        min_weight: float = 0.0,
    ) -> list[KnowledgeEdge]:
        """Return incident edges for a node, ordered by descending weight."""
        resolved = self._resolve_node_id(node_id)
        keys = set(self._outgoing.get(resolved, ()))
        if include_incoming:
            keys.update(self._incoming.get(resolved, ()))
        edges = [
            self.edges[k]
            for k in keys
            if k in self.edges and self.edges[k].weight >= min_weight
        ]
        edges.sort(key=lambda e: (-e.weight, e.source, e.relation, e.target))
        return edges

    def all_triples(self) -> list[Triple]:
        """Return all active edges represented as display-label Triples."""
        result: list[Triple] = []
        for edge in sorted(self.edges.values(), key=lambda e: (-e.weight, e.source, e.relation, e.target)):
            src_label = self.nodes[edge.source].label if edge.source in self.nodes else edge.source
            tgt_label = self.nodes[edge.target].label if edge.target in self.nodes else edge.target
            result.append(
                Triple(
                    subject=src_label,
                    relation=edge.relation,
                    object=tgt_label,
                    confidence=edge.confidence,
                    source_text=edge.source_texts[0] if edge.source_texts else "",
                )
            )
        return result

    def stats(self) -> dict[str, Any]:
        """Return summary statistics about graph size and weights."""
        weights = [e.weight for e in self.edges.values()]
        return {
            "node_count": len(self.nodes),
            "edge_count": len(self.edges),
            "contradiction_count": len(self.contradictions),
            "avg_weight": sum(weights) / len(weights) if weights else 0.0,
            "max_weight": max(weights) if weights else 0.0,
            "min_weight": min(weights) if weights else 0.0,
        }

    def save(self, db_path: str | Path, incremental: bool = True) -> None:
        """Persist this graph to a SQLite database file."""
        from .storage import SQLiteStorage

        with SQLiteStorage(db_path) as storage:
            storage.save(self, incremental=incremental)

    @classmethod
    def load(cls, db_path: str | Path) -> KnowledgeGraph:
        """Load a KnowledgeGraph from an existing SQLite database file."""
        from .storage import SQLiteStorage

        with SQLiteStorage(db_path) as storage:
            return storage.load()
