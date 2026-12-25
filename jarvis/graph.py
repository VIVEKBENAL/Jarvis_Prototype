"""In-memory weighted typed knowledge graph with dirty tracking, lifecycle, merging, and persistence hooks."""

from __future__ import annotations

import copy
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable

from .models import (
    ConceptNode,
    ContradictionRecord,
    KnowledgeEdge,
    MergeRecord,
    Triple,
    clamp_unit,
    normalize_concept,
    normalize_relation,
    to_utc_timestamp,
)

if TYPE_CHECKING:
    from .reasoning.models import DerivedFact, InferenceConflict, ReasoningConfig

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


def _snapshot_node(node: ConceptNode) -> dict[str, Any]:
    return {
        "id": node.id,
        "label": node.label,
        "aliases": sorted(node.aliases),
        "created_at": float(node.created_at),
        "updated_at": float(node.updated_at),
        "access_count": int(node.access_count),
        "metadata": copy.deepcopy(node.metadata),
    }


def _node_from_snapshot(snap: dict[str, Any]) -> ConceptNode:
    return ConceptNode(
        id=str(snap["id"]),
        label=str(snap["label"]),
        aliases=set(snap.get("aliases", ())),
        created_at=float(snap["created_at"]),
        updated_at=float(snap["updated_at"]),
        access_count=int(snap.get("access_count", 0)),
        metadata=copy.deepcopy(snap.get("metadata", {})),
    )


def _snapshot_edge(edge: KnowledgeEdge) -> dict[str, Any]:
    return {
        "source": edge.source,
        "relation": edge.relation,
        "target": edge.target,
        "weight": float(edge.weight),
        "confidence": float(edge.confidence),
        "reinforcement_count": int(edge.reinforcement_count),
        "created_at": float(edge.created_at),
        "updated_at": float(edge.updated_at),
        "last_accessed": float(edge.last_accessed),
        "source_texts": list(edge.source_texts),
        "contradiction_count": int(edge.contradiction_count),
        "metadata": copy.deepcopy(edge.metadata),
    }


def _edge_from_snapshot(snap: dict[str, Any]) -> KnowledgeEdge:
    return KnowledgeEdge(
        source=str(snap["source"]),
        relation=str(snap["relation"]),
        target=str(snap["target"]),
        weight=float(snap["weight"]),
        confidence=float(snap["confidence"]),
        reinforcement_count=int(snap.get("reinforcement_count", 1)),
        created_at=float(snap["created_at"]),
        updated_at=float(snap["updated_at"]),
        last_accessed=float(snap["last_accessed"]),
        source_texts=list(snap.get("source_texts", ())),
        contradiction_count=int(snap.get("contradiction_count", 0)),
        metadata=copy.deepcopy(snap.get("metadata", {})),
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
        self.negated_facts: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.derived_facts: dict[tuple[str, str, str], DerivedFact] = {}
        self.inference_conflicts: list[InferenceConflict] = []
        self.reasoning_config: ReasoningConfig | None = None
        self.contradictions: list[ContradictionRecord] = []
        self.merge_history: list[MergeRecord] = []
        self._outgoing: dict[str, set[tuple[str, str, str]]] = {}
        self._incoming: dict[str, set[tuple[str, str, str]]] = {}
        self._alias_index: dict[str, str] = {}

        # Incremental change tracking for persistence
        self._dirty_nodes: set[str] = set()
        self._deleted_nodes: set[str] = set()
        self._dirty_edges: set[tuple[str, str, str]] = set()
        self._deleted_edges: set[tuple[str, str, str]] = set()
        self._dirty_negated: set[tuple[str, str, str]] = set()
        self._deleted_negated: set[tuple[str, str, str]] = set()
        self._dirty_merges: set[str] = set()
        self._deleted_contradiction_merge_ids: set[str] = set()
        self._persisted_contradiction_count: int = 0
        self._derived_dirty: bool = False
        self._config_dirty: bool = True
        self._sync_origin: str | None = None
        self._mutation_seq: int = 0

    @property
    def is_dirty(self) -> bool:
        """Whether the graph has unpersisted mutations."""
        return (
            bool(self._dirty_nodes)
            or bool(self._deleted_nodes)
            or bool(self._dirty_edges)
            or bool(self._deleted_edges)
            or bool(self._dirty_negated)
            or bool(self._deleted_negated)
            or bool(self._dirty_merges)
            or bool(self._deleted_contradiction_merge_ids)
            or self._derived_dirty
            or self._config_dirty
            or len(self.contradictions) > self._persisted_contradiction_count
        )

    @property
    def dirty_count(self) -> int:
        """Number of unpersisted node, edge, merge, and contradiction mutations."""
        new_contradictions = max(0, len(self.contradictions) - self._persisted_contradiction_count)
        return (
            len(self._dirty_nodes)
            + len(self._deleted_nodes)
            + len(self._dirty_edges)
            + len(self._deleted_edges)
            + len(self._dirty_negated)
            + len(self._deleted_negated)
            + len(self._dirty_merges)
            + len(self._deleted_contradiction_merge_ids)
            + (1 if self._derived_dirty else 0)
            + new_contradictions
        )

    def mark_clean(self, sync_origin: str | None = None) -> None:
        """Clear dirty/deleted change trackers after a successful storage commit."""
        self._dirty_nodes.clear()
        self._deleted_nodes.clear()
        self._dirty_edges.clear()
        self._deleted_edges.clear()
        self._dirty_negated.clear()
        self._deleted_negated.clear()
        self._dirty_merges.clear()
        self._deleted_contradiction_merge_ids.clear()
        self._persisted_contradiction_count = len(self.contradictions)
        self._derived_dirty = False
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

    def _reindex_node_aliases(self, node: ConceptNode) -> None:
        self._alias_index[node.id] = node.id
        for alias in node.aliases:
            alias_id = normalize_concept(alias)
            if alias_id:
                self._alias_index[alias_id] = node.id

    def _clear_aliases_for(self, *node_ids: str) -> None:
        targets = set(node_ids)
        for alias_key in [k for k, v in self._alias_index.items() if k in targets or v in targets]:
            self._alias_index.pop(alias_key, None)

    def restore_node(self, node: ConceptNode) -> None:
        """Insert a preconstructed node during storage load without marking it dirty."""
        self.nodes[node.id] = node
        self._outgoing.setdefault(node.id, set())
        self._incoming.setdefault(node.id, set())
        self._reindex_node_aliases(node)

    def restore_edge(self, edge: KnowledgeEdge) -> None:
        """Insert a preconstructed edge during storage load without marking it dirty."""
        self.edges[edge.key] = edge
        self._outgoing.setdefault(edge.source, set()).add(edge.key)
        self._incoming.setdefault(edge.target, set()).add(edge.key)

    def restore_merge(self, record: MergeRecord) -> None:
        """Append a preconstructed MergeRecord during storage load."""
        self.merge_history.append(record)

    def restore_negated_fact(
        self, key: tuple[str, str, str], payload: dict[str, Any]
    ) -> None:
        """Insert a preconstructed negated assertion during storage load."""
        self.negated_facts[key] = payload

    def restore_derived_fact(self, fact: DerivedFact) -> None:
        """Insert a preconstructed DerivedFact during storage load."""
        self.derived_facts[fact.key] = fact

    def restore_inference_conflict(self, conflict: InferenceConflict) -> None:
        """Append a preconstructed InferenceConflict during storage load."""
        self.inference_conflicts.append(conflict)

    def invalidate_derived_for_edges(
        self, edge_keys: Iterable[tuple[str, str, str]]
    ) -> int:
        """Remove any cached derived facts that match or depend on `edge_keys`."""
        targets = set(edge_keys)
        if not targets or not self.derived_facts:
            return 0
        stale = [
            key
            for key, df in self.derived_facts.items()
            if key in targets or any(src in targets for src in df.source_edge_keys)
        ]
        for key in stale:
            self.derived_facts.pop(key, None)
        if stale:
            self._derived_dirty = True
        return len(stale)

    def set_reasoning_results(
        self,
        derived: dict[tuple[str, str, str], DerivedFact],
        conflicts: list[InferenceConflict],
    ) -> None:
        """Replace cached derived facts and reasoning conflicts, tracking dirtiness."""
        prev_sig = {
            k: (df.rule, df.depth, round(df.confidence, 9), df.parent_keys, df.source_edge_keys)
            for k, df in self.derived_facts.items()
        }
        next_sig = {
            k: (df.rule, df.depth, round(df.confidence, 9), df.parent_keys, df.source_edge_keys)
            for k, df in derived.items()
        }
        prev_conf_sig = [
            (c.subject, c.relation, c.object, c.reason, c.resolution)
            for c in self.inference_conflicts
        ]
        next_conf_sig = [
            (c.subject, c.relation, c.object, c.reason, c.resolution)
            for c in conflicts
        ]
        if prev_sig != next_sig or prev_conf_sig != next_conf_sig:
            self._derived_dirty = True
        self.derived_facts = dict(derived)
        self.inference_conflicts = list(conflicts)

    def remove_edge(
        self, subject: str, relation: str, obj: str
    ) -> KnowledgeEdge | None:
        """Remove a stored edge by subject, relation, and object and invalidate dependents."""
        s_id = self._resolve_node_id(subject)
        o_id = self._resolve_node_id(obj)
        rel = normalize_relation(relation)
        return self._remove_edge((s_id, rel, o_id))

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
        resolved_id = self._alias_index.get(node_id, node_id)
        node = self.nodes.get(resolved_id)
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
            resolved_id = node_id
        else:
            node.updated_at = ts

        node.register_alias(display)
        self._alias_index[node_id] = resolved_id
        self._alias_index[resolved_id] = resolved_id
        if aliases:
            for alias in aliases:
                alias_id = normalize_concept(alias)
                if alias_id:
                    node.register_alias(alias)
                    self._alias_index[alias_id] = resolved_id
        if metadata:
            node.metadata.update(metadata)
        self._mark_node_dirty(resolved_id)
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
        self._mutation_seq += 1
        self.invalidate_derived_for_edges((edge.key,))

    def _remove_edge(self, key: tuple[str, str, str]) -> KnowledgeEdge | None:
        edge = self.edges.pop(key, None)
        if edge is None:
            return None
        if key[0] in self._outgoing:
            self._outgoing[key[0]].discard(key)
        if key[2] in self._incoming:
            self._incoming[key[2]].discard(key)
        self._mark_edge_deleted(key)
        self._mutation_seq += 1
        self.invalidate_derived_for_edges((key,))
        return edge

    def _apply_conflict_to_edge(
        self,
        existing: KnowledgeEdge,
        incoming: Triple,
        reason: str,
        incoming_strength: float,
        ts: float,
        merge_id: str | None = None,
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
                merge_id=merge_id,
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
                merge_id=merge_id,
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
                merge_id=merge_id,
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
            merge_id=merge_id,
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
        """Handle an explicitly negated triple by weakening/removing matching facts and blocking inference."""
        neg_key = (s_id, rel, o_id)
        prior = self.negated_facts.get(neg_key)
        texts = list(prior.get("source_texts", [])) if prior else []
        if triple.source_text and triple.source_text not in texts:
            texts.append(triple.source_text)
        self.negated_facts[neg_key] = {
            "confidence": clamp_unit(triple.confidence),
            "source_texts": texts,
            "timestamp": ts,
        }
        self._deleted_negated.discard(neg_key)
        self._dirty_negated.add(neg_key)
        self._mutation_seq += 1
        self.invalidate_derived_for_edges((neg_key,))

        records: list[ContradictionRecord] = []
        existing = self.edges.get(neg_key)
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
        if key in self.negated_facts and self.config.contradiction_policy != "keep_both":
            self.negated_facts.pop(key, None)
            self._dirty_negated.discard(key)
            self._deleted_negated.add(key)

        if key in self.edges:
            prev_conf = self.edges[key].confidence
            edge = self.reinforce_edge(
                key,
                confidence=cleaned.confidence,
                source_text=cleaned.source_text,
                now=ts,
            )
            if edge is not None and edge.confidence != prev_conf:
                self._mutation_seq += 1
                self.invalidate_derived_for_edges((key,))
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

    def preview_merge(
        self,
        source: str,
        target: str,
        drop_self_loops: bool = True,
    ) -> tuple[list[tuple[str, str, str]], list[str]]:
        """Preview self-loops and edge conflicts that merging source into target would produce."""
        s_id = self._resolve_node_id(source)
        t_id = self._resolve_node_id(target)
        if s_id not in self.nodes or t_id not in self.nodes or s_id == t_id:
            return [], []

        incident_keys = sorted(self._outgoing.get(s_id, set()) | self._incoming.get(s_id, set()))
        self_loops: list[tuple[str, str, str]] = []
        conflict_notes: list[str] = []

        for key in incident_keys:
            edge = self.edges.get(key)
            if edge is None:
                continue
            new_s = t_id if edge.source == s_id else edge.source
            new_o = t_id if edge.target == s_id else edge.target
            if new_s == new_o:
                if drop_self_loops:
                    self_loops.append(key)
                continue
            new_key = (new_s, edge.relation, new_o)
            if new_key not in self.edges:
                for existing, reason in self._find_conflicting_edges(new_s, edge.relation, new_o):
                    conflict_notes.append(
                        f"{reason}: {new_key} vs {existing.key}"
                    )

        return self_loops, conflict_notes

    def merge_nodes(
        self,
        source: str,
        target: str,
        *,
        score: float | None = None,
        reason: str = "manual",
        drop_self_loops: bool = True,
        now: float | datetime | None = None,
    ) -> MergeRecord:
        """Merge source node into surviving target node and log an undoable MergeRecord."""
        s_id = self._resolve_node_id(source)
        t_id = self._resolve_node_id(target)
        if s_id not in self.nodes:
            raise KeyError(f"Source node not found: {source!r}")
        if t_id not in self.nodes:
            raise KeyError(f"Target node not found: {target!r}")
        if s_id == t_id:
            raise ValueError(f"Cannot merge node {s_id!r} into itself")

        ts = to_utc_timestamp(now)
        merge_id = uuid.uuid4().hex
        source_node = self.nodes[s_id]
        target_node = self.nodes[t_id]

        source_node_snapshot = _snapshot_node(source_node)
        target_node_snapshot = _snapshot_node(target_node)

        removed_snapshots_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        modified_before_map: dict[tuple[str, str, str], dict[str, Any]] = {}
        created_set: set[tuple[str, str, str]] = set()
        self_loops_dropped: list[tuple[str, str, str]] = []
        conflicts_detected: list[dict[str, Any]] = []

        incident_keys = sorted(self._outgoing.get(s_id, set()) | self._incoming.get(s_id, set()))
        for key in incident_keys:
            edge = self.edges.get(key)
            if edge is None:
                continue

            if key not in created_set and key not in removed_snapshots_map:
                removed_snapshots_map[key] = _snapshot_edge(edge)
            self._remove_edge(key)

            new_s = t_id if edge.source == s_id else edge.source
            new_o = t_id if edge.target == s_id else edge.target
            new_key = (new_s, edge.relation, new_o)

            if new_s == new_o and drop_self_loops:
                self_loops_dropped.append(key)
                continue

            if new_key in self.edges:
                existing = self.edges[new_key]
                if new_key not in created_set and new_key not in modified_before_map:
                    modified_before_map[new_key] = _snapshot_edge(existing)
                self._combine_edge_into(existing, edge, ts)
                self._mark_edge_dirty(new_key)
                self._mutation_seq += 1
                self.invalidate_derived_for_edges((new_key,))
                continue

            # Redirected edge does not collide with an identical key; check semantic conflicts
            conflicts = self._find_conflicting_edges(new_s, edge.relation, new_o)
            allow_insert = True
            synthetic = Triple(
                subject=new_s,
                relation=edge.relation,
                object=new_o,
                confidence=edge.confidence,
                source_text=edge.source_texts[0] if edge.source_texts else "",
            )
            for conflicting_edge, conflict_reason in conflicts:
                conf_key = conflicting_edge.key
                pre_conf_snap = _snapshot_edge(conflicting_edge)
                allow_this, rec = self._apply_conflict_to_edge(
                    conflicting_edge,
                    synthetic,
                    conflict_reason,
                    edge.weight,
                    ts,
                    merge_id=merge_id,
                )
                self.contradictions.append(rec)
                conflicts_detected.append(
                    {
                        "reason": conflict_reason,
                        "resolution": rec.resolution,
                        "incoming_key": list(new_key),
                        "existing_key": list(conf_key),
                    }
                )
                if conf_key not in self.edges:
                    if conf_key in created_set:
                        created_set.discard(conf_key)
                    else:
                        modified_before_map.pop(conf_key, None)
                        if conf_key not in removed_snapshots_map:
                            removed_snapshots_map[conf_key] = pre_conf_snap
                else:
                    if conf_key not in created_set and conf_key not in modified_before_map:
                        modified_before_map[conf_key] = pre_conf_snap
                if not allow_this:
                    allow_insert = False

            if allow_insert:
                redirected = KnowledgeEdge(
                    source=new_s,
                    relation=edge.relation,
                    target=new_o,
                    weight=edge.weight,
                    confidence=edge.confidence,
                    reinforcement_count=edge.reinforcement_count,
                    created_at=edge.created_at,
                    updated_at=ts,
                    last_accessed=edge.last_accessed,
                    source_texts=list(edge.source_texts),
                    contradiction_count=edge.contradiction_count,
                    metadata=copy.deepcopy(edge.metadata),
                )
                self._store_edge(redirected)
                created_set.add(new_key)

        # Merge target node aliases, access count, and metadata
        target_node.aliases.update(source_node.aliases)
        target_node.register_alias(source_node.label)
        target_node.register_alias(source_node.id)
        target_node.access_count += source_node.access_count
        target_node.created_at = min(target_node.created_at, source_node.created_at)
        target_node.updated_at = ts
        for k, v in source_node.metadata.items():
            target_node.metadata.setdefault(k, copy.deepcopy(v))

        # Remove source node and update alias index
        self.nodes.pop(s_id, None)
        self._outgoing.pop(s_id, None)
        self._incoming.pop(s_id, None)
        for alias_key, target_val in list(self._alias_index.items()):
            if target_val == s_id:
                self._alias_index[alias_key] = t_id
        self._reindex_node_aliases(target_node)
        self._mark_node_deleted(s_id)
        self._mark_node_dirty(t_id)

        record = MergeRecord(
            merge_id=merge_id,
            source_id=s_id,
            target_id=t_id,
            timestamp=ts,
            score=score,
            reason=reason,
            drop_self_loops=drop_self_loops,
            reverted=False,
            reverted_at=None,
            source_node_snapshot=source_node_snapshot,
            target_node_snapshot=target_node_snapshot,
            removed_edges_snapshot=list(removed_snapshots_map.values()),
            modified_edges_before=list(modified_before_map.values()),
            created_edge_keys=sorted(created_set),
            self_loops_dropped=self_loops_dropped,
            conflicts_detected=conflicts_detected,
        )
        self.merge_history.append(record)
        self._dirty_merges.add(merge_id)
        return record

    def _combine_edge_into(
        self, existing: KnowledgeEdge, absorbed: KnowledgeEdge, ts: float
    ) -> None:
        existing.weight = min(self.config.max_weight, existing.weight + absorbed.weight)
        existing.confidence = max(existing.confidence, absorbed.confidence)
        existing.reinforcement_count += absorbed.reinforcement_count
        existing.contradiction_count += absorbed.contradiction_count
        existing.created_at = min(existing.created_at, absorbed.created_at)
        existing.updated_at = ts
        existing.last_accessed = max(existing.last_accessed, absorbed.last_accessed)
        for src in absorbed.source_texts:
            if src and src not in existing.source_texts:
                existing.source_texts.append(src)
        for k, v in absorbed.metadata.items():
            existing.metadata.setdefault(k, copy.deepcopy(v))

    def unmerge(
        self, merge_id: str | None = None, now: float | datetime | None = None
    ) -> MergeRecord:
        """Revert a previously logged merge, restoring nodes, edges, and aliases."""
        target_idx: int | None = None
        if merge_id is None:
            for idx in range(len(self.merge_history) - 1, -1, -1):
                if not self.merge_history[idx].reverted:
                    target_idx = idx
                    break
            if target_idx is None:
                raise ValueError("No active merge found to revert")
        else:
            for idx, rec in enumerate(self.merge_history):
                if rec.merge_id == merge_id:
                    target_idx = idx
                    break
            if target_idx is None:
                raise KeyError(f"MergeRecord not found: {merge_id!r}")
            if self.merge_history[target_idx].reverted:
                raise ValueError(f"Merge {merge_id!r} has already been reverted")

        rec = self.merge_history[target_idx]
        involved = {rec.source_id, rec.target_id}
        for later in self.merge_history[target_idx + 1 :]:
            if not later.reverted and ({later.source_id, later.target_id} & involved):
                raise ValueError(
                    f"Cannot revert merge {rec.merge_id!r} before reverting dependent merge {later.merge_id!r}"
                )

        ts = to_utc_timestamp(now)

        # 1. Remove edges created by the merge
        for key in rec.created_edge_keys:
            self._remove_edge(tuple(key))

        # 2. Restore exact node snapshots and alias index
        restored_target = _node_from_snapshot(rec.target_node_snapshot)
        restored_source = _node_from_snapshot(rec.source_node_snapshot)
        self._clear_aliases_for(rec.source_id, rec.target_id)

        self.nodes[restored_target.id] = restored_target
        self._outgoing.setdefault(restored_target.id, set())
        self._incoming.setdefault(restored_target.id, set())
        self._reindex_node_aliases(restored_target)
        self._mark_node_dirty(restored_target.id)

        self.nodes[restored_source.id] = restored_source
        self._outgoing.setdefault(restored_source.id, set())
        self._incoming.setdefault(restored_source.id, set())
        self._reindex_node_aliases(restored_source)
        self._mark_node_dirty(restored_source.id)

        # 3. Restore modified existing edges and removed edges
        for snap in rec.modified_edges_before:
            self._store_edge(_edge_from_snapshot(snap))
        for snap in rec.removed_edges_snapshot:
            self._store_edge(_edge_from_snapshot(snap))

        # 4. Clean up contradictions introduced specifically by this merge
        persisted_removed = sum(
            1
            for idx, c in enumerate(self.contradictions)
            if c.merge_id == rec.merge_id and idx < self._persisted_contradiction_count
        )
        before_count = len(self.contradictions)
        self.contradictions = [c for c in self.contradictions if c.merge_id != rec.merge_id]
        if len(self.contradictions) < before_count:
            self._persisted_contradiction_count -= persisted_removed
            self._deleted_contradiction_merge_ids.add(rec.merge_id)

        rec.reverted = True
        rec.reverted_at = ts
        self._dirty_merges.add(rec.merge_id)
        return rec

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
                    self._clear_aliases_for(nid)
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
            "merge_count": sum(1 for m in self.merge_history if not m.reverted),
            "derived_fact_count": len(self.derived_facts),
            "inference_conflict_count": len(self.inference_conflicts),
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
