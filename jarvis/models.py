"""Core data structures, UTC time helpers, and normalization helpers for JARVIS."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


_WHITESPACE_RE = re.compile(r"\s+")
_RELATION_SEP_RE = re.compile(r"[\s\-]+")
_TRAILING_PUNCT = ".,;:!?\"'`"


def utc_now() -> float:
    """Return current UTC Unix timestamp in seconds."""
    return datetime.now(timezone.utc).timestamp()


def to_utc_timestamp(value: float | int | datetime | None = None) -> float:
    """Convert None, numeric epoch seconds, or datetime into UTC epoch seconds."""
    if value is None:
        return utc_now()
    if isinstance(value, datetime):
        dt = value if value.tzinfo is not None else value.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).timestamp()
    return float(value)


def to_utc_iso(value: float | int | datetime) -> str:
    """Serialize a timestamp or datetime as an explicit UTC ISO-8601 string."""
    ts = to_utc_timestamp(value)
    return datetime.fromtimestamp(ts, tz=timezone.utc).isoformat()


def from_utc_iso(value: str) -> float:
    """Parse an ISO-8601 string into UTC epoch seconds."""
    cleaned = value.strip()
    if cleaned.endswith("Z"):
        cleaned = cleaned[:-1] + "+00:00"
    dt = datetime.fromisoformat(cleaned)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).timestamp()


def normalize_concept(text: str) -> str:
    """Normalize a concept label into a canonical node identifier."""
    cleaned = _WHITESPACE_RE.sub(" ", text.strip()).strip(_TRAILING_PUNCT)
    return cleaned.lower()


def normalize_relation(relation: str) -> str:
    """Normalize a relation string into canonical snake_case."""
    cleaned = _WHITESPACE_RE.sub(" ", relation.strip()).strip(_TRAILING_PUNCT)
    snake = _RELATION_SEP_RE.sub("_", cleaned.lower()).strip("_")
    return re.sub(r"_+", "_", snake)


def clamp_unit(value: float) -> float:
    """Clamp a numeric value into [0.0, 1.0]."""
    return max(0.0, min(1.0, float(value)))


@dataclass(slots=True)
class Triple:
    """A directed subject-relation-object assertion extracted from text."""

    subject: str
    relation: str
    object: str
    confidence: float = 1.0
    source_text: str = ""
    negated: bool = False
    chunk_id: str | None = None

    def normalized(self) -> Triple:
        """Return a copy with normalized relation/confidence and trimmed entities."""
        subj = _WHITESPACE_RE.sub(" ", self.subject.strip()).strip(_TRAILING_PUNCT)
        obj = _WHITESPACE_RE.sub(" ", self.object.strip()).strip(_TRAILING_PUNCT)
        rel = normalize_relation(self.relation)
        cid = self.chunk_id.strip() or None if self.chunk_id is not None else None
        return Triple(
            subject=subj,
            relation=rel,
            object=obj,
            confidence=clamp_unit(self.confidence),
            source_text=self.source_text.strip(),
            negated=bool(self.negated),
            chunk_id=cid,
        )

    def key(self) -> tuple[str, str, str]:
        """Return the canonical (subject_id, relation, object_id) tuple."""
        return (
            normalize_concept(self.subject),
            normalize_relation(self.relation),
            normalize_concept(self.object),
        )


@dataclass
class ConceptNode:
    """A concept vertex in the JARVIS knowledge graph."""

    id: str
    label: str
    aliases: set[str] = field(default_factory=set)
    created_at: float = field(default_factory=utc_now)
    updated_at: float = field(default_factory=utc_now)
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def register_alias(self, alias: str) -> None:
        """Add an alternative surface form if it is non-empty."""
        cleaned = _WHITESPACE_RE.sub(" ", alias.strip()).strip(_TRAILING_PUNCT)
        if cleaned:
            self.aliases.add(cleaned)


@dataclass
class KnowledgeEdge:
    """A typed, weighted directed edge connecting two concept nodes."""

    source: str
    relation: str
    target: str
    weight: float = 1.0
    confidence: float = 1.0
    reinforcement_count: int = 1
    created_at: float = field(default_factory=utc_now)
    updated_at: float = field(default_factory=utc_now)
    last_accessed: float = field(default_factory=utc_now)
    source_texts: list[str] = field(default_factory=list)
    contradiction_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def key(self) -> tuple[str, str, str]:
        """Return the unique (source, relation, target) edge identifier."""
        return (self.source, self.relation, self.target)


@dataclass(slots=True)
class ContradictionRecord:
    """Audit record describing a detected contradiction and its resolution."""

    incoming: Triple
    existing_edge_key: tuple[str, str, str]
    reason: str
    resolution: str
    timestamp: float = field(default_factory=utc_now)
    merge_id: str | None = None


@dataclass(slots=True)
class MergeProposal:
    """Candidate entity merge generated by dry-run similarity scoring."""

    source_id: str
    target_id: str
    source_label: str
    target_label: str
    score: float
    stage1_score: float | None = None
    would_drop_self_loops: list[tuple[str, str, str]] = field(default_factory=list)
    conflict_previews: list[str] = field(default_factory=list)
    stage2_score: float | None = None
    judge_verdict: bool | None = None
    judge_reason: str | None = None


@dataclass
class MergeRecord:
    """Reversible audit log entry for a single node merge operation."""

    merge_id: str
    source_id: str
    target_id: str
    timestamp: float = field(default_factory=utc_now)
    score: float | None = None
    reason: str = "manual"
    drop_self_loops: bool = True
    reverted: bool = False
    reverted_at: float | None = None
    source_node_snapshot: dict[str, Any] = field(default_factory=dict)
    target_node_snapshot: dict[str, Any] = field(default_factory=dict)
    removed_edges_snapshot: list[dict[str, Any]] = field(default_factory=list)
    modified_edges_before: list[dict[str, Any]] = field(default_factory=list)
    created_edge_keys: list[tuple[str, str, str]] = field(default_factory=list)
    self_loops_dropped: list[tuple[str, str, str]] = field(default_factory=list)
    conflicts_detected: list[dict[str, Any]] = field(default_factory=list)


@dataclass(slots=True)
class QueryFact:
    """A retrieved fact explicitly labeled as 'stored' or 'derived'."""

    triple: Triple
    status: str  # "stored" | "derived"
    confidence: float = 1.0
    weight: float | None = None
    rule: str | None = None
    depth: int = 0
    key: tuple[str, str, str] | None = None


@dataclass
class QueryResult:
    """Sparse activated subgraph returned by the BFS query engine."""

    query: str
    seed_nodes: list[str]
    activated_nodes: dict[str, float]
    edges: list[KnowledgeEdge]
    triples: list[Triple]
    paths: list[list[tuple[str, str, str]]] = field(default_factory=list)
    context: str = ""
    derived_facts: list[Any] = field(default_factory=list)
    facts: list[QueryFact] = field(default_factory=list)
    reasoning_used: bool = False
