"""Core data structures and normalization helpers for JARVIS."""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field
from typing import Any


_WHITESPACE_RE = re.compile(r"\s+")
_RELATION_SEP_RE = re.compile(r"[\s\-]+")
_TRAILING_PUNCT = ".,;:!?\"'`"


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

    def normalized(self) -> Triple:
        """Return a copy with normalized relation/confidence and trimmed entities."""
        subj = _WHITESPACE_RE.sub(" ", self.subject.strip()).strip(_TRAILING_PUNCT)
        obj = _WHITESPACE_RE.sub(" ", self.object.strip()).strip(_TRAILING_PUNCT)
        rel = normalize_relation(self.relation)
        return Triple(
            subject=subj,
            relation=rel,
            object=obj,
            confidence=clamp_unit(self.confidence),
            source_text=self.source_text.strip(),
            negated=bool(self.negated),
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
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    access_count: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)

    def register_alias(self, alias: str) -> None:
        """Add an alternative surface form if it differs from the node id."""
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
    created_at: float = field(default_factory=time.time)
    updated_at: float = field(default_factory=time.time)
    last_accessed: float = field(default_factory=time.time)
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
    timestamp: float = field(default_factory=time.time)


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
