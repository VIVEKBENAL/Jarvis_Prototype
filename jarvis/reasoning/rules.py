"""Predicate normalization, negation/conflict detection, and rule helpers."""

from __future__ import annotations

from dataclasses import dataclass

from ..graph import KnowledgeGraph
from ..models import KnowledgeEdge
from .models import (
    DEFAULT_NEGATIVE_PREFIXES,
    DEFAULT_REASONING_ANTONYMS,
    ReasoningConfig,
)


@dataclass(frozen=True)
class CandidateConclusion:
    """Intermediate candidate produced by a single symbolic rule firing."""

    subject: str
    relation: str
    object: str
    confidence: float
    rule: str
    depth: int
    parent_keys: tuple[tuple[str, str, str], ...]
    source_edge_keys: tuple[tuple[str, str, str], ...]

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.subject, self.relation, self.object)


def is_negative_relation(relation: str) -> bool:
    """Return True if a relation name explicitly expresses negation."""
    return (
        relation.startswith(DEFAULT_NEGATIVE_PREFIXES)
        or relation == "is_not_a"
        or relation == "lacks"
        or "_not_" in relation
    )


def antonym_relations_for(
    relation: str,
    graph: KnowledgeGraph,
) -> set[str]:
    """Return all relations known to semantically negate or oppose `relation`."""
    antonyms: set[str] = set()
    cfg_ant = graph.config.antonym_relations.get(relation)
    if cfg_ant:
        antonyms.add(cfg_ant)
    antonyms.update(DEFAULT_REASONING_ANTONYMS.get(relation, ()))
    if not relation.startswith("not_"):
        antonyms.add(f"not_{relation}")
    else:
        antonyms.add(relation[4:])
    return antonyms


def is_edge_blocked_or_negated(
    edge: KnowledgeEdge,
    graph: KnowledgeGraph,
) -> bool:
    """Return True if a stored edge cannot act as a positive chaining premise."""
    if is_negative_relation(edge.relation):
        return True
    if edge.confidence <= 0.0:
        return True
    if edge.key in graph.negated_facts:
        return True
    for ant in antonym_relations_for(edge.relation, graph):
        if (edge.source, ant, edge.target) in graph.edges:
            return True
    return False


def is_explicitly_negated(
    subject: str,
    relation: str,
    obj: str,
    graph: KnowledgeGraph,
    category_relations: frozenset[str] | None = None,
) -> tuple[bool, str | None]:
    """Check whether (subject, relation, obj) is negated by stored assertions or antonyms."""
    rels_to_check = {relation}
    if category_relations:
        rels_to_check |= category_relations

    for rel in rels_to_check:
        if (subject, rel, obj) in graph.negated_facts:
            return True, f"explicit_negation:{subject}|{rel}|{obj}"
        for ant in antonym_relations_for(rel, graph):
            if (subject, ant, obj) in graph.edges:
                return True, f"antonym_edge:{subject}|{ant}|{obj}"
    return False, None


def all_functional_relations(
    graph: KnowledgeGraph,
    config: ReasoningConfig,
) -> frozenset[str]:
    """Return combined set of single-valued relations checked for overrides and conflicts."""
    return graph.config.exclusive_relations | config.functional_relations
