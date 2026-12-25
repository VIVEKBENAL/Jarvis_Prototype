"""Unit tests for KnowledgeGraph reinforcement, decay/pruning, and contradictions."""

import pytest

from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.models import Triple


def test_add_triple_creates_typed_weighted_nodes_and_edges() -> None:
    kg = KnowledgeGraph()
    edge, conflicts = kg.add_triple(Triple("Alice", "works_at", "Acme Corp", confidence=0.8))

    assert conflicts == []
    assert edge is not None
    assert edge.weight == pytest.approx(0.8)
    assert kg.get_node("alice") is not None
    assert kg.get_node("ACME CORP") is not None
    assert kg.get_edge("Alice", "works at", "Acme Corp") is edge


def test_reinforcement_increases_weight_bounded_by_max_weight() -> None:
    cfg = GraphConfig(initial_weight=1.0, max_weight=2.0, reinforce_delta=1.0)
    kg = KnowledgeGraph(config=cfg)

    e1, _ = kg.add_triple(Triple("Python", "is_a", "Language", source_text="s1"))
    assert e1 is not None
    assert e1.weight == pytest.approx(1.0)
    assert e1.reinforcement_count == 1

    e2, _ = kg.add_triple(Triple("Python", "is_a", "Language", source_text="s2"))
    assert e2 is e1
    assert e2.weight == pytest.approx(1.5)
    assert e2.reinforcement_count == 2
    assert e2.source_texts == ["s1", "s2"]

    for _ in range(15):
        kg.add_triple(Triple("Python", "is_a", "Language"))
    assert e1.weight <= cfg.max_weight


def test_decay_and_pruning_remove_stale_edges_and_orphan_nodes() -> None:
    cfg = GraphConfig(initial_weight=1.0, min_weight=0.5, decay_factor=0.5)
    kg = KnowledgeGraph(config=cfg)

    kg.add_triple(Triple("Alice", "knows", "Bob"))
    kg.add_triple(Triple("Alice", "likes", "Tea"))
    kg.reinforce_edge(("alice", "likes", "tea"), delta=2.0)  # boosts weight above 1.0

    # Alice knows Bob starts at 1.0; 2 steps at 0.5 -> 0.25 (< 0.5), pruned
    # Alice likes Tea starts higher -> survives 2 steps
    decayed = kg.decay(steps=2)
    assert decayed == 2

    pruned_edges, pruned_nodes = kg.prune(prune_orphans=True)
    assert pruned_edges == 1
    assert pruned_nodes == 1  # Bob became an orphan
    assert kg.get_edge("Alice", "knows", "Bob") is None
    assert kg.get_node("Bob") is None
    assert kg.get_edge("Alice", "likes", "Tea") is not None


def test_contradiction_explicit_negation_removes_matching_fact() -> None:
    kg = KnowledgeGraph()
    kg.add_triple(Triple("Alice", "lives_in", "London", confidence=0.9))

    edge, conflicts = kg.add_triple(
        Triple("Alice", "lives_in", "London", confidence=1.0, negated=True)
    )
    assert edge is None
    assert len(conflicts) == 1
    assert conflicts[0].reason == "explicit_negation"
    assert conflicts[0].resolution == "removed_negated"
    assert kg.get_edge("Alice", "lives_in", "London") is None


def test_contradiction_exclusive_relation_replace_weaker_policy() -> None:
    cfg = GraphConfig(contradiction_policy="replace_weaker", initial_weight=1.0, reinforce_delta=1.0)
    kg = KnowledgeGraph(config=cfg)

    # Equal strength replacement: Tokyo supersedes London
    kg.add_triple(Triple("Alice", "lives_in", "London", confidence=1.0))
    new_edge, conflicts = kg.add_triple(Triple("Alice", "lives_in", "Tokyo", confidence=1.0))
    assert new_edge is not None
    assert len(conflicts) == 1
    assert conflicts[0].resolution == "superseded_existing"
    assert kg.get_edge("Alice", "lives_in", "London") is None
    assert kg.get_edge("Alice", "lives_in", "Tokyo") is not None

    # Reinforce Tokyo so it outweighs a low-confidence conflicting claim
    kg.add_triple(Triple("Alice", "lives_in", "Tokyo", confidence=1.0))
    rejected, conflicts2 = kg.add_triple(Triple("Alice", "lives_in", "Rome", confidence=0.4))
    assert rejected is None
    assert len(conflicts2) == 1
    assert conflicts2[0].resolution == "rejected_incoming"
    assert kg.get_node("Rome") is None
    assert kg.get_edge("Alice", "lives_in", "Tokyo") is not None


def test_contradiction_antonym_relations_conflict() -> None:
    kg = KnowledgeGraph(GraphConfig(contradiction_policy="recency_wins"))
    kg.add_triple(Triple("Bob", "likes", "Coffee"))
    edge, conflicts = kg.add_triple(Triple("Bob", "dislikes", "Coffee"))

    assert edge is not None
    assert len(conflicts) == 1
    assert conflicts[0].reason == "antonym_relation_conflict"
    assert kg.get_edge("Bob", "likes", "Coffee") is None
    assert kg.get_edge("Bob", "dislikes", "Coffee") is not None
