"""Unit tests for BFSQueryEngine sparse subgraph activation and traversal."""

import pytest

from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.models import Triple
from jarvis.query import BFSQueryConfig, BFSQueryEngine


def _build_sample_graph() -> KnowledgeGraph:
    kg = KnowledgeGraph(GraphConfig(query_reinforce_delta=0.2))
    triples = [
        Triple("Alice", "works_at", "Acme Corp"),
        Triple("Acme Corp", "located_in", "Seattle"),
        Triple("Seattle", "located_in", "Washington"),
        Triple("Washington", "located_in", "USA"),
        Triple("Bob", "works_at", "Acme Corp"),
        Triple("Unrelated Entity", "is_a", "Island"),
    ]
    kg.add_triples(triples)
    return kg


def test_bfs_activates_seed_and_traverses_sparse_subgraph() -> None:
    kg = _build_sample_graph()
    engine = BFSQueryEngine(kg, BFSQueryConfig(max_depth=2, max_nodes=10, reinforce_on_query=False))

    res = engine.query("Where does Alice work?")

    assert "alice" in res.seed_nodes
    assert "acme corp" in res.activated_nodes
    assert "seattle" in res.activated_nodes
    # Depth 3 ("washington") and disconnected ("unrelated entity") are excluded
    assert "washington" not in res.activated_nodes
    assert "unrelated entity" not in res.activated_nodes
    edge_keys = {e.key for e in res.edges}
    assert ("alice", "works_at", "acme corp") in edge_keys
    assert ("acme corp", "located_in", "seattle") in edge_keys
    assert "Alice --[works_at" in res.context


def test_bfs_respects_max_nodes_and_prioritizes_higher_weight_edges() -> None:
    kg = KnowledgeGraph(GraphConfig(reinforce_delta=1.0))
    kg.add_triple(Triple("Hub", "links_to", "StrongNode"))
    kg.add_triple(Triple("Hub", "links_to", "StrongNode"))  # higher weight
    kg.add_triple(Triple("Hub", "links_to", "WeakNode"))

    engine = BFSQueryEngine(kg, BFSQueryConfig(max_depth=1, max_nodes=2, reinforce_on_query=False))
    res = engine.query("Tell me about Hub")

    assert set(res.activated_nodes) == {"hub", "strongnode"}
    assert "weaknode" not in res.activated_nodes


def test_bfs_reinforces_traversed_edges_when_enabled() -> None:
    kg = _build_sample_graph()
    before = kg.get_edge("Alice", "works_at", "Acme Corp").weight  # type: ignore[union-attr]

    engine = BFSQueryEngine(kg, BFSQueryConfig(max_depth=1, reinforce_on_query=True))
    engine.query("Alice")

    after = kg.get_edge("Alice", "works_at", "Acme Corp").weight  # type: ignore[union-attr]
    assert after > before
    assert kg.get_node("Alice").access_count == 1  # type: ignore[union-attr]


def test_bfs_unknown_query_returns_empty_result() -> None:
    kg = _build_sample_graph()
    engine = BFSQueryEngine(kg)
    res = engine.query("Who invented calculus?")

    assert res.seed_nodes == []
    assert res.edges == []
    assert res.context == ""
