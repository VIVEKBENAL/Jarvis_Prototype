"""Unit tests for BFSQueryEngine sparse subgraph activation and traversal."""

import pytest

from jarvis.engine import Jarvis
from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.models import Triple
from jarvis.query import BFSQueryConfig, BFSQueryEngine
from jarvis.reasoning import ReasoningEngine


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


def test_bfs_mode_validation_rejects_unknown_mode() -> None:
    with pytest.raises(ValueError, match="Invalid bfs_mode"):
        BFSQueryConfig(bfs_mode="nonexistent")

    kg = _build_sample_graph()
    engine = BFSQueryEngine(kg)
    assert engine.config.bfs_mode == "stock_bfs"
    with pytest.raises(ValueError, match="Invalid bfs_mode"):
        engine.query("Alice", bfs_mode="nonexistent")


def test_hub_balanced_filters_lowercase_stopwords_but_keeps_uppercase_gates() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("OR", "is_a", "logic gate"),
            Triple("OR", "outputs", "true when any input is true"),
            Triple("stack", "is_a", "data structure"),
            Triple("stack", "follows", "LIFO"),
        ]
    )
    engine = BFSQueryEngine(
        kg,
        BFSQueryConfig(max_depth=2, max_seeds=5, reinforce_on_query=False, bfs_mode="hub_balanced"),
    )

    # Lowercase "or" must not trigger the OR logic-gate node.
    res_lower = engine.query("Should I use a stack or queue?")
    assert "or" not in res_lower.seed_nodes
    assert "stack" in res_lower.seed_nodes
    assert "LIFO" in res_lower.context

    # Uppercase "OR" matches the logic-gate concept cleanly.
    res_upper = engine.query("How does an OR gate work?")
    assert "or" in res_upper.seed_nodes


def test_hub_balanced_plurals_hub_damping_and_reasoning_via_jarvis() -> None:
    kg = KnowledgeGraph(GraphConfig(query_reinforce_delta=0.2))
    # Build a high-degree generic hub on "data" that would otherwise crowd out specific entities.
    for i in range(18):
        kg.add_triple(Triple("data", "relates_to", f"noise_item_{i}"))
    kg.add_triples(
        [
            Triple("iterative algorithm", "uses", "stack"),
            Triple("stack", "is_a", "data structure"),
            Triple("data structure", "has", "ordered access"),
        ]
    )
    ReasoningEngine(kg).run()

    engine = BFSQueryEngine(
        kg,
        BFSQueryConfig(
            max_depth=3,
            max_nodes=10,
            max_edges=25,
            max_seeds=2,
            min_activation=0.02,
            hop_decay=0.65,
            reinforce_on_query=False,
            use_reasoning=True,
        ),
    )

    # Plural "iterative algorithms" stems to "iterative algorithm" and outranks generic hub "data".
    res_bal = engine.query("Which iterative algorithms process data?", bfs_mode="hub_balanced")
    assert res_bal.seed_nodes[0] == "iterative algorithm"
    assert "ordered access" in res_bal.context
    assert res_bal.reasoning_used is True

    # Verify reinforce=True works and refreshes cached adjacency cleanly.
    before = kg.get_edge("iterative algorithm", "uses", "stack").weight  # type: ignore[union-attr]
    res_reinf = engine.query("iterative algorithms", reinforce=True, bfs_mode="hub_balanced")
    after = kg.get_edge("iterative algorithm", "uses", "stack").weight  # type: ignore[union-attr]
    assert res_reinf.edges
    assert after > before

    # Verify top-level Jarvis orchestrator exposes bfs_mode identically.
    jarvis = Jarvis(query_config=BFSQueryConfig(reinforce_on_query=False, bfs_mode="hub_balanced"))
    jarvis.ingest_triples([Triple("compiler", "targets", "machine code")])
    j_res = jarvis.query("What does a compiler target?")
    assert "machine code" in j_res.context
