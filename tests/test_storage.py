"""Round-trip, incremental sync, UTC decay, security, and rollback tests for SQLite persistence."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from jarvis.engine import Jarvis
from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.llm import OpenAICompatibleClient
from jarvis.models import Triple
from jarvis.query import BFSQueryConfig, BFSQueryEngine
from jarvis.storage import SCHEMA_VERSION, SQLiteStorage


def test_sqlite_round_trip_preserves_graph_state_and_config(tmp_path: Path) -> None:
    db_path = tmp_path / "jarvis.db"
    cfg = GraphConfig(
        initial_weight=1.2,
        max_weight=4.0,
        min_weight=0.2,
        reinforce_delta=0.6,
        decay_factor=0.85,
        contradiction_policy="recency_wins",
    )
    kg = KnowledgeGraph(config=cfg)
    kg.add_node("Alice", aliases=["Alice Smith"], metadata={"author": "system"})
    kg.add_triple(Triple("Alice", "works_at", "Acme Corp", confidence=0.9, source_text="s1"))
    kg.add_triple(Triple("Alice", "works_at", "Acme Corp", confidence=1.0, source_text="s2"))
    kg.add_triple(Triple("Alice", "lives_in", "London"))
    kg.add_triple(Triple("Alice", "lives_in", "Paris"))  # contradicts London

    kg.save(db_path)

    loaded = KnowledgeGraph.load(db_path)
    assert loaded.config.initial_weight == pytest.approx(1.2)
    assert loaded.config.max_weight == pytest.approx(4.0)
    assert loaded.config.decay_factor == pytest.approx(0.85)
    assert loaded.config.contradiction_policy == "recency_wins"

    alice = loaded.get_node("Alice Smith")
    assert alice is not None
    assert alice.id == "alice"
    assert "Alice Smith" in alice.aliases
    assert alice.metadata == {"author": "system"}

    edge = loaded.get_edge("Alice", "works_at", "Acme Corp")
    assert edge is not None
    assert edge.reinforcement_count == 2
    assert edge.source_texts == ["s1", "s2"]
    assert edge.weight == pytest.approx(
        kg.get_edge("Alice", "works_at", "Acme Corp").weight  # type: ignore[union-attr]
    )
    assert loaded.get_edge("Alice", "lives_in", "London") is None
    assert loaded.get_edge("Alice", "lives_in", "Paris") is not None
    assert len(loaded.contradictions) == 1
    assert loaded.contradictions[0].reason == "exclusive_relation_conflict"

    res = BFSQueryEngine(loaded, BFSQueryConfig(reinforce_on_query=False)).query("Where does Alice Smith live?")
    assert ("alice", "lives_in", "paris") in {e.key for e in res.edges}


def test_schema_version_in_metadata_and_rejects_unsupported_version(tmp_path: Path) -> None:
    db_path = tmp_path / "meta.db"
    kg = KnowledgeGraph()
    kg.add_triple(Triple("Jarvis", "uses", "SQLite"))

    with SQLiteStorage(db_path) as storage:
        storage.save(kg)
        meta = storage.read_metadata()
        assert meta["schema_version"] == str(SCHEMA_VERSION)
        assert meta["updated_at_utc"].endswith("+00:00")

    conn = sqlite3.connect(db_path)
    conn.execute("UPDATE metadata SET value = '999' WHERE key = 'schema_version'")
    conn.commit()
    conn.close()

    with SQLiteStorage(db_path) as storage:
        with pytest.raises(ValueError, match="Unsupported JARVIS schema_version"):
            storage.load()


def test_secrets_are_never_stored_in_serialized_config_or_db(tmp_path: Path) -> None:
    db_path = tmp_path / "secrets.db"
    kg = KnowledgeGraph()
    kg.add_node(
        "Service",
        metadata={
            "author": "admin",
            "api_key": "sk-node-secret-abc",
            "nested": {"access_token": "tok-999", "region": "us-east"},
        },
    )

    with SQLiteStorage(db_path) as storage:
        storage.save(
            kg,
            extra_config={
                "model": "gpt-4o-mini",
                "api_key": "sk-config-secret-xyz",
                "auth_header": "Bearer abc",
                "password": "hunter2",
            },
        )

    # Also test Jarvis with an OpenAICompatibleClient holding an api_key
    db_path_2 = tmp_path / "jarvis_client.db"
    client = OpenAICompatibleClient(
        base_url="http://localhost:9999/v1",
        api_key="sk-client-secret-777",
        model="local-model",
        max_retries=0,
    )
    with Jarvis(llm_client=client, db_path=db_path_2) as jarvis:
        jarvis.ingest("Alice works at Acme.")

    raw_bytes_1 = db_path.read_bytes()
    raw_bytes_2 = db_path_2.read_bytes()
    for secret in (
        b"sk-node-secret-abc",
        b"tok-999",
        b"sk-config-secret-xyz",
        b"Bearer abc",
        b"hunter2",
    ):
        assert secret not in raw_bytes_1
    assert b"sk-client-secret-777" not in raw_bytes_2

    loaded = KnowledgeGraph.load(db_path)
    service = loaded.get_node("Service")
    assert service is not None
    assert service.metadata["author"] == "admin"
    assert service.metadata["nested"] == {"region": "us-east"}
    assert "api_key" not in service.metadata


def test_timestamps_stored_in_utc_and_decay_after_reload_is_exact(tmp_path: Path) -> None:
    db_path = tmp_path / "utc_decay.db"
    t0 = datetime(2026, 6, 1, 12, 0, 0, tzinfo=timezone.utc)

    cfg = GraphConfig(initial_weight=1.0, min_weight=0.3, decay_factor=0.5)
    kg_orig = KnowledgeGraph(config=cfg)
    kg_orig.add_triple(Triple("Alice", "knows", "Bob"), now=t0)
    kg_orig.add_triple(Triple("Alice", "likes", "Tea"), now=t0)
    kg_orig.reinforce_edge(("alice", "likes", "tea"), delta=1.0, now=t0)
    kg_orig.save(db_path)

    # Verify stored SQLite timestamps explicitly carry UTC (+00:00)
    conn = sqlite3.connect(db_path)
    node_times = conn.execute("SELECT created_at, updated_at FROM nodes").fetchall()
    edge_times = conn.execute("SELECT created_at, updated_at, last_accessed FROM edges").fetchall()
    conn.close()
    assert all(ts.endswith("+00:00") for row in node_times for ts in row)
    assert all(ts.endswith("+00:00") for row in edge_times for ts in row)

    # Compare step-based decay on reloaded graph vs fresh in-memory equivalent
    kg_reloaded = KnowledgeGraph.load(db_path)
    assert kg_reloaded.get_edge("Alice", "knows", "Bob").updated_at == pytest.approx(t0.timestamp())  # type: ignore[union-attr]

    # Step-based decay after reload must match an unsaved in-memory copy
    kg_copy = KnowledgeGraph.load(db_path)
    kg_orig.decay(steps=2, now=t0)
    kg_copy.decay(steps=2, now=t0)
    assert (
        kg_copy.get_edge("Alice", "likes", "Tea").weight  # type: ignore[union-attr]
        == pytest.approx(kg_orig.get_edge("Alice", "likes", "Tea").weight)  # type: ignore[union-attr]
    )

    # Elapsed-time decay: 2 days later with step_seconds=86400 and decay_factor=0.5 => weight * 0.25
    t_two_days = t0 + timedelta(days=2)
    decayed_count = kg_reloaded.decay_elapsed(now=t_two_days, step_seconds=86400.0)
    assert decayed_count == 2

    knows_edge = kg_reloaded.get_edge("Alice", "knows", "Bob")
    likes_edge = kg_reloaded.get_edge("Alice", "likes", "Tea")
    assert knows_edge is not None and likes_edge is not None
    assert knows_edge.weight == pytest.approx(1.0 * 0.25)
    assert likes_edge.weight == pytest.approx(1.8 * 0.25)

    # Calling decay_elapsed at the same timestamp must be idempotent
    assert kg_reloaded.decay_elapsed(now=t_two_days, step_seconds=86400.0) == 0

    pruned_edges, pruned_nodes = kg_reloaded.prune(prune_orphans=True)
    assert pruned_edges == 1  # knows_edge 0.25 < min_weight 0.3
    assert pruned_nodes == 1  # Bob became an orphan
    assert kg_reloaded.get_edge("Alice", "likes", "Tea") is not None


def test_incremental_save_persists_only_changed_rows_and_batches_queries(tmp_path: Path) -> None:
    db_path = tmp_path / "incremental.db"

    j1 = Jarvis(db_path=db_path, save_batch_size=10)
    j1.ingest("Alice works at Acme. Bob lives in Paris.")
    first_stats = j1.flush()
    assert first_stats is not None
    assert first_stats.mode == "full"

    initial_alice_weight = j1.graph.get_edge("Alice", "works_at", "Acme").weight  # type: ignore[union-attr]

    # Querying activates/reinforces Alice->Acme, but should NOT rewrite DB on every query
    j1.query("Where does Alice work?")
    assert j1.graph.is_dirty is True

    # Confirm DB still holds pre-query weight before flush/close
    snapshot_before_close = KnowledgeGraph.load(db_path)
    assert (
        snapshot_before_close.get_edge("Alice", "works_at", "Acme").weight  # type: ignore[union-attr]
        == pytest.approx(initial_alice_weight)
    )

    # Trace SQL statements during close() to ensure incremental row-only persistence
    sql_log: list[str] = []
    assert j1.storage is not None
    conn = j1.storage._get_connection()
    conn.set_trace_callback(sql_log.append)

    close_stats = j1.close()
    assert close_stats is not None
    assert close_stats.mode == "incremental"
    assert close_stats.edges_upserted == 1
    assert close_stats.nodes_upserted == 2
    assert close_stats.edges_deleted == 0
    assert close_stats.nodes_deleted == 0

    joined_sql = "\n".join(sql_log)
    assert "DELETE FROM nodes" not in joined_sql
    assert "DELETE FROM edges" not in joined_sql
    assert "'bob'" not in joined_sql
    assert "'paris'" not in joined_sql

    reloaded = Jarvis(db_path=db_path)
    try:
        alice_edge = reloaded.graph.get_edge("Alice", "works_at", "Acme")
        assert alice_edge is not None
        assert alice_edge.weight > initial_alice_weight
        assert reloaded.graph.get_node("Alice").access_count == 1  # type: ignore[union-attr]
        assert reloaded.graph.get_edge("Bob", "lives_in", "Paris") is not None
    finally:
        reloaded.close()


def test_incremental_prune_deletes_removed_rows_on_reload(tmp_path: Path) -> None:
    db_path = tmp_path / "prune_sync.db"
    with Jarvis(db_path=db_path, graph_config=GraphConfig(min_weight=0.5, decay_factor=0.4)) as j1:
        j1.ingest("Alice knows Bob.")
        stats_initial = j1.flush()
        assert stats_initial is not None and stats_initial.mode == "full"

        j1.decay_and_prune(steps=1)
        stats_prune = j1.flush()
        assert stats_prune is not None
        assert stats_prune.mode == "incremental"
        assert stats_prune.edges_deleted == 1
        assert stats_prune.nodes_deleted == 2

    reloaded = KnowledgeGraph.load(db_path)
    assert reloaded.stats()["edge_count"] == 0
    assert reloaded.stats()["node_count"] == 0


def test_failed_save_rolls_back_and_leaves_old_data_intact(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    db_path = tmp_path / "rollback.db"
    kg = KnowledgeGraph()
    kg.add_triple(Triple("Alice", "works_at", "Acme", confidence=1.0))
    kg.reinforce_edge(("alice", "works_at", "acme"), delta=1.0)
    expected_weight = kg.get_edge("Alice", "works_at", "Acme").weight  # type: ignore[union-attr]

    storage = SQLiteStorage(db_path)
    try:
        storage.save(kg)

        # Apply mutations that would both delete an existing edge and insert new rows
        kg.add_triple(Triple("Alice", "works_at", "Acme", negated=True))
        kg.add_triple(Triple("Charlie", "lives_in", "Berlin"))
        assert kg.is_dirty is True

        def fail_mid_transaction(*_args: object, **_kwargs: object) -> int:
            raise sqlite3.OperationalError("simulated disk write failure")

        monkeypatch.setattr(storage, "_upsert_edges", fail_mid_transaction)

        with pytest.raises(sqlite3.OperationalError, match="simulated disk write failure"):
            storage.save(kg)

        # Dirty flags must remain preserved on rollback
        assert kg.is_dirty is True
    finally:
        storage.close()

    # Reload from disk and verify original persisted state is untouched
    recovered = KnowledgeGraph.load(db_path)
    recovered_edge = recovered.get_edge("Alice", "works_at", "Acme")
    assert recovered_edge is not None
    assert recovered_edge.weight == pytest.approx(expected_weight)
    assert recovered.get_edge("Charlie", "lives_in", "Berlin") is None
    assert recovered.get_node("Charlie") is None


def test_jarvis_batch_flush_persists_when_dirty_threshold_reached(tmp_path: Path) -> None:
    db_path = tmp_path / "batched.db"
    jarvis = Jarvis(db_path=db_path, save_batch_size=3)
    try:
        # One sentence creates 2 nodes + 1 edge = 3 dirty items -> triggers automatic batch flush
        jarvis.ingest("Alice works at Acme.")
        assert jarvis.graph.is_dirty is False
        assert KnowledgeGraph.load(db_path).get_edge("Alice", "works_at", "Acme") is not None
    finally:
        jarvis.close()
