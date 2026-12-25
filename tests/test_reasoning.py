"""Comprehensive tests for JARVIS Stage 1.5 symbolic reasoning engine."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import pytest

from jarvis.engine import Jarvis
from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.models import Triple, to_utc_iso, utc_now
from jarvis.query import BFSQueryConfig, BFSQueryEngine
from jarvis.reasoning import (
    DEFAULT_HAS_PROPERTY_RELATIONS,
    RULE_HAS_PROPERTY,
    RULE_IS_A,
    RULE_PART_OF,
    RULE_SYMMETRIC,
    ReasoningConfig,
    ReasoningEngine,
)
from jarvis.storage import SCHEMA_VERSION, SQLiteStorage


def test_default_mappings_exclude_unmapped_predicates() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("ALU", "is", "digital circuit"),
            Triple("digital circuit", "is", "electronic circuit"),
            Triple("HTTPS", "is_example_of", "encryption"),
            Triple("encryption", "is_a", "security mechanism"),
            Triple("Shulba Sutras", "example_of", "Indian mathematics"),
            Triple("Indian mathematics", "is_a", "mathematics"),
            Triple("algorithm", "includes", "procedure"),
            Triple("procedure", "includes", "step"),
            Triple("A", "related_to", "B"),
            Triple("B", "related_to", "C"),
            Triple("doc", "critical_part_of", "ML"),
            Triple("ML", "is_part_of", "AI"),
            Triple("X", "also_known_as", "Y"),
            Triple("P", "synonym_of", "Q"),
        ]
    )
    res = ReasoningEngine(kg).run()
    assert res.derived_count == 0
    assert kg.derived_facts == {}


def test_rule1_is_a_transitivity_recommended_and_depth_cap() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Trie", "is_a", "Search Tree", confidence=1.0, source_text="Trie s1"),
            Triple("Search Tree", "is_type_of", "Tree", confidence=0.9, source_text="Tree s2"),
            Triple("Tree", "is_subclass_of", "Data Structure", confidence=0.8, source_text="DS s3"),
            Triple("Data Structure", "is_form_of", "Abstract Concept", confidence=1.0, source_text="AC s4"),
            Triple("Abstract Concept", "classified_as", "Ontology Item", confidence=1.0, source_text="OI s5"),
        ]
    )

    engine = ReasoningEngine(kg, ReasoningConfig(max_depth=3, confidence_decay=0.85))
    res = engine.run()

    # Depth 1: trie->tree, search tree->data structure, tree->abstract concept, data structure->ontology item
    df_trie_tree = kg.derived_facts.get(("trie", "is_a", "tree"))
    assert df_trie_tree is not None
    assert df_trie_tree.rule == RULE_IS_A
    assert df_trie_tree.depth == 1
    assert df_trie_tree.confidence == pytest.approx(0.9 * 0.85)

    # Depth 2: trie->data structure
    df_trie_ds = kg.derived_facts.get(("trie", "is_a", "data structure"))
    assert df_trie_ds is not None
    assert df_trie_ds.depth == 2
    assert df_trie_ds.confidence == pytest.approx(0.8 * (0.85**2))

    # Depth 3: trie->ontology item via depth 2 (trie->data structure) + depth 0 (data structure->ontology item) = 3,
    # Wait: trie -> ontology item requires 4 hops (5 stored edges), depth 3 reaches abstract concept or ontology item:
    # Let's check: (trie, data structure) [d=2] + (data structure, abstract concept) [d=0] => (trie, abstract concept) [d=3].
    assert ("trie", "is_a", "abstract concept") in kg.derived_facts
    # With max_depth=1, only 1-step transitivity is derived
    res_d1 = ReasoningEngine(kg, ReasoningConfig(max_depth=1)).run()
    assert ("trie", "is_a", "tree") in kg.derived_facts
    assert ("trie", "is_a", "data structure") not in kg.derived_facts
    assert res_d1.derived_count == 4
    assert res.counts_by_rule[RULE_IS_A] >= 4


def test_rule2_part_of_only_approved_mappings() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("TLB", "part_of", "MMU", confidence=0.9),
            Triple("MMU", "component_of", "CPU", confidence=0.8),
            Triple("CPU", "is_core_part_of", "Computer", confidence=1.0),
            Triple("Reinforcement Learning", "is_part_of", "Machine Learning", confidence=1.0),
            Triple("Machine Learning", "is_part_of", "AI", confidence=1.0),
            # critical_part_of explicitly excluded per approval
            Triple("Audit", "critical_part_of", "Machine Learning", confidence=1.0),
        ]
    )

    res = ReasoningEngine(kg).run()
    assert ("tlb", "part_of", "cpu") in kg.derived_facts
    assert kg.derived_facts[("tlb", "part_of", "cpu")].rule == RULE_PART_OF
    assert ("tlb", "part_of", "computer") in kg.derived_facts
    assert ("reinforcement learning", "part_of", "ai") in kg.derived_facts
    assert ("audit", "part_of", "ai") not in kg.derived_facts
    assert res.counts_by_rule[RULE_PART_OF] == 4

    # Turning off PART_OF transitivity or clearing approved mappings prevents Rule 2 conclusions
    res_off = ReasoningEngine(
        kg,
        ReasoningConfig(enable_part_of_transitivity=False),
    ).run()
    assert res_off.counts_by_rule[RULE_PART_OF] == 0


def test_rule3_has_property_preserves_specific_predicate_and_excludes_non_properties() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Heap", "is_a", "Binary Tree", confidence=0.9),
            Triple("Binary Tree", "is_a", "Tree", confidence=0.95),
            Triple("Tree", "has", "root", confidence=1.0),
            Triple("Triple Repetition Code", "is_a", "Hamming Code", confidence=1.0),
            Triple("Hamming Code", "has_rate", "1 - r / (2r - 1)", confidence=1.0),
            # Non-inheritable predicates must not be inherited
            Triple("Hamming Code", "has_type", "linear code", confidence=1.0),
            Triple("Compiler", "has_stage", "front end", confidence=1.0),
            Triple("JIT", "is_a", "Compiler", confidence=1.0),
        ]
    )

    res = ReasoningEngine(kg).run()
    assert res.counts_by_rule[RULE_HAS_PROPERTY] == 3
    bt_root = kg.derived_facts.get(("binary tree", "has", "root"))
    heap_root = kg.derived_facts.get(("heap", "has", "root"))
    trc_rate = kg.derived_facts.get(("triple repetition code", "has_rate", "1 - r / (2r - 1)"))
    assert bt_root is not None and bt_root.rule == RULE_HAS_PROPERTY and bt_root.depth == 1
    assert heap_root is not None and heap_root.rule == RULE_HAS_PROPERTY and heap_root.depth == 2
    assert trc_rate is not None and trc_rate.rule == RULE_HAS_PROPERTY
    assert ("triple repetition code", "has_type", "linear code") not in kg.derived_facts
    assert ("jit", "has_stage", "front end") not in kg.derived_facts


def test_rule4_symmetric_strict_core_only() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Graph", "equivalent_to", "Network", confidence=0.8),
            Triple("Stack", "contrasts_with", "Queue", confidence=0.9),
            Triple("CPU", "also_known_as", "Central Processing Unit", confidence=1.0),
        ]
    )
    res = ReasoningEngine(kg).run()
    assert res.counts_by_rule[RULE_SYMMETRIC] == 2
    sym_eq = kg.derived_facts.get(("network", "equivalent_to", "graph"))
    assert sym_eq is not None
    assert sym_eq.rule == RULE_SYMMETRIC
    assert sym_eq.depth == 1
    assert sym_eq.confidence == pytest.approx(0.8 * 0.85)
    assert ("queue", "contrasts_with", "stack") in kg.derived_facts
    assert ("central processing unit", "also_known_as", "cpu") not in kg.derived_facts


def test_cycle_safety_and_max_derived_facts_cap() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("A", "is_a", "B"),
            Triple("B", "is_a", "C"),
            Triple("C", "is_a", "A"),
        ]
    )
    res = ReasoningEngine(kg, ReasoningConfig(max_depth=3)).run()
    # Must terminate without self-loops
    for (s, _r, o) in kg.derived_facts:
        assert s != o
    assert ("a", "is_a", "c") in kg.derived_facts
    assert ("b", "is_a", "a") in kg.derived_facts
    assert ("c", "is_a", "b") in kg.derived_facts
    assert res.derived_count == 3

    res_capped = ReasoningEngine(kg, ReasoningConfig(max_derived_facts=2)).run()
    assert res_capped.truncated is True
    assert res_capped.derived_count == 2


def test_negation_blocks_chaining_and_inheritance() -> None:
    # 1. Never chain negated premises
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Whale", "is_a", "Fish", negated=True),
            Triple("Fish", "is_a", "Cold-blooded Animal"),
            Triple("Fish", "has", "gills"),
        ]
    )
    ReasoningEngine(kg).run()
    assert ("whale", "is_a", "cold-blooded animal") not in kg.derived_facts
    assert ("whale", "has", "gills") not in kg.derived_facts

    # 2. Intermediate negated inheritance does not leak past subclass
    kg2 = KnowledgeGraph()
    kg2.add_triples(
        [
            Triple("Bird", "has", "flight"),
            Triple("Flightless Bird", "is_a", "Bird"),
            Triple("Flightless Bird", "has", "flight", negated=True),
            Triple("Penguin", "is_a", "Flightless Bird"),
        ]
    )
    ReasoningEngine(kg2).run()
    assert ("flightless bird", "has", "flight") not in kg2.derived_facts
    assert ("penguin", "has", "flight") not in kg2.derived_facts
    assert any(c.resolution == "blocked_by_negation" for c in kg2.inference_conflicts)

    # 3. Contradicted stored edge under keep_both is not chained
    kg3 = KnowledgeGraph(GraphConfig(contradiction_policy="keep_both"))
    kg3.add_triples(
        [
            Triple("Pluto", "is_a", "Planet"),
            Triple("Pluto", "is_not_a", "Planet"),
            Triple("Planet", "has", "cleared orbit"),
        ]
    )
    ReasoningEngine(kg3).run()
    assert ("pluto", "has", "cleared orbit") not in kg3.derived_facts


def test_specific_stored_fact_overrides_inherited_property() -> None:
    cfg = ReasoningConfig(
        has_property_relations=DEFAULT_HAS_PROPERTY_RELATIONS | {"has_legs"},
        functional_relations=frozenset({"has_legs"}),
    )
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Mammal", "has_legs", "4", confidence=1.0),
            Triple("Dog", "is_a", "Mammal", confidence=1.0),
            Triple("Three-legged Dog", "is_a", "Dog", confidence=1.0),
            Triple("Three-legged Dog", "has_legs", "3", confidence=1.0),
            Triple("Injured Puppy", "is_a", "Three-legged Dog", confidence=1.0),
        ]
    )

    ReasoningEngine(kg, cfg).run()
    # Dog inherits 4 legs
    assert ("dog", "has_legs", "4") in kg.derived_facts
    # Specific stored fact (3 legs) overrides inherited (4 legs) for Three-legged Dog
    assert ("three-legged dog", "has_legs", "4") not in kg.derived_facts
    # Injured Puppy inherits 3 legs from Three-legged Dog, NOT 4 from Mammal/Dog
    assert ("injured puppy", "has_legs", "3") in kg.derived_facts
    assert ("injured puppy", "has_legs", "4") not in kg.derived_facts
    assert any(c.resolution == "kept_stored_override" for c in kg.inference_conflicts)


def test_conflicts_report_both_and_derive_neither() -> None:
    # Diamond multiple-inheritance functional conflict
    cfg = ReasoningConfig(
        has_property_relations=DEFAULT_HAS_PROPERTY_RELATIONS | {"has_reproduction"},
        functional_relations=frozenset({"has_reproduction"}),
    )
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Mammal", "has_reproduction", "live_birth"),
            Triple("EggLayer", "has_reproduction", "eggs"),
            Triple("Platypus", "is_a", "Mammal"),
            Triple("Platypus", "is_a", "EggLayer"),
        ]
    )
    res = ReasoningEngine(kg, cfg).run()
    assert ("platypus", "has_reproduction", "live_birth") not in kg.derived_facts
    assert ("platypus", "has_reproduction", "eggs") not in kg.derived_facts
    assert res.conflict_count == 1
    assert kg.inference_conflicts[0].resolution == "derived_neither"
    assert len(kg.inference_conflicts[0].conflicting_facts) == 2

    # Symmetric antonym conflict: both derived conclusions suppressed and reported
    kg_ant = KnowledgeGraph()
    kg_ant.add_triples(
        [
            Triple("Alpha", "equivalent_to", "Beta"),
            Triple("Alpha", "distinct_from", "Beta"),
        ]
    )
    # Use keep_both for stored vs derived check OR antonym conflict on symmetric closures:
    ReasoningEngine(kg_ant).run()
    assert ("beta", "equivalent_to", "alpha") not in kg_ant.derived_facts
    assert ("beta", "distinct_from", "alpha") not in kg_ant.derived_facts
    assert len(kg_ant.inference_conflicts) == 1
    assert kg_ant.inference_conflicts[0].resolution == "derived_neither"


def test_missing_and_false_premises_and_source_change_invalidation() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("A", "is_a", "B", confidence=0.9),
            Triple("B", "is_a", "C", confidence=0.8),
            Triple("X", "is_a", "Y", confidence=0.0),  # zero-confidence false/empty premise
            Triple("Y", "is_a", "Z", confidence=1.0),
            Triple("Lonely", "is_a", "Island", confidence=1.0),  # missing second hop
        ]
    )
    engine = ReasoningEngine(kg)
    engine.run()
    assert ("a", "is_a", "c") in kg.derived_facts
    assert ("x", "is_a", "z") not in kg.derived_facts
    assert len(engine.facts_for("Lonely")) == 0

    # Updating confidence invalidates dependent derived fact immediately
    kg.add_triple(Triple("B", "is_a", "C", confidence=1.0))
    assert ("a", "is_a", "c") not in kg.derived_facts
    engine.run()
    assert kg.derived_facts[("a", "is_a", "c")].confidence == pytest.approx(0.9 * 0.85)

    # Removing a source edge invalidates derived facts immediately
    assert kg.remove_edge("B", "is_a", "C") is not None
    assert ("a", "is_a", "c") not in kg.derived_facts
    engine.run()
    assert ("a", "is_a", "c") not in kg.derived_facts


def test_persistence_and_old_schema_v1_v2_migration(tmp_path: Path) -> None:
    # Build an authentic Schema v2 database (without v3 derived_facts/negated_facts/inference_conflicts tables)
    old_db = tmp_path / "old_v2.db"
    now_iso = to_utc_iso(utc_now())
    conn = sqlite3.connect(old_db)
    conn.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY, label TEXT NOT NULL, aliases_json TEXT NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            access_count INTEGER NOT NULL, metadata_json TEXT NOT NULL
        );
        CREATE TABLE edges (
            source TEXT NOT NULL, relation TEXT NOT NULL, target TEXT NOT NULL,
            weight REAL NOT NULL, confidence REAL NOT NULL, reinforcement_count INTEGER NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_accessed TEXT NOT NULL,
            source_texts_json TEXT NOT NULL, contradiction_count INTEGER NOT NULL, metadata_json TEXT NOT NULL,
            PRIMARY KEY (source, relation, target)
        );
        CREATE TABLE contradictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, incoming_json TEXT NOT NULL,
            existing_source TEXT NOT NULL, existing_relation TEXT NOT NULL, existing_target TEXT NOT NULL,
            reason TEXT NOT NULL, resolution TEXT NOT NULL, timestamp TEXT NOT NULL, merge_id TEXT
        );
        CREATE TABLE merges (
            merge_id TEXT PRIMARY KEY, seq INTEGER NOT NULL, source_id TEXT NOT NULL, target_id TEXT NOT NULL,
            timestamp TEXT NOT NULL, score REAL, reason TEXT NOT NULL, drop_self_loops INTEGER NOT NULL,
            reverted INTEGER NOT NULL, reverted_at TEXT, payload_json TEXT NOT NULL
        );
        """
    )
    conn.execute("INSERT INTO metadata VALUES ('schema_version', '2')")
    for nid, lbl in [("heap", "Heap"), ("binary tree", "Binary Tree"), ("tree", "Tree")]:
        conn.execute(
            "INSERT INTO nodes VALUES (?, ?, '[]', ?, ?, 0, '{}')",
            (nid, lbl, now_iso, now_iso),
        )
    conn.execute(
        "INSERT INTO edges VALUES ('heap', 'is_a', 'binary tree', 1.5, 0.9, 1, ?, ?, ?, '[\"s1\"]', 0, '{}')",
        (now_iso, now_iso, now_iso),
    )
    conn.execute(
        "INSERT INTO edges VALUES ('binary tree', 'is_a', 'tree', 1.2, 0.8, 1, ?, ?, ?, '[\"s2\"]', 0, '{}')",
        (now_iso, now_iso, now_iso),
    )
    conn.commit()
    conn.close()

    with SQLiteStorage(old_db) as storage:
        # Read-only load succeeds on v2 schema
        loaded_v2 = storage.load()
        assert loaded_v2.get_edge("Heap", "is_a", "Binary Tree").weight == pytest.approx(1.5)  # type: ignore[union-attr]
        # Explicit migration upgrades safely to schema v3 preserving all data
        new_ver = storage.migrate()
        assert new_ver == SCHEMA_VERSION
        assert storage.read_metadata()["schema_version"] == str(SCHEMA_VERSION)

    # Reject unsupported schema version before mutating anything
    bad_db = tmp_path / "bad.db"
    bad_db.write_bytes(old_db.read_bytes())
    c_bad = sqlite3.connect(bad_db)
    c_bad.execute("UPDATE metadata SET value = '99' WHERE key = 'schema_version'")
    c_bad.commit()
    c_bad.close()
    with SQLiteStorage(bad_db) as storage_bad:
        with pytest.raises(ValueError, match="Unsupported JARVIS schema_version"):
            storage_bad.migrate()

    # Open migrated DB in Jarvis, reason, save, reload, and verify derived_facts round-trip
    with Jarvis(db_path=old_db) as j1:
        res = j1.reason()
        assert res.derived_count == 1
        j1.flush()

    reloaded = KnowledgeGraph.load(old_db)
    df = reloaded.derived_facts.get(("heap", "is_a", "tree"))
    assert df is not None
    assert df.rule == RULE_IS_A
    assert df.depth == 1
    assert df.confidence == pytest.approx(0.8 * 0.85)
    assert df.source_edge_keys == (("binary tree", "is_a", "tree"), ("heap", "is_a", "binary tree"))


def test_merge_and_unmerge_recompute_derived_facts(tmp_path: Path) -> None:
    db_path = tmp_path / "merge_reason.db"
    with Jarvis(db_path=db_path) as jarvis:
        jarvis.ingest_triples(
            [
                Triple("B-Tree", "is_a", "Search Tree", source_text="B-Tree is a search tree."),
                Triple("Tree", "has", "root node", source_text="A tree has a root node."),
            ]
        )
        # Before merge, "Search Tree" and "Tree" are separate so B-Tree does not inherit "root node"
        jarvis.reason()
        assert ("b-tree", "has", "root node") not in jarvis.graph.derived_facts

        merge_rec = jarvis.merge_nodes("Search Tree", "Tree", score=0.95, reason="synonym")
        jarvis.reason()
        assert ("b-tree", "has", "root node") in jarvis.graph.derived_facts
        jarvis.flush()

        # Revert merge after persistence
        jarvis.unmerge(merge_rec.merge_id)
        # Stale derived fact must be invalidated immediately on unmerge
        assert ("b-tree", "has", "root node") not in jarvis.graph.derived_facts
        jarvis.reason()
        assert ("b-tree", "has", "root node") not in jarvis.graph.derived_facts


def test_explain_returns_chain_and_source_sentences() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("Heap", "is_a", "Binary Tree", confidence=0.9, source_text="A heap is a binary tree."),
            Triple("Binary Tree", "is_a", "Tree", confidence=0.95, source_text="A binary tree is a tree."),
            Triple("Tree", "has", "root", confidence=1.0, source_text="Every tree has a root."),
        ]
    )
    engine = ReasoningEngine(kg)
    engine.run()

    exp = engine.explain(("Heap", "has", "root"))
    assert exp.status == "derived"
    assert exp.rule == RULE_HAS_PROPERTY
    assert exp.depth == 2
    assert len(exp.source_edges) == 3
    all_sentences = {s for item in exp.source_sentences for s in item["source_texts"]}
    assert "A heap is a binary tree." in all_sentences
    assert "A binary tree is a tree." in all_sentences
    assert "Every tree has a root." in all_sentences
    assert "[derived: has_property_inheritance, d=2" in exp.formatted
    assert "[stored] (Tree, has, root)" in exp.formatted

    stored_exp = engine.explain(("Tree", "has", "root"))
    assert stored_exp.status == "stored"
    assert stored_exp.depth == 0
    assert engine.explain(("Nonexistent", "is_a", "Thing")).status == "not_found"


def test_query_labels_stored_vs_derived_toggle_and_never_reinforces_stored_edges() -> None:
    kg = KnowledgeGraph(GraphConfig(query_reinforce_delta=0.25))
    kg.add_triples(
        [
            Triple("Heap", "is_a", "Binary Tree", confidence=0.9, source_text="s1"),
            Triple("Binary Tree", "is_a", "Tree", confidence=0.95, source_text="s2"),
            Triple("Tree", "has", "root", confidence=1.0, source_text="s3"),
        ]
    )
    ReasoningEngine(kg).run()

    tree_edge_before = kg.get_edge("Tree", "has", "root")
    bt_edge_before = kg.get_edge("Binary Tree", "is_a", "Tree")
    assert tree_edge_before is not None and bt_edge_before is not None
    w_tree_before = tree_edge_before.weight
    rc_tree_before = tree_edge_before.reinforcement_count
    w_bt_before = bt_edge_before.weight
    rc_bt_before = bt_edge_before.reinforcement_count

    # Query "Heap" with max_depth=1 (only traverses Heap->Binary Tree) + reasoning ON
    qe = BFSQueryEngine(kg, BFSQueryConfig(max_depth=1, reinforce_on_query=True, use_reasoning=True))
    res = qe.query("What do we know about Heap?")

    assert res.reasoning_used is True
    assert any(f.status == "stored" and f.key == ("heap", "is_a", "binary tree") for f in res.facts)
    assert any(f.status == "derived" and f.key == ("heap", "has", "root") for f in res.facts)
    assert "(stored" in res.context or ", stored)" in res.context
    assert "[derived: has_property_inheritance" in res.context or "(derived: has_property_inheritance" in res.context

    # Traversed stored edge WAS reinforced, while non-traversed premise edges behind derived fact were NOT!
    assert kg.get_edge("Heap", "is_a", "Binary Tree").reinforcement_count == 2  # type: ignore[union-attr]
    assert kg.get_edge("Tree", "has", "root").weight == pytest.approx(w_tree_before)  # type: ignore[union-attr]
    assert kg.get_edge("Tree", "has", "root").reinforcement_count == rc_tree_before  # type: ignore[union-attr]
    assert kg.get_edge("Binary Tree", "is_a", "Tree").weight == pytest.approx(w_bt_before)  # type: ignore[union-attr]
    assert kg.get_edge("Binary Tree", "is_a", "Tree").reinforcement_count == rc_bt_before  # type: ignore[union-attr]

    # Turning reasoning off excludes derived facts completely
    res_off = qe.query("What do we know about Heap?", use_reasoning=False)
    assert res_off.reasoning_used is False
    assert res_off.derived_facts == []
    assert all(f.status == "stored" for f in res_off.facts)
    assert "derived:" not in res_off.context


def test_schema_v1_migration_and_rollback_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    v1_db = tmp_path / "old_v1.db"
    now_iso = to_utc_iso(utc_now())
    conn = sqlite3.connect(v1_db)
    conn.executescript(
        """
        CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE TABLE nodes (
            id TEXT PRIMARY KEY, label TEXT NOT NULL, aliases_json TEXT NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL,
            access_count INTEGER NOT NULL, metadata_json TEXT NOT NULL
        );
        CREATE TABLE edges (
            source TEXT NOT NULL, relation TEXT NOT NULL, target TEXT NOT NULL,
            weight REAL NOT NULL, confidence REAL NOT NULL, reinforcement_count INTEGER NOT NULL,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL, last_accessed TEXT NOT NULL,
            source_texts_json TEXT NOT NULL, contradiction_count INTEGER NOT NULL, metadata_json TEXT NOT NULL,
            PRIMARY KEY (source, relation, target)
        );
        CREATE TABLE contradictions (
            id INTEGER PRIMARY KEY AUTOINCREMENT, incoming_json TEXT NOT NULL,
            existing_source TEXT NOT NULL, existing_relation TEXT NOT NULL, existing_target TEXT NOT NULL,
            reason TEXT NOT NULL, resolution TEXT NOT NULL, timestamp TEXT NOT NULL
        );
        """
    )
    conn.execute("INSERT INTO metadata VALUES ('schema_version', '1')")
    for nid, lbl in [("cpu", "CPU"), ("mmu", "MMU"), ("tlb", "TLB")]:
        conn.execute(
            "INSERT INTO nodes VALUES (?, ?, '[]', ?, ?, 0, '{}')",
            (nid, lbl, now_iso, now_iso),
        )
    conn.execute(
        "INSERT INTO edges VALUES ('tlb', 'part_of', 'mmu', 1.0, 1.0, 1, ?, ?, ?, '[\"s1\"]', 0, '{}')",
        (now_iso, now_iso, now_iso),
    )
    conn.execute(
        "INSERT INTO edges VALUES ('mmu', 'part_of', 'cpu', 1.0, 1.0, 1, ?, ?, ?, '[\"s2\"]', 0, '{}')",
        (now_iso, now_iso, now_iso),
    )
    conn.commit()
    conn.close()

    # Rollback on mid-migration failure must keep v1 intact
    with SQLiteStorage(v1_db) as storage_fail:
        def _boom(*_args: object, **_kwargs: object) -> None:
            raise sqlite3.OperationalError("simulated migration crash")

        monkeypatch.setattr(storage_fail, "_apply_schema_ddl", _boom)
        with pytest.raises(sqlite3.OperationalError, match="simulated migration crash"):
            storage_fail.migrate()
        assert storage_fail.read_metadata()["schema_version"] == "1"

    # Successful migration upgrades to v3 and preserves v1 data
    with SQLiteStorage(v1_db) as storage:
        assert storage.migrate() == SCHEMA_VERSION
        assert storage.read_metadata()["schema_version"] == str(SCHEMA_VERSION)

    with Jarvis(db_path=v1_db) as j:
        q_res = j.query("TLB")
        assert any(
            f.status == "derived" and f.key == ("tlb", "part_of", "cpu")
            for f in q_res.facts
        )
        ans_no_reason = j.ask("TLB", use_reasoning=False)
        assert ans_no_reason.query_result.derived_facts == []
        exp = j.explain(("TLB", "part_of", "CPU"))
        assert exp.status == "derived"
        assert exp.rule == RULE_PART_OF
