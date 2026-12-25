"""Tests for reversible node merging, WordNet/SimLex dataset invariants, and EntityMerger."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import pytest

from jarvis.engine import Jarvis
from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.merging import (
    EntityMerger,
    LabeledPair,
    base_rate_adjusted_precision,
    build_wordnet_dataset,
    canonical_pair_key,
    compute_binary_metrics,
    evaluate_labelled_pairs_csv,
    evaluate_two_stage_pipeline,
    export_unlabelled_graph_pairs,
    select_precision_threshold,
    select_two_stage_thresholds,
)
from jarvis.models import Triple


def test_merge_nodes_logs_handles_self_loops_and_is_reversible_after_reload(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "merge_revert.db"
    kg = KnowledgeGraph(GraphConfig(initial_weight=1.0, max_weight=5.0))
    kg.add_triple(Triple("Alice", "works_at", "Acme", confidence=1.0, source_text="t1"))
    kg.add_triple(Triple("Alice Smith", "works_at", "Acme", confidence=0.8, source_text="t2"))
    kg.add_triple(Triple("Alice", "same_as", "Alice Smith", confidence=0.9))
    kg.add_triple(Triple("Bob", "knows", "Alice Smith", confidence=0.7))

    rec = kg.merge_nodes("Alice Smith", "Alice", score=0.94, reason="test_merge")
    assert rec.source_id == "alice smith"
    assert rec.target_id == "alice"
    assert rec.score == pytest.approx(0.94)
    assert ("alice", "same_as", "alice smith") in rec.self_loops_dropped
    assert kg.get_node("alice smith") is kg.get_node("alice")  # resolved via alias
    assert kg.get_edge("Alice", "same_as", "Alice") is None

    combined = kg.get_edge("Alice", "works_at", "Acme")
    assert combined is not None
    assert combined.weight == pytest.approx(1.8)
    assert combined.reinforcement_count == 2
    assert kg.get_edge("Bob", "knows", "Alice") is not None

    # Save and reload, then revert the merge
    kg.save(db_path)
    loaded = KnowledgeGraph.load(db_path)
    assert len(loaded.merge_history) == 1
    assert loaded.merge_history[0].reverted is False

    reverted_rec = loaded.unmerge()
    assert reverted_rec.reverted is True
    loaded.save(db_path)

    reloaded_after_unmerge = KnowledgeGraph.load(db_path)
    assert "alice" in reloaded_after_unmerge.nodes
    assert "alice smith" in reloaded_after_unmerge.nodes
    assert reloaded_after_unmerge.get_node("alice") is not reloaded_after_unmerge.get_node("alice smith")

    alice_works = reloaded_after_unmerge.get_edge("Alice", "works_at", "Acme")
    smith_works = reloaded_after_unmerge.get_edge("Alice Smith", "works_at", "Acme")
    assert alice_works is not None and alice_works.weight == pytest.approx(1.0)
    assert smith_works is not None and smith_works.weight == pytest.approx(0.8)
    assert reloaded_after_unmerge.get_edge("Alice", "same_as", "Alice Smith") is not None
    assert reloaded_after_unmerge.get_edge("Bob", "knows", "Alice Smith") is not None
    assert reloaded_after_unmerge.get_edge("Bob", "knows", "Alice") is None


def test_merge_nodes_handles_conflicting_edges_explicitly_and_reverts(
    tmp_path: Path,
) -> None:
    db_path = tmp_path / "merge_conflict.db"
    kg = KnowledgeGraph(GraphConfig(contradiction_policy="replace_weaker"))
    kg.add_triple(Triple("Alice", "lives_in", "London", confidence=0.6))
    kg.add_triple(Triple("Alice Smith", "lives_in", "Paris", confidence=1.0))
    kg.add_triple(Triple("Alice", "likes", "Tea", confidence=0.5))
    kg.add_triple(Triple("Alice Smith", "dislikes", "Tea", confidence=0.9))

    rec = kg.merge_nodes("Alice Smith", "Alice")
    assert len(rec.conflicts_detected) == 2
    assert kg.get_edge("Alice", "lives_in", "London") is None
    assert kg.get_edge("Alice", "lives_in", "Paris") is not None
    assert kg.get_edge("Alice", "likes", "Tea") is None
    assert kg.get_edge("Alice", "dislikes", "Tea") is not None
    assert len(kg.contradictions) == 2

    kg.save(db_path)
    loaded = KnowledgeGraph.load(db_path)
    loaded.unmerge(rec.merge_id)
    loaded.save(db_path)

    final = KnowledgeGraph.load(db_path)
    assert final.get_edge("Alice", "lives_in", "London") is not None
    assert final.get_edge("Alice Smith", "lives_in", "Paris") is not None
    assert final.get_edge("Alice", "likes", "Tea") is not None
    assert final.get_edge("Alice Smith", "dislikes", "Tea") is not None
    assert final.contradictions == []


def test_dependent_unmerge_order_enforced() -> None:
    kg = KnowledgeGraph()
    kg.add_node("A")
    kg.add_node("B")
    kg.add_node("C")
    m1 = kg.merge_nodes("A", "B")
    m2 = kg.merge_nodes("B", "C")

    with pytest.raises(ValueError, match="before reverting dependent merge"):
        kg.unmerge(m1.merge_id)

    kg.unmerge(m2.merge_id)
    kg.unmerge(m1.merge_id)
    assert {"a", "b", "c"} <= set(kg.nodes.keys())


def test_auto_merge_off_by_default_and_dry_run_propose_merges() -> None:
    def mock_sim(a: str, b: str) -> float:
        pair = {a.lower(), b.lower()}
        if pair == {"nyc", "new york city"}:
            return 0.93
        return 0.2

    merger = EntityMerger(mock_sim, threshold=0.85)
    jarvis = Jarvis(entity_merger=merger)
    assert jarvis.auto_merge is False

    jarvis.ingest("NYC is in USA. New York City is in Canada.")
    assert "nyc" in jarvis.graph.nodes
    assert "new york city" in jarvis.graph.nodes

    proposals = jarvis.propose_merges()
    assert len(proposals) == 1
    prop = proposals[0]
    assert {prop.source_id, prop.target_id} == {"nyc", "new york city"}
    assert prop.score == pytest.approx(0.93)
    assert any("exclusive_relation_conflict" in c for c in prop.conflict_previews)
    # Dry-run must NOT mutate the graph
    assert "nyc" in jarvis.graph.nodes
    assert "new york city" in jarvis.graph.nodes


# --- Minimal synthetic WordNet stub for fast deterministic invariant testing ---


@dataclass
class _MockLemma:
    _name: str
    _antonyms: list[_MockLemma]

    def name(self) -> str:
        return self._name

    def antonyms(self) -> list[_MockLemma]:
        return self._antonyms


class _MockSynset:
    def __init__(self, name: str, lemma_names: list[str]) -> None:
        self._name = name
        self._lemmas = [_MockLemma(n, []) for n in lemma_names]
        self._hypernyms: list[_MockSynset] = []
        self._hyponyms: list[_MockSynset] = []

    def name(self) -> str:
        return self._name

    def lemmas(self) -> list[_MockLemma]:
        return self._lemmas

    def hypernyms(self) -> list[_MockSynset]:
        return self._hypernyms

    def hyponyms(self) -> list[_MockSynset]:
        return self._hyponyms


class _MockWordNet:
    def __init__(self, synsets: list[_MockSynset]) -> None:
        self._synsets = synsets

    def all_synsets(self) -> list[_MockSynset]:
        return self._synsets


def _build_mock_wordnet() -> _MockWordNet:
    # Include: synonyms, case/punct twin (U.S. vs US), pos+neg conflict (bank vs riverbank),
    # SimLex pair (happy vs cheerful), and multiple disjoint word groups for train/val/test.
    s_auto = _MockSynset("auto.n.01", ["car", "automobile"])
    s_vehicle = _MockSynset("vehicle.n.01", ["vehicle", "conveyance"])
    s_bike = _MockSynset("bike.n.01", ["bicycle", "cycle"])
    s_vehicle._hyponyms = [s_auto, s_bike]
    s_auto._hypernyms = [s_vehicle]
    s_bike._hypernyms = [s_vehicle]

    s_us = _MockSynset("us.n.01", ["U.S.", "US", "America"])
    s_hot = _MockSynset("hot.a.01", ["hot", "warm"])
    s_cold = _MockSynset("cold.a.01", ["cold", "frigid"])
    s_hot.lemmas()[0]._antonyms.append(s_cold.lemmas()[0])
    s_cold.lemmas()[0]._antonyms.append(s_hot.lemmas()[0])

    # Polysemous conflict: bank vs riverbank in both synonym and hypernym
    s_bank1 = _MockSynset("bank.n.01", ["bank", "riverbank"])
    s_bank2 = _MockSynset("bank.n.02", ["shore"])
    s_bank1._hypernyms = [s_bank2]
    s_bank_sub = _MockSynset("riverbank.n.01", ["riverbank"])
    s_bank_sub._hypernyms = [s_bank1]

    # SimLex excluded pair
    s_happy = _MockSynset("happy.a.01", ["happy", "cheerful"])
    s_sad = _MockSynset("sad.a.01", ["sad", "unhappy"])
    s_happy.lemmas()[0]._antonyms.append(s_sad.lemmas()[0])

    # Additional groups so train/val/test each get words
    s_fast = _MockSynset("fast.a.01", ["quick", "rapid"])
    s_slow = _MockSynset("slow.a.01", ["slow", "sluggish"])
    s_fast.lemmas()[0]._antonyms.append(s_slow.lemmas()[0])

    s_dog = _MockSynset("dog.n.01", ["dog", "hound"])
    s_cat = _MockSynset("cat.n.01", ["cat", "feline"])
    s_mammal = _MockSynset("mammal.n.01", ["mammal"])
    s_mammal._hyponyms = [s_dog, s_cat]
    s_dog._hypernyms = [s_mammal]
    s_cat._hypernyms = [s_mammal]

    return _MockWordNet(
        [s_auto, s_vehicle, s_bike, s_us, s_hot, s_cold, s_bank1, s_bank2, s_bank_sub, s_happy, s_sad, s_fast, s_slow, s_dog, s_cat, s_mammal]
    )


def test_wordnet_dataset_invariants_and_simlex_exclusion() -> None:
    mock_wn = _build_mock_wordnet()
    simlex_keys = {canonical_pair_key("happy", "cheerful")}

    ds1 = build_wordnet_dataset(
        seed=42,
        simlex_pair_keys=simlex_keys,
        train_ratio=0.50,
        val_ratio=0.25,
        wn_corpus=mock_wn,
    )
    ds2 = build_wordnet_dataset(
        seed=42,
        simlex_pair_keys=simlex_keys,
        train_ratio=0.50,
        val_ratio=0.25,
        wn_corpus=mock_wn,
    )

    # Fixed seed determinism
    assert ds1.train == ds2.train
    assert ds1.val == ds2.val
    assert ds1.test == ds2.test

    # Case/punctuation variant ("U.S." vs "US") dropped
    assert ds1.stats["dropped_case_or_punct"] >= 1
    # Conflicting pos+neg ("bank" vs "riverbank") dropped
    assert ds1.stats["dropped_conflicted_pos_neg"] >= 1

    # No word overlap across splits
    def words_of(items: list[LabeledPair]) -> set[str]:
        return {tok for p in items for t in (p.term_a, p.term_b) for tok in t.split()}

    assert words_of(ds1.train).isdisjoint(words_of(ds1.val))
    assert words_of(ds1.train).isdisjoint(words_of(ds1.test))
    assert words_of(ds1.val).isdisjoint(words_of(ds1.test))

    # SimLex pair excluded from train and val
    for split_pairs in (ds1.train, ds1.val):
        keys = {canonical_pair_key(p.term_a, p.term_b) for p in split_pairs}
        assert keys.isdisjoint(simlex_keys)


def test_metrics_and_precision_threshold_selection() -> None:
    pairs = [
        LabeledPair("a", "b", 1, "synonym"),
        LabeledPair("c", "d", 1, "synonym"),
        LabeledPair("e", "f", 0, "antonym"),
        LabeledPair("g", "h", 0, "sibling"),
    ]
    scores = [0.92, 0.72, 0.78, 0.40]

    m = compute_binary_metrics(pairs, scores, threshold=0.80)
    assert m.tp == 1 and m.fp == 0 and m.fn == 1 and m.tn == 2
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(0.5)

    best = select_precision_threshold(pairs, scores, min_precision=0.90)
    assert best.threshold >= 0.79
    assert best.precision == pytest.approx(1.0)

    # Check Bayes-adjusted precision when true synonyms are 1 in 20 (5%)
    # With TP=1, FP=1, support_pos=2 -> TPR=0.5; support_neg=2 -> FPR=0.5 => adjusted P = 0.05
    m_equal = compute_binary_metrics(pairs, scores, threshold=0.70)
    assert m_equal.tp == 2 and m_equal.fp == 1
    # TPR=1.0, FPR=0.5 -> (0.05*1.0)/(0.05*1.0 + 0.95*0.5) = 0.05 / 0.525
    assert base_rate_adjusted_precision(m_equal, 0.05) == pytest.approx(0.05 / 0.525)


def test_export_unlabelled_pairs_and_evaluate_hand_labelled_csv(tmp_path: Path) -> None:
    kg = KnowledgeGraph()
    kg.add_node("Alpha")
    kg.add_node("Beta")
    kg.add_node("Gamma")

    csv_path = tmp_path / "manual_200.csv"
    export_unlabelled_graph_pairs(kg, csv_path, limit=200)

    rows = list(csv.DictReader(csv_path.open("r", encoding="utf-8")))
    assert len(rows) == 3
    assert all(r["label"] == "" for r in rows)  # Must never invent labels

    scorer = EntityMerger(lambda a, b: 0.95 if {a, b} == {"Alpha", "Beta"} else 0.1).scorer
    with pytest.raises(ValueError, match="missing or invalid manual label"):
        evaluate_labelled_pairs_csv(csv_path, scorer, threshold=0.8)

    # Simulate user filling in manual labels
    for r in rows:
        r["label"] = "1" if {r["node_a_label"], r["node_b_label"]} == {"Alpha", "Beta"} else "0"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    metrics = evaluate_labelled_pairs_csv(csv_path, scorer, threshold=0.8)
    assert metrics.precision == pytest.approx(1.0)
    assert metrics.recall == pytest.approx(1.0)
    assert metrics.f1 == pytest.approx(1.0)


def test_two_stage_entity_merger_filters_and_evaluates_end_to_end() -> None:
    kg = KnowledgeGraph()
    kg.add_node("NYC")
    kg.add_node("New York City")
    kg.add_node("Boston")
    kg.add_node("Newark")

    # Stage 1 bi-encoder proposes both (NYC, New York City) and false candidate (NYC, Newark)
    def stage1_sim(a: str, b: str) -> float:
        pair = {a.lower(), b.lower()}
        if pair == {"nyc", "new york city"}:
            return 0.72
        if pair == {"nyc", "newark"}:
            return 0.68
        return 0.20

    # Stage 2 cross-encoder accepts (NYC, New York City) and rejects (NYC, Newark)
    def stage2_verify(a: str, b: str) -> float:
        pair = {a.lower(), b.lower()}
        if pair == {"nyc", "new york city"}:
            return 0.94
        return 0.08

    merger = EntityMerger(
        scorer=stage1_sim,
        threshold=0.60,
        verifier=stage2_verify,
        verifier_threshold=0.85,
    )
    proposals = merger.propose_merges(kg)
    assert len(proposals) == 1
    assert {proposals[0].source_id, proposals[0].target_id} == {"nyc", "new york city"}
    assert proposals[0].score == pytest.approx(0.94)
    assert proposals[0].stage1_score == pytest.approx(0.72)

    pairs = [
        LabeledPair("a", "b", 1, "synonym"),
        LabeledPair("c", "d", 1, "synonym"),
        LabeledPair("e", "f", 0, "antonym"),
        LabeledPair("g", "h", 0, "sibling"),
    ]
    s1 = [0.75, 0.40, 0.70, 0.30]
    s2 = [0.91, 0.95, 0.20, 0.10]  # (c, d) fails stage1 even though stage2=0.95!
    m = evaluate_two_stage_pipeline(pairs, s1, s2, stage1_threshold=0.60, stage2_threshold=0.80)
    assert m.tp == 1 and m.fn == 1 and m.fp == 0 and m.tn == 2
    assert m.precision == pytest.approx(1.0)
    assert m.recall == pytest.approx(0.5)

    t1, t2, tuned = select_two_stage_thresholds(
        pairs, s1, s2, min_precision=0.90, stage1_grid=[0.35, 0.60], stage2_grid=[0.80, 0.90]
    )
    assert t1 == pytest.approx(0.35)
    assert t2 == pytest.approx(0.80)
    assert tuned.precision == pytest.approx(1.0)
    assert tuned.recall == pytest.approx(1.0)
