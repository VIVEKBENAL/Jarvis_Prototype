"""Unit tests for JARVIS v1.1 Phase 1 semantic retrieval and shared source helpers."""

from __future__ import annotations

from pathlib import Path

from jarvis.engine import Jarvis
from jarvis.graph import KnowledgeGraph
from jarvis.models import Triple
from jarvis.query import BFSQueryConfig, BFSQueryEngine
from jarvis.sources import load_corpus_chunk_sentences, resolve_fact_source_sentence
from scripts.stage3_benchmark import WhitespaceTokenCounter
from scripts.v1_1_phase1 import (
    _select_simplest_unless_two_question_gain,
    pack_query_facts_within_budget,
)


class _ConceptFakeEmbedder:
    """Deterministic orthogonal/synonym-aware embedder for testing semantic switches offline."""

    model_name = "fake-semantic-test"

    def encode(self, texts):
        vecs = []
        for text in texts:
            low = text.lower()
            # Dim 0: processor/cpu paraphrase cluster
            d0 = 1.0 if any(k in low for k in ("cpu", "central processor", "central processing", "arithmetic", "alu")) else 0.0
            # Dim 1: memory/cache paraphrase cluster
            d1 = 1.0 if any(k in low for k in ("cache", "fast buffer", "memory")) else 0.0
            # Dim 2: compiler cluster
            d2 = 1.0 if any(k in low for k in ("compiler", "front end", "parser")) else 0.0
            v = [d0, d1, d2, 0.05]
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            vecs.append([x / norm for x in v])
        return vecs


def test_semantic_seeds_match_paraphrased_aliases() -> None:
    kg = KnowledgeGraph()
    kg.add_node("central processing unit", aliases=["CPU"])
    kg.add_triples(
        [
            Triple("central processing unit", "contains", "ALU"),
            Triple("central processing unit", "reads", "registers"),
        ]
    )

    eng = BFSQueryEngine(
        kg,
        BFSQueryConfig(
            max_depth=2,
            max_seeds=3,
            reinforce_on_query=False,
            bfs_mode="hub_balanced",
            use_semantic_seeds=False,
            semantic_min_seed_sim=0.5,
        ),
        embedder=_ConceptFakeEmbedder(),
    )
    # Without semantic seeds, query sharing zero tokens with label/aliases misses.
    lex_only = eng.query("Where does arithmetic execute?", use_semantic_seeds=False)
    assert lex_only.seed_nodes == []

    # With semantic seeds on, paraphrase cluster hits "central processing unit" via its alias.
    with_sem = eng.query("Where does arithmetic execute?", use_semantic_seeds=True)
    assert "central processing unit" in with_sem.seed_nodes
    assert "ALU" in with_sem.context


def test_semantic_fact_ranking_prioritizes_similarity_then_distance() -> None:
    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("CPU", "connected_to", "display port"),   # hop 1, off-topic
            Triple("CPU", "contains", "control unit"),       # hop 1, off-topic for cache
            Triple("CPU", "uses", "fast buffer"),            # hop 1, high similarity to cache query
            Triple("fast buffer", "is_a", "cache memory"),   # hop 2, high similarity to cache query
        ]
    )
    eng = BFSQueryEngine(
        kg,
        BFSQueryConfig(
            max_depth=2,
            max_edges=10,
            min_activation=0.01,
            hop_decay=0.8,
            reinforce_on_query=False,
            bfs_mode="hub_balanced",
            use_semantic_seeds=True,
            semantic_fact_ranking=True,
            distance_penalty=0.05,
        ),
        embedder=_ConceptFakeEmbedder(),
    )
    res = eng.query("How does CPU use cache fast buffer?")
    top_triples = [(t.subject, t.relation, t.object) for t in res.triples[:2]]
    assert ("CPU", "uses", "fast buffer") in top_triples
    # Same-similarity hop 1 beats hop 2 ("CPU uses fast buffer" before "fast buffer is_a cache memory")
    assert res.triples[0].object == "fast buffer"


def test_source_sentence_switch_resolves_and_deduplicates_within_budget(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    sent = "The MMU translates logical addresses and handles memory paging cleanly."
    (corpus_dir / "CPU.txt").write_text(f"{sent}\nAnother filler line.", encoding="utf-8")

    kg = KnowledgeGraph()
    kg.add_triples(
        [
            Triple("MMU", "translates", "logical addresses", source_text="CPU.txt::chunk_0"),
            Triple("MMU", "handles", "memory paging", source_text="CPU.txt::chunk_0"),
        ]
    )

    chunk_sents = load_corpus_chunk_sentences(corpus_dir)
    assert "CPU.txt::chunk_0" in chunk_sents
    assert resolve_fact_source_sentence(kg, ("mmu", "translates", "logical addresses"), chunk_sents=chunk_sents) == sent

    eng = BFSQueryEngine(
        kg,
        BFSQueryConfig(
            max_depth=2,
            reinforce_on_query=False,
            bfs_mode="hub_balanced",
            corpus_dir=str(corpus_dir),
            include_source_sentences=False,
        ),
    )
    plain = eng.query("MMU")
    assert "| Source:" not in plain.context

    with_src = eng.query("MMU", include_source_sentences=True)
    assert with_src.context.count(f"| Source: {sent}") == 1  # deduplicated across both facts

    packed, tok = pack_query_facts_within_budget(
        with_src.facts,
        WhitespaceTokenCounter(),
        max_context_tokens=20,
        include_source_sentences=True,
        source_format="inline_dedup",
    )
    assert 0 < tok <= 20
    assert packed


def test_two_question_selection_rule_picks_simplest_on_small_diff() -> None:
    trials = [
        {"label": "simple", "complexity_rank": 0, "answerable_hits": 18, "multi_hop_two_hop_hits": 2, "single_fact_hits": 13},
        {"label": "complex", "complexity_rank": 2, "answerable_hits": 19, "multi_hop_two_hop_hits": 3, "single_fact_hits": 14},
    ]
    assert _select_simplest_unless_two_question_gain(trials)["label"] == "simple"

    trials[1]["answerable_hits"] = 20
    assert _select_simplest_unless_two_question_gain(trials)["label"] == "complex"


def test_semantic_disk_cache_roundtrip_and_jarvis_forwarding(tmp_path: Path) -> None:
    jarvis = Jarvis(
        query_config=BFSQueryConfig(
            reinforce_on_query=False,
            bfs_mode="semantic",
            embedding_cache_dir=str(tmp_path / "sem_cache"),
        ),
    )
    # Swap embedder cleanly for fast offline test execution
    jarvis.query_engine._embedder = _ConceptFakeEmbedder()
    jarvis.ingest_triples([Triple("CPU", "contains", "ALU", source_text="The CPU contains the ALU.")])

    r1 = jarvis.query("arithmetic ALU")
    r2 = jarvis.query("arithmetic ALU")
    assert r1.context == r2.context
    assert "| Source: The CPU contains the ALU." in r1.context
    assert list((tmp_path / "sem_cache").glob("*.npz"))
