"""Offline tests for Design B judge integration, cost preflight, source sentences, and reversibility."""

from __future__ import annotations

import csv
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from jarvis.engine import Jarvis
from jarvis.graph import GraphConfig, KnowledgeGraph
from jarvis.llm import CallableLLMClient, LLMError
from jarvis.merging import (
    CallablePairScorer,
    EntityMerger,
    FROZEN_MERGE_JUDGE_SYSTEM_PROMPT,
    LLMMergeJudge,
    build_node_source_sentence_lookup,
    estimate_judge_cost,
)
from jarvis.models import MergeProposal, Triple
from scripts.eval_teacher_tuning import _TEACHER_SYSTEM_PROMPT
from scripts.stage1_judge_merges import (
    apply_approved_review_csv,
    apply_approved_stage1_merges,
    export_review_csv,
    parse_index_selection,
    prepare_work_db_copy,
    run_stage1_judge_dry_run,
    run_stage1_preflight,
    unmerge_stage1,
)


class _DummyEmbeddingScorer:
    """Deterministic scorer exposing encode_labels() to test vectorized blocking."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self._vectors = vectors

    def encode_labels(self, labels: list[str]) -> np.ndarray:
        arr = np.asarray([self._vectors.get(lbl, [0.0, 0.0, 1.0]) for lbl in labels], dtype=np.float32)
        norms = np.linalg.norm(arr, axis=1, keepdims=True)
        norms[norms == 0.0] = 1.0
        return arr / norms

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        emb = self.encode_labels([t for pair in pairs for t in pair])
        out = []
        for idx in range(len(pairs)):
            va, vb = emb[2 * idx], emb[2 * idx + 1]
            out.append(float((va * vb).sum()))
        return out


def test_frozen_prompt_matches_eval_teacher_tuning_verbatim() -> None:
    assert FROZEN_MERGE_JUDGE_SYSTEM_PROMPT == _TEACHER_SYSTEM_PROMPT
    assert "same_concept" in FROZEN_MERGE_JUDGE_SYSTEM_PROMPT


def test_source_sentence_lookup_resolves_corpus_chunk_ids_and_inline_texts(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "Cpu.txt").write_text(
        "A central processing unit executes instructions. Modern CPUs use pipelines.",
        encoding="utf-8",
    )
    kg = KnowledgeGraph()
    kg.add_triple(
        Triple(
            "central processing unit",
            "executes",
            "instruction",
            source_text="Cpu.txt::chunk_0",
        )
    )
    kg.add_triple(
        Triple(
            "CPU",
            "uses",
            "pipeline",
            source_text="Cpu.txt::chunk_0",
        )
    )
    kg.add_triple(
        Triple(
            "RAM",
            "stores",
            "data",
            source_text="Random access memory stores active working data.",
        )
    )

    lookup = build_node_source_sentence_lookup(kg, corpus_dir=corpus_dir)
    assert "central processing unit" in lookup["central processing unit"].lower()
    assert "cpus" in lookup["cpu"].lower()
    assert "active working data" in lookup["ram"].lower()


def test_vectorized_blocking_plus_judge_is_dry_run_and_keeps_sources(tmp_path: Path) -> None:
    calls: list[tuple[str, str]] = []

    def fake_judge(prompt: str, sys_prompt: str = "") -> str:
        calls.append((prompt, sys_prompt))
        payload = json.loads(prompt.split("\n\n", 1)[1])
        results = []
        for item in payload:
            pair_terms = {item["term_a"].lower(), item["term_b"].lower()}
            if pair_terms == {"cpu", "central processing unit"}:
                assert "executes instructions" in item["sentence_a"].lower() or "executes instructions" in item["sentence_b"].lower()
                results.append(
                    {"id": item["id"], "reason": "Abbreviation and full form.", "same_concept": True}
                )
            else:
                results.append(
                    {"id": item["id"], "reason": "Related but distinct.", "same_concept": False}
                )
        return json.dumps(results)

    bi_scorer = _DummyEmbeddingScorer(
        {
            "CPU": [1.0, 0.0, 0.0],
            "Central processing unit": [0.99, 0.14, 0.0],
            "GPU": [0.95, 0.31, 0.0],
            "Banana": [0.0, 0.0, 1.0],
        }
    )
    ce_verifier = CallablePairScorer(
        lambda a, b: 0.90 if {"gpu", "banana"}.isdisjoint({a.lower(), b.lower()}) or {a.lower(), b.lower()} <= {"cpu", "central processing unit", "gpu"} else 0.05
    )
    judge = LLMMergeJudge(CallableLLMClient(fake_judge), batch_size=10, inter_batch_sleep=0.0)
    merger = EntityMerger(
        bi_scorer,
        threshold=0.55,
        verifier=ce_verifier,
        verifier_threshold=0.20,
        judge=judge,
    )

    jarvis = Jarvis(entity_merger=merger)
    assert jarvis.auto_merge is False

    jarvis.ingest_triples(
        [
            Triple("CPU", "is", "chip", source_text="A CPU executes instructions quickly."),
            Triple(
                "Central processing unit",
                "executes",
                "program",
                source_text="The central processing unit executes instructions.",
            ),
            Triple("GPU", "renders", "graphics", source_text="A GPU accelerates parallel rendering."),
            Triple("Banana", "is", "fruit", source_text="A banana is a yellow fruit."),
        ]
    )

    total_pairs, s1_count, candidates = jarvis.filter_merge_candidates()
    assert total_pairs == 8 * 7 // 2
    assert s1_count >= 2
    assert len(candidates) >= 2
    assert len(calls) == 0  # Filter + estimate must make ZERO judge calls

    estimate = jarvis.estimate_merge_judge_cost(
        candidates, total_node_pairs=total_pairs, stage1_survivors=s1_count
    )
    assert estimate.stage2_survivors == len(candidates)
    assert estimate.estimated_http_calls == 1
    assert estimate.exact_prompt_chars > 0
    assert len(calls) == 0

    # Dry-run judge keeps graph completely untouched
    result = jarvis.propose_merges_detailed(judge_cache_path=None)
    assert len(calls) == 1
    assert calls[0][1] == FROZEN_MERGE_JUDGE_SYSTEM_PROMPT
    assert len(result.accepted_proposals) == 1
    prop = result.accepted_proposals[0]
    assert {prop.source_id, prop.target_id} == {"cpu", "central processing unit"}
    assert prop.judge_verdict is True
    assert prop.judge_reason == "Abbreviation and full form."
    assert "cpu" in jarvis.graph.nodes
    assert "central processing unit" in jarvis.graph.nodes
    assert jarvis.graph.merge_history == []

    # Apply approved only, then reverse
    records = jarvis.apply_approved_merges(result.accepted_proposals)
    assert len(records) == 1
    assert len(jarvis.graph.merge_history) == 1
    assert records[0].reason.startswith("design_b_judge:")
    jarvis.unmerge(records[0].merge_id)
    assert "cpu" in jarvis.graph.nodes
    assert "central processing unit" in jarvis.graph.nodes


def test_stage1_end_to_end_copy_preflight_judge_selective_apply_and_unmerge(
    tmp_path: Path,
) -> None:
    src_db = tmp_path / "source.db"
    work_db = tmp_path / "work_copy.db"
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "Art.txt").write_text(
        "NN stands for neural network. A neural network learns weights. "
        "Routing protocol selects paths.",
        encoding="utf-8",
    )

    kg = KnowledgeGraph(GraphConfig())
    kg.add_triple(Triple("NN", "learns", "weights", source_text="Art.txt::chunk_0"))
    kg.add_triple(Triple("neural network", "approximates", "functions", source_text="Art.txt::chunk_0"))
    kg.add_triple(Triple("protocol", "defines", "rules", source_text="Art.txt::chunk_0"))
    kg.add_triple(Triple("routing protocol", "selects", "paths", source_text="Art.txt::chunk_0"))
    kg.save(src_db)

    bi_scorer = _DummyEmbeddingScorer(
        {
            "NN": [1.0, 0.0, 0.0],
            "neural network": [0.99, 0.14, 0.0],
            "protocol": [0.0, 1.0, 0.0],
            "routing protocol": [0.0, 0.99, 0.14],
        }
    )
    ce_scorer = CallablePairScorer(
        lambda a, b: 0.95
        if {a.lower(), b.lower()} in ({"nn", "neural network"}, {"protocol", "routing protocol"})
        else 0.05
    )

    llm_calls = 0

    def fake_judge(prompt: str, _sys: str = "") -> str:
        nonlocal llm_calls
        llm_calls += 1
        items = json.loads(prompt.split("\n\n", 1)[1])
        out = []
        for it in items:
            pair = {it["term_a"].lower(), it["term_b"].lower()}
            if pair == {"nn", "neural network"}:
                out.append({"id": it["id"], "reason": "Abbreviation equivalent.", "same_concept": True})
            else:
                out.append({"id": it["id"], "reason": "Narrower subtype.", "same_concept": False})
        return json.dumps(out)

    merger_preflight = EntityMerger(
        bi_scorer,
        threshold=0.55,
        verifier=ce_scorer,
        verifier_threshold=0.20,
        judge=LLMMergeJudge(CallableLLMClient(fake_judge), batch_size=10, inter_batch_sleep=0.0),
    )

    candidates_cache = tmp_path / "candidates.json"
    preflight_report_path = tmp_path / "preflight_report.json"
    preflight = run_stage1_preflight(
        source_db=src_db,
        work_db=work_db,
        corpus_dir=corpus_dir,
        candidates_cache_path=candidates_cache,
        preflight_report_path=preflight_report_path,
        merger=merger_preflight,
    )
    assert llm_calls == 0
    assert preflight["candidate_funnel"]["stage2_survivors_ge_0_20"] == 2
    assert preflight["api_cost_estimate_before_calls"]["estimated_http_calls"] == 1

    # Inject clean judge + run Stage 1 dry-run
    judge_cache = tmp_path / "judge_cache.json"
    proposals_cache = tmp_path / "proposals_cache.json"
    proposals_report_path = tmp_path / "proposals_report.json"
    dry_report = run_stage1_judge_dry_run(
        work_db=work_db,
        corpus_dir=corpus_dir,
        candidates_cache_path=candidates_cache,
        judge_cache_path=judge_cache,
        proposals_cache_path=proposals_cache,
        proposals_report_path=proposals_report_path,
        review_csv_path=tmp_path / "review1.csv",
        merger=merger_preflight,
        balance_fn=lambda: {"credits_inr": 50.0, "key_usage_inr": 0.0, "key_limit_inr": 50.0},
    )
    assert llm_calls == 1
    assert dry_report["summary"]["proposed_merges_count"] == 1
    assert dry_report["summary"]["rejected_by_judge_count"] == 1
    assert dry_report["proposed_merges"][0]["judge_reason"] == "Abbreviation equivalent."

    # Verify original DB and work DB copy were NOT mutated yet
    assert len(KnowledgeGraph.load(work_db).nodes) == 8
    assert len(KnowledgeGraph.load(src_db).nodes) == 8

    # Selective apply index 0 and verify persistence + reversibility
    applied_report_path = tmp_path / "applied_report.json"
    applied = apply_approved_stage1_merges(
        "0",
        work_db=work_db,
        proposals_cache_path=proposals_cache,
        proposals_report_path=proposals_report_path,
        applied_report_path=applied_report_path,
    )
    assert applied["applied_count"] == 1
    assert applied["graph_after"]["node_count"] == 7
    assert applied["applied_merges"][0]["persisted_active_in_sqlite"] is True
    assert len(KnowledgeGraph.load(src_db).nodes) == 8  # Original stays completely untouched

    reverted = unmerge_stage1("all", work_db=work_db)
    assert len(reverted) == 1
    assert len(KnowledgeGraph.load(work_db).nodes) == 8


def test_max_batches_checkpoint_resumes_without_double_paying_and_enforces_spend_cap(
    tmp_path: Path,
) -> None:
    src_db = tmp_path / "src.db"
    work_db = tmp_path / "work.db"
    kg = KnowledgeGraph(GraphConfig())
    kg.add_triple(Triple("NN", "is", "model", source_text="NN is a model."))
    kg.add_triple(Triple("neural network", "is", "model", source_text="A neural network is a model."))
    kg.add_triple(Triple("CPU", "is", "chip", source_text="A CPU is a chip."))
    kg.add_triple(
        Triple("central processing unit", "is", "chip", source_text="Central processing unit is a chip.")
    )
    kg.save(src_db)
    prepare_work_db_copy(src_db, work_db)

    bi_scorer = _DummyEmbeddingScorer(
        {
            "NN": [1.0, 0.0, 0.0],
            "neural network": [0.99, 0.14, 0.0],
            "CPU": [0.0, 1.0, 0.0],
            "central processing unit": [0.0, 0.99, 0.14],
        }
    )
    ce_scorer = CallablePairScorer(
        lambda a, b: 0.95
        if {a.lower(), b.lower()} in ({"nn", "neural network"}, {"cpu", "central processing unit"})
        else 0.05
    )

    queried_pairs: list[tuple[str, str]] = []

    def fake_judge(prompt: str, _sys: str = "") -> str:
        items = json.loads(prompt.split("\n\n", 1)[1])
        out = []
        for it in items:
            queried_pairs.append((it["term_a"].lower(), it["term_b"].lower()))
            out.append({"id": it["id"], "reason": "Equiv.", "same_concept": True})
        return json.dumps(out)

    judge_cache = tmp_path / "judge_cache.json"
    candidates_cache = tmp_path / "candidates.json"
    proposals_cache = tmp_path / "proposals_cache.json"
    proposals_report = tmp_path / "proposals_report.json"

    merger = EntityMerger(
        bi_scorer,
        threshold=0.55,
        verifier=ce_scorer,
        verifier_threshold=0.50,
        judge=LLMMergeJudge(CallableLLMClient(fake_judge), batch_size=1, inter_batch_sleep=0.0),
    )

    balances = iter(
        [
            {"credits_inr": 47.0, "key_usage_inr": 3.0, "key_limit_inr": 50.0},
            {"credits_inr": 47.0, "key_usage_inr": 3.0, "key_limit_inr": 50.0},
            {"credits_inr": 46.9, "key_usage_inr": 3.1, "key_limit_inr": 50.0},
        ]
    )
    r1 = run_stage1_judge_dry_run(
        work_db=work_db,
        candidates_cache_path=candidates_cache,
        judge_cache_path=judge_cache,
        proposals_cache_path=proposals_cache,
        proposals_report_path=proposals_report,
        review_csv_path=tmp_path / "review2.csv",
        stage2_threshold=0.50,
        judge_batch_size=1,
        max_batches=1,
        max_total_spend_inr=50.0,
        merger=merger,
        balance_fn=lambda: next(balances),
    )
    assert len(queried_pairs) == 1
    assert r1["usage"]["batches_run"] == 1
    assert r1["usage"]["stopped_reason"] == "max_batches_reached"
    assert r1["summary"]["candidates_judged_so_far"] == 1
    assert r1["summary"]["candidates_remaining"] == 1
    assert r1["billing"]["actual_run_cost_inr"] == pytest.approx(0.1)

    # Second run resumes from cache without re-querying pair 1, then stops when spend reaches ₹50 cap
    r2 = run_stage1_judge_dry_run(
        work_db=work_db,
        candidates_cache_path=candidates_cache,
        judge_cache_path=judge_cache,
        proposals_cache_path=proposals_cache,
        proposals_report_path=proposals_report,
        review_csv_path=tmp_path / "review2.csv",
        stage2_threshold=0.50,
        judge_batch_size=1,
        max_batches=5,
        max_total_spend_inr=50.0,
        merger=merger,
        balance_fn=lambda: {"credits_inr": 0.0, "key_usage_inr": 50.0, "key_limit_inr": 50.0},
    )
    assert len(queried_pairs) == 1  # Zero extra paid API calls made once spend cap hit!
    assert r2["usage"]["stopped_reason"] == "spend_cap_reached"

    # With budget available, only the 2nd pair is queried (never paying twice for the 1st!)
    r3 = run_stage1_judge_dry_run(
        work_db=work_db,
        candidates_cache_path=candidates_cache,
        judge_cache_path=judge_cache,
        proposals_cache_path=proposals_cache,
        proposals_report_path=proposals_report,
        review_csv_path=tmp_path / "review2.csv",
        stage2_threshold=0.50,
        judge_batch_size=1,
        max_batches=5,
        max_total_spend_inr=50.0,
        merger=merger,
        balance_fn=lambda: {"credits_inr": 40.0, "key_usage_inr": 10.0, "key_limit_inr": 50.0},
    )
    assert len(queried_pairs) == 2
    assert r3["usage"]["candidates_cached"] == 1
    assert r3["usage"]["candidates_queried"] == 1
    assert r3["usage"]["stopped_reason"] == "completed"


def test_review_csv_orders_lowest_confidence_first_and_applies_marks(tmp_path: Path) -> None:
    review_csv = tmp_path / "review.csv"
    props = [
        MergeProposal(
            source_id="a1",
            target_id="b1",
            source_label="High A",
            target_label="High B",
            score=0.99,
            stage1_score=0.95,
            stage2_score=0.99,
            judge_verdict=True,
            judge_reason="Exact match.",
        ),
        MergeProposal(
            source_id="a2",
            target_id="b2",
            source_label="Low A",
            target_label="Low B",
            score=0.66,
            stage1_score=0.60,
            stage2_score=0.66,
            would_drop_self_loops=[("a2", "rel", "b2")],
            judge_verdict=True,
            judge_reason="Likely equivalent.",
        ),
    ]
    export_review_csv(props, {"a1": "S1", "b1": "S2", "a2": "S3", "b2": "S4"}, review_csv_path=review_csv)
    with review_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert [r["index"] for r in rows] == ["1", "0"]
    assert rows[0]["decision"] == ""
    assert "self_loops(1)" in rows[0]["doubt_flags"]
    assert "low_ce" in rows[0]["doubt_flags"]

    # Mark row '0' approve and row '1' reject; apply onto a matching DB copy
    work_db = tmp_path / "apply_csv.db"
    kg = KnowledgeGraph()
    kg.add_triple(Triple("High A", "rel", "X"))
    kg.add_triple(Triple("High B", "rel2", "Y"))
    kg.add_triple(Triple("Low A", "rel", "Low B"))
    kg.save(work_db)

    proposals_cache = tmp_path / "props.json"
    proposals_cache.write_text(
        json.dumps(
            {
                "accepted_proposals": [
                    {
                        "index": 0,
                        "source_id": "high a",
                        "target_id": "high b",
                        "source_label": "High A",
                        "target_label": "High B",
                        "score": 0.99,
                        "stage1_score": 0.95,
                        "stage2_score": 0.99,
                        "judge_verdict": True,
                        "judge_reason": "Exact match.",
                    },
                    {
                        "index": 1,
                        "source_id": "low a",
                        "target_id": "low b",
                        "source_label": "Low A",
                        "target_label": "Low B",
                        "score": 0.66,
                        "stage1_score": 0.60,
                        "stage2_score": 0.66,
                        "judge_verdict": True,
                        "judge_reason": "Likely equivalent.",
                    },
                ]
            }
        ),
        encoding="utf-8",
    )
    rows[0]["decision"] = "reject"
    rows[1]["decision"] = "approve"
    with review_csv.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    backup_db = tmp_path / "apply_csv.backup.db"
    applied = apply_approved_review_csv(
        review_csv,
        work_db=work_db,
        backup_db=backup_db,
        proposals_cache_path=proposals_cache,
        applied_report_path=tmp_path / "applied_csv.json",
        review_provenance="AI assistant (Claude), not hand-reviewed",
        verify_unmerge=True,
    )
    assert backup_db.is_file()
    assert applied["applied_count"] == 1
    assert applied["review_provenance"] == "AI assistant (Claude), not hand-reviewed"
    assert applied["unmerge_verification"]["verified"] is True
    assert applied["unmerge_verification"]["restored_node_count"] == 6
    reloaded = KnowledgeGraph.load(work_db)
    assert "high b" in reloaded.nodes
    assert "high a" not in reloaded.nodes
    assert "low a" in reloaded.nodes and "low b" in reloaded.nodes
    assert len(KnowledgeGraph.load(backup_db).nodes) == 6


def test_http_402_mid_run_preserves_completed_batches_cleanly(tmp_path: Path) -> None:
    calls = 0

    def failing_on_second_call(prompt: str, _sys: str = "") -> str:
        nonlocal calls
        calls += 1
        if calls >= 2:
            raise LLMError("Insufficient balance / budget reached", status_code=402)
        items = json.loads(prompt.split("\n\n", 1)[1])
        return json.dumps([{"id": it["id"], "reason": "ok", "same_concept": True} for it in items])

    judge = LLMMergeJudge(CallableLLMClient(failing_on_second_call), batch_size=1, inter_batch_sleep=0.0)
    cands = [
        MergeProposal("a1", "b1", "A1", "B1", 0.9),
        MergeProposal("a2", "b2", "A2", "B2", 0.8),
    ]
    decisions, usage = judge.adjudicate(cands, {}, cache_path=tmp_path / "c.json")
    assert len(decisions) == 1
    assert usage["stopped_reason"] == "spend_cap_reached"
    assert usage["candidates_judged"] == 1
    assert usage["candidates_remaining"] == 1


def test_parse_index_selection_and_copy_guard(tmp_path: Path) -> None:
    assert parse_index_selection("all", 3) == [0, 1, 2]
    assert parse_index_selection("0, 2-4, 2", 6) == [0, 2, 3, 4]
    assert parse_index_selection("none", 5) == []
    with pytest.raises(IndexError):
        parse_index_selection("5", 5)

    same = tmp_path / "same.db"
    same.write_bytes(b"db")
    with pytest.raises(ValueError, match="differ from source_db"):
        prepare_work_db_copy(same, same)
