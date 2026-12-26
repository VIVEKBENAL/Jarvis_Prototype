"""Unit tests for Stage 3 RAG benchmark framework (freeze, isolation, caching, budget, blind G2)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

from jarvis.graph import KnowledgeGraph
from jarvis.llm import LLMResponse
from jarvis.models import Triple
from jarvis.query import BFSQueryConfig
from jarvis.reasoning import ReasoningEngine
from jarvis.storage import SQLiteStorage
from scripts.stage3_benchmark import (
    AI_VERDICT_PROVENANCE,
    SYSTEM_ORDER,
    HybridVectorJarvisRetriever,
    TextChunk,
    WhitespaceTokenCounter,
    JarvisGraphRetriever,
    PlainVectorRetriever,
    build_blind_grading_batches,
    build_corpus_chunks,
    exact_mcnemar_test,
    freeze_benchmark,
    generate_split_report,
    parse_blind_grade_response,
    prepare_stage3_db_copies,
    run_answering,
    run_blind_grading,
    tune_hybrid_split_on_dev,
    wilson_interval,
)


class _FakeEmbedder:
    """Deterministic keyword-hash embedder for unit tests (0 HF downloads)."""

    VOCAB = ("cpu", "mmu", "stack", "lifo", "paging", "sorting", "tree", "compiler", "graph")

    def encode(self, texts):
        vecs = []
        for t in texts:
            low = t.lower()
            v = [1.0 if kw in low else 0.05 for kw in self.VOCAB]
            norm = sum(x * x for x in v) ** 0.5 or 1.0
            vecs.append([x / norm for x in v])
        return vecs


class _FakeLLMClient:
    """Records every prompt/system_prompt seen so tests verify zero cross-question leakage."""

    def __init__(self, responder):
        self.model = "deepseek/deepseek-v4.1-flash"
        self.calls: list[dict[str, str]] = []
        self._responder = responder

    def complete_with_metadata(self, prompt: str, system_prompt: str = "", **kwargs) -> LLMResponse:
        idx = len(self.calls)
        self.calls.append({"prompt": prompt, "system_prompt": system_prompt})
        content = self._responder(idx, prompt, system_prompt)
        return LLMResponse(
            content=content,
            finish_reason="stop",
            prompt_tokens=max(10, len(prompt.split()) + len(system_prompt.split())),
            completion_tokens=max(2, len(content.split())),
        )


def _write_sample_answered_csv(path: Path) -> None:
    rows = [
        {
            "id": "q001",
            "split": "dev",
            "type": "single_fact",
            "article": "CPU.txt",
            "article_2": "",
            "question": "Which unit translates logical addresses using MMU paging?",
            "answer": "MMU",
            "quote": "The MMU translates logical addresses and provides paging.",
            "quote_2": "",
            "verdict": "keep",
        },
        {
            "id": "q002",
            "split": "dev",
            "type": "multi_hop",
            "article": "Stack.txt",
            "article_2": "Stack.txt",
            "question": "Which ordering principle does a LIFO stack follow?",
            "answer": "LIFO",
            "quote": "A stack is a linear data structure.",
            "quote_2": "Primary operations follow Last In, First Out (LIFO).",
            "verdict": "fix",
        },
        {
            "id": "q003",
            "split": "dev",
            "type": "unanswerable",
            "article": "CPU.txt",
            "article_2": "",
            "question": "What color was the first ENIAC chassis?",
            "answer": "Unanswerable",
            "quote": "UNANSWERABLE",
            "quote_2": "",
            "verdict": "keep",
        },
        {
            "id": "q004",
            "split": "test",
            "type": "multi_hop",
            "article": "CPU.txt",
            "article_2": "CPU.txt",
            "question": "Dropped multi-hop row?",
            "answer": "C",
            "quote": "q1",
            "quote_2": "q2",
            "verdict": "drop",
        },
        {
            "id": "q005",
            "split": "test",
            "type": "single_fact",
            "article": "CPU.txt",
            "article_2": "",
            "question": "What performs arithmetic operations?",
            "answer": "ALU",
            "quote": "The ALU performs arithmetic operations.",
            "quote_2": "",
            "verdict": "keep",
        },
    ]
    fields = list(rows[0].keys())
    with path.open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def _build_tiny_db(path: Path, *, with_reasoning: bool = False) -> None:
    g = KnowledgeGraph()
    triples = [
        Triple("MMU", "provides", "paging", 0.95, "The MMU provides paging."),
        Triple("MMU", "translates", "logical address", 0.95, "MMU translates logical address."),
        Triple("stack", "is_a", "data structure", 0.95, "Stack is a data structure."),
        Triple("data structure", "has", "LIFO", 0.92, "Has LIFO."),
        Triple("ALU", "performs", "arithmetic", 0.95, "ALU performs arithmetic."),
    ]
    for t in triples:
        g.add_triple(t)
    storage = SQLiteStorage(path)
    storage.save(g)
    if with_reasoning:
        eng = ReasoningEngine(g)
        eng.run()
        storage.save(g)


def _setup_workspace(tmp_path: Path):
    src_csv = tmp_path / "answered.csv"
    frozen_csv = tmp_path / "frozen.csv"
    manifest = tmp_path / "manifest.json"
    _write_sample_answered_csv(src_csv)

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    (corpus_dir / "CPU.txt").write_text(
        "MMU\n\nThe MMU translates logical addresses and handles paging.\n\nThe ALU performs arithmetic.",
        encoding="utf-8",
    )
    (corpus_dir / "Stack.txt").write_text(
        "A stack is a linear data structure. Primary operations follow LIFO.",
        encoding="utf-8",
    )

    db_b = tmp_path / "orig_b.db"
    db_c = tmp_path / "orig_c.db"
    db_d = tmp_path / "orig_d.db"
    _build_tiny_db(db_b, with_reasoning=False)
    _build_tiny_db(db_c, with_reasoning=False)
    _build_tiny_db(db_d, with_reasoning=True)
    source_dbs = {
        "b_jarvis_no_merges": db_b,
        "c_jarvis_merges": db_c,
        "d_jarvis_merges_reasoning": db_d,
    }
    return src_csv, frozen_csv, manifest, corpus_dir, source_dbs


def test_freeze_benchmark_excludes_drop_and_records_provenance(tmp_path: Path) -> None:
    src_csv, frozen_csv, manifest_path, _, source_dbs = _setup_workspace(tmp_path)
    manifest = freeze_benchmark(src_csv, frozen_csv, manifest_path, source_dbs=source_dbs)

    assert manifest["provenance_note"] == AI_VERDICT_PROVENANCE
    assert manifest["dropped_ids"] == ["q004"]
    assert manifest["frozen_row_count"] == 4
    assert manifest["splits"]["dev"]["total"] == 3
    assert manifest["splits"]["test"]["total"] == 1

    with frozen_csv.open("r", encoding="utf-8", newline="") as fh:
        ids = [r["id"] for r in csv.DictReader(fh)]
    assert ids == ["q001", "q002", "q003", "q005"]


def test_db_copies_isolated_no_reinforce_and_equal_token_limit(tmp_path: Path) -> None:
    _, _, _, corpus_dir, source_dbs = _setup_workspace(tmp_path)
    work_paths, orig_hashes = prepare_stage3_db_copies(work_dir=tmp_path / "work", source_dbs=source_dbs)

    counter = WhitespaceTokenCounter()
    budget = 25

    articles = {p.name: p.read_text(encoding="utf-8") for p in corpus_dir.glob("*.txt")}
    chunks = build_corpus_chunks(articles, strategy="para_max120w")
    vec = PlainVectorRetriever(chunks, _FakeEmbedder(), counter, max_context_tokens=budget)
    ret_vec = vec.retrieve("Which unit handles MMU paging?")
    assert 0 < ret_vec.context_tokens <= budget

    cfg = BFSQueryConfig(max_depth=3, max_nodes=20, max_edges=20, reinforce_on_query=False, use_reasoning=True)
    jr = JarvisGraphRetriever(
        "d_jarvis_merges_reasoning",
        work_paths["d_jarvis_merges_reasoning"],
        cfg,
        counter,
        max_context_tokens=budget,
        derived_reserve_ratio=0.4,
    )
    before_weights = {k: e.weight for k, e in jr.graph.edges.items()}
    ret_d = jr.retrieve("stack LIFO")
    after_weights = {k: e.weight for k, e in jr.graph.edges.items()}

    assert ret_d.context_tokens <= budget
    assert before_weights == after_weights  # reinforce=False left weights identical
    # Derived fact (stack supports LIFO) should be retained cleanly inside budget.
    assert "derived:" in ret_d.context

    # Confirm originals remained untouched bit-for-bit.
    from scripts.stage3_benchmark import sha256_file

    for name, path in source_dbs.items():
        assert sha256_file(path) == orig_hashes[name]

    # Exercise hub_balanced mode with derived reasoning facts too.
    jr_bal = JarvisGraphRetriever(
        "d_jarvis_merges_reasoning",
        work_paths["d_jarvis_merges_reasoning"],
        cfg,
        counter,
        max_context_tokens=budget,
        derived_reserve_ratio=0.4,
        bfs_mode="hub_balanced",
    )
    ret_bal = jr_bal.retrieve("stack and LIFO")
    assert 0 < ret_bal.context_tokens <= budget
    assert ret_bal.metadata["bfs_mode"] == "hub_balanced"
    assert "lifo" in ret_bal.context.lower()


def test_answering_resume_spend_cap_and_zero_leakage(tmp_path: Path) -> None:
    src_csv, frozen_csv, manifest_path, corpus_dir, source_dbs = _setup_workspace(tmp_path)
    freeze_benchmark(src_csv, frozen_csv, manifest_path, source_dbs=source_dbs)
    tuning_path = tmp_path / "tuning.json"
    tuning_path.write_text(
        json.dumps(
            {
                "frozen_config": {
                    "max_context_tokens": 30,
                    "vector_model": "fake",
                    "vector_chunk_strategy": "para_max120w",
                    "bfs_profile_name": "test",
                    "max_depth": 3,
                    "max_nodes": 20,
                    "max_edges": 20,
                    "max_seeds": 5,
                    "min_activation": 0.01,
                    "hop_decay": 0.6,
                    "derived_reserve_ratio": 0.25,
                }
            }
        ),
        encoding="utf-8",
    )

    counter = WhitespaceTokenCounter()
    work_paths, _ = prepare_stage3_db_copies(work_dir=tmp_path / "work", source_dbs=source_dbs)
    articles = {p.name: p.read_text(encoding="utf-8") for p in corpus_dir.glob("*.txt")}
    chunks = build_corpus_chunks(articles, strategy="para_max120w")
    cfg_no = BFSQueryConfig(max_depth=3, reinforce_on_query=False, use_reasoning=False)
    cfg_yes = BFSQueryConfig(max_depth=3, reinforce_on_query=False, use_reasoning=True)
    vec_ret = PlainVectorRetriever(chunks, _FakeEmbedder(), counter, max_context_tokens=30)
    d_ret = JarvisGraphRetriever("d_jarvis_merges_reasoning", work_paths["d_jarvis_merges_reasoning"], cfg_yes, counter, max_context_tokens=30, derived_reserve_ratio=0.25)
    retrievers = {
        "a_vector_search": vec_ret,
        "b_jarvis_no_merges": JarvisGraphRetriever("b_jarvis_no_merges", work_paths["b_jarvis_no_merges"], cfg_no, counter, max_context_tokens=30, derived_reserve_ratio=0.0),
        "c_jarvis_merges": JarvisGraphRetriever("c_jarvis_merges", work_paths["c_jarvis_merges"], cfg_no, counter, max_context_tokens=30, derived_reserve_ratio=0.0),
        "d_jarvis_merges_reasoning": d_ret,
        "e_hybrid_vector_jarvis": HybridVectorJarvisRetriever(vec_ret, d_ret, counter, max_context_tokens=30, vector_fraction=0.5),
    }

    cache_path = tmp_path / "answers_cache.json"
    ledger_path = tmp_path / "ledger.json"

    spend_state = {"usage": 10.0}

    def fake_balance(*, include_credits: bool = True, **kwargs):
        return {
            "credits_inr": 90.0,
            "key_usage_inr": spend_state["usage"],
            "key_limit_inr": 100.0,
        }

    client1 = _FakeLLMClient(
        lambda idx, p, s: (spend_state.__setitem__("usage", spend_state["usage"] + 0.15) or "MMU")
        if "MMU" in p
        else (spend_state.__setitem__("usage", spend_state["usage"] + 0.15) or "Unanswerable")
    )

    # First run: max_calls=6 across dev (question-major covers q001 x 5 + q002 x 1).
    res1 = run_answering(
        split="dev",
        frozen_csv=frozen_csv,
        tuning_report_path=tuning_path,
        answers_cache_path=cache_path,
        ledger_path=ledger_path,
        max_calls=6,
        max_spend_inr=45.0,
        client_factory=lambda: client1,
        balance_fetcher=fake_balance,
        retrievers_override=retrievers,
        token_counter=counter,
    )
    assert res1["calls_made_this_run"] == 6
    assert res1["split_cached_count"] == 6
    # Verify q001 prompt never saw q002 or q003 text (zero leakage).
    assert "chassis" not in client1.calls[0]["prompt"].lower()
    assert "chassis" not in client1.calls[0]["system_prompt"].lower()

    # Second run: resume with tight cap so it hits budget cap before finishing all remaining 9 calls.
    client2 = _FakeLLMClient(
        lambda idx, p, s: (spend_state.__setitem__("usage", spend_state["usage"] + 0.50) or "LIFO")
    )
    res2 = run_answering(
        split="dev",
        frozen_csv=frozen_csv,
        tuning_report_path=tuning_path,
        answers_cache_path=cache_path,
        ledger_path=ledger_path,
        max_calls=None,
        max_spend_inr=1.40,  # 0.90 already spent; allows 1 call (+0.50 = 1.40), then stops!
        client_factory=lambda: client2,
        balance_fetcher=fake_balance,
        retrievers_override=retrievers,
        token_counter=counter,
    )
    assert res2["calls_made_this_run"] == 1
    assert "spend cap" in (res2["stopped_reason"] or "").lower()


def test_blind_g2_grading_strips_system_names_and_builds_report(tmp_path: Path) -> None:
    src_csv, frozen_csv, manifest_path, _, source_dbs = _setup_workspace(tmp_path)
    freeze_benchmark(src_csv, frozen_csv, manifest_path, source_dbs=source_dbs)

    cache_path = tmp_path / "answers.json"
    grades_path = tmp_path / "grades.json"
    ledger_path = tmp_path / "ledger.json"

    fake_answers = {}
    for qid, qtype, ans in (
        ("q001", "single_fact", "MMU"),
        ("q002", "multi_hop", "LIFO"),
        ("q003", "unanswerable", "Unanswerable"),
    ):
        for sys_name in SYSTEM_ORDER:
            k = f"dev:{sys_name}:{qid}"
            pred = ans if sys_name != "0_no_retrieval" else "Wrong guess"
            fake_answers[k] = {
                "cache_key": k,
                "split": "dev",
                "system": sys_name,
                "qid": qid,
                "question_type": qtype,
                "context_tokens": 0 if sys_name == "0_no_retrieval" else 20,
                "retrieval_hit": {
                    "applicable": qtype != "unanswerable",
                    "answer_hit": sys_name != "0_no_retrieval" if qtype != "unanswerable" else None,
                    "two_hop_hit": sys_name != "0_no_retrieval" if qtype == "multi_hop" else None,
                },
                "answer": pred,
                "prompt_tokens": 40,
                "completion_tokens": 3,
                "latency_s": 0.25,
            }
    cache_path.write_text(json.dumps(fake_answers), encoding="utf-8")

    # Verify batches leak NO system names and NO retrieved context marker strings.
    from scripts.stage3_benchmark import load_frozen_questions

    dev_qs = load_frozen_questions(frozen_csv, split="dev")
    batches, blind_map = build_blind_grading_batches(
        split="dev",
        questions=dev_qs,
        cache=fake_answers,
        existing_grades={},
        batch_size=10,
        seed=42,
    )
    payload_text = json.dumps(batches)
    for sys_name in SYSTEM_ORDER:
        assert sys_name not in payload_text
    assert "--[" not in payload_text
    assert len(blind_map) == 3 * len(SYSTEM_ORDER)

    # Run blind grading via mocked judge.
    def grade_responder(idx, prompt, sys_prompt):
        items = json.loads(prompt)
        out = []
        for it in items:
            ma = it["model_answer"]
            ref = it["reference_answer"]
            if it["question_type"] == "unanswerable":
                ok = "unanswerable" in ma.lower()
                lbl = "correct" if ok else "hallucinated_answerable"
            else:
                ok = ma == ref
                lbl = "correct" if ok else "wrong_answer"
            out.append({"id": it["id"], "correct": ok, "label": lbl, "reason": "checked"})
        return json.dumps(out)

    client = _FakeLLMClient(grade_responder)
    grade_summary = run_blind_grading(
        split="dev",
        frozen_csv=frozen_csv,
        answers_cache_path=cache_path,
        grades_cache_path=grades_path,
        ledger_path=ledger_path,
        batch_size=10,
        client_factory=lambda: client,
        balance_fetcher=lambda **kw: {"credits_inr": 50.0, "key_usage_inr": 10.0, "key_limit_inr": 100.0},
    )
    assert grade_summary["items_graded"] == 3 * len(SYSTEM_ORDER)
    assert grade_summary["batches_run"] == 2

    report = generate_split_report(
        split="dev",
        frozen_csv=frozen_csv,
        answers_cache_path=cache_path,
        grades_cache_path=grades_path,
    )
    assert report["systems"]["a_vector_search"]["overall_accuracy"] == 1.0
    assert report["systems"]["e_hybrid_vector_jarvis"]["overall_accuracy"] == 1.0
    assert report["systems"]["0_no_retrieval"]["overall_accuracy"] == 0.0
    assert report["paired_vs_vector_search"]["0_no_retrieval"]["baseline_only"] == 3
    assert report["paired_vs_vector_search"]["e_hybrid_vector_jarvis"]["discordant_pairs"] == 0
    lo, hi = wilson_interval(3, 3)
    assert 0.4 <= lo < hi <= 1.0


def test_hybrid_retriever_and_split_tuning(tmp_path: Path) -> None:
    src_csv, frozen_csv, manifest_path, corpus_dir, source_dbs = _setup_workspace(tmp_path)
    freeze_benchmark(src_csv, frozen_csv, manifest_path, source_dbs=source_dbs)
    tuning_path = tmp_path / "tuning.json"
    initial_frozen = {
        "max_context_tokens": 45,
        "vector_model": "fake",
        "vector_chunk_strategy": "para_max120w",
        "bfs_profile_name": "test",
        "max_depth": 3,
        "max_nodes": 20,
        "max_edges": 20,
        "max_seeds": 5,
        "min_activation": 0.01,
        "hop_decay": 0.6,
        "derived_reserve_ratio": 0.0,
        "bfs_mode": "hub_balanced",
    }
    tuning_path.write_text(json.dumps({"frozen_config": initial_frozen}), encoding="utf-8")

    hyb = tune_hybrid_split_on_dev(
        frozen_csv=frozen_csv,
        tuning_report_path=tuning_path,
        corpus_dir=corpus_dir,
        work_dir=tmp_path / "work",
        source_dbs=source_dbs,
        fractions=(0.3, 0.5, 0.7),
        token_counter=WhitespaceTokenCounter(),
        embedder=_FakeEmbedder(),
    )
    assert hyb["api_calls_used"] == 0
    assert len(hyb["split_trials"]) == 3
    assert hyb["chosen_vector_fraction"] in (0.3, 0.5, 0.7)

    updated = json.loads(tuning_path.read_text(encoding="utf-8"))
    for k, v in initial_frozen.items():
        assert updated["frozen_config"][k] == v  # No other retrieval parameters changed.
    assert updated["frozen_config"]["hybrid_vector_fraction"] == hyb["chosen_vector_fraction"]

    # Confirm HybridVectorJarvisRetriever combines both passages and facts under max_context_tokens.
    work_paths, _ = prepare_stage3_db_copies(work_dir=tmp_path / "work2", source_dbs=source_dbs)
    articles = {p.name: p.read_text(encoding="utf-8") for p in corpus_dir.glob("*.txt")}
    vec_ret = PlainVectorRetriever(
        build_corpus_chunks(articles, strategy="para_max120w"),
        _FakeEmbedder(),
        WhitespaceTokenCounter(),
        max_context_tokens=45,
    )
    d_ret = JarvisGraphRetriever(
        "d_jarvis_merges_reasoning",
        work_paths["d_jarvis_merges_reasoning"],
        BFSQueryConfig(max_depth=3, reinforce_on_query=False, use_reasoning=True),
        WhitespaceTokenCounter(),
        max_context_tokens=45,
        derived_reserve_ratio=0.0,
        bfs_mode="hub_balanced",
    )
    hr = HybridVectorJarvisRetriever(vec_ret, d_ret, WhitespaceTokenCounter(), max_context_tokens=45, vector_fraction=0.5)
    out = hr.retrieve("stack LIFO")
    assert 0 < out.context_tokens <= 45
    assert "[Passage" in out.context
    assert "--[" in out.context


def test_parse_blind_grade_response_rejects_missing_ids() -> None:
    raw = '```json\n[{"id": "g1", "correct": true, "label": "correct", "reason": "ok"}]\n```'
    parsed = parse_blind_grade_response(raw, ["g1"])
    assert parsed["g1"]["correct"] is True
    with pytest.raises(ValueError, match="omitted"):
        parse_blind_grade_response(raw, ["g1", "g2"])


def test_exact_mcnemar_paired_comparison() -> None:
    # 10 paired items: baseline wins 7 only, other wins 1 only -> discordant=8, two-sided p = 2*(1+8)/256 = 0.070312
    base = [True] * 8 + [False] * 2
    other = [True] * 1 + [False] * 7 + [True] * 1 + [False] * 1
    res = exact_mcnemar_test(base, other)
    assert res["n_paired"] == 10
    assert res["both_correct"] == 1
    assert res["baseline_only"] == 7
    assert res["other_only"] == 1
    assert res["both_wrong"] == 1
    assert res["discordant_pairs"] == 8
    assert res["exact_p_value"] == pytest.approx(18 / 256, abs=1e-6)
    assert res["significant_0_05"] is False

    # Zero discordant pairs -> p = 1.0 cleanly.
    identical = exact_mcnemar_test([True, False], [True, False])
    assert identical["exact_p_value"] == 1.0
    assert identical["discordant_pairs"] == 0
