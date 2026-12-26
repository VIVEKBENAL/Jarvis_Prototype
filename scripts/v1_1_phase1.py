"""JARVIS v1.1 Phase 1: Semantic retrieval dev tuning and component ablation (0 API calls).

Guarantees:
- Never modifies v1.0 results, databases, or tags. Works on an isolated copy of
  data/corpus_stage1_reasoning.db and verifies source SHA-256 unchanged.
- Never runs or reads the old v1.0 test split (dev questions only).
- Keeps tuning grid small and selects the simplest setting unless a candidate gains
  >= 2 additional answerable dev hits over the simplest setting.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import statistics
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.llm import LLMClient
from jarvis.merging import fetch_aicredits_balance
from jarvis.models import QueryFact, normalize_relation
from jarvis.query import BFSQueryConfig, BFSQueryEngine
from jarvis.semantic import LocalSentenceEmbedder, TextEmbedder
from jarvis.storage import SQLiteStorage
from scripts.stage3_benchmark import (
    CORPUS_DIR,
    DATA_DIR,
    DEFAULT_FROZEN_CSV,
    DEFAULT_TUNING_REPORT_PATH,
    RESULTS_DIR,
    LocalHFTokenCounter,
    RetrievalOutput,
    TokenCounter,
    _atomic_write_json,
    _load_spend_ledger,
    _read_json,
    _sync_cumulative_spend,
    compute_retrieval_hit_summary,
    exact_mcnemar_test,
    generate_split_report,
    load_frozen_questions,
    run_answering,
    run_blind_grading,
    sha256_file,
)

DEFAULT_SOURCE_DB = DATA_DIR / "corpus_stage1_reasoning.db"
DEFAULT_WORK_DB = DATA_DIR / "v1_1_work_d.db"
DEFAULT_EMB_CACHE_DIR = DATA_DIR / "v1_1_cache"
DEFAULT_REPORT_PATH = RESULTS_DIR / "v1_1_phase1_dev_report.json"

BASELINE_SYSTEM_NAME = "v1_0_hub_balanced_baseline"
ALL_THREE_SYSTEM_NAME = "seeds_plus_ranking_plus_sources"
DEFAULT_LLM_ANSWERS_CACHE = DATA_DIR / "v1_1_phase1_answers_cache.json"
DEFAULT_LLM_GRADES_CACHE = DATA_DIR / "v1_1_phase1_grades_cache.json"
DEFAULT_LLM_SPEND_LEDGER = DATA_DIR / "v1_1_phase1_spend_ledger.json"
DEFAULT_LLM_REPORT_PATH = RESULTS_DIR / "v1_1_phase1_dev_llm_report.json"
DEFAULT_V1_0_DEV_REPORT_PATH = RESULTS_DIR / "stage3_dev_report.json"
DEFAULT_V1_1_SPEND_CAP_INR = 30.0

MIN_IMPROVEMENT_QUESTIONS = 2


def _format_fact_only(fact: QueryFact) -> str:
    t = fact.triple
    prefix = "[NOT] " if t.negated else ""
    rel = normalize_relation(t.relation)
    if fact.status == "derived":
        rule = fact.rule or "inferred"
        return (
            f"- {prefix}{t.subject} --[{rel} (derived: {rule}, d={fact.depth}, "
            f"conf={fact.confidence:.2f})]--> {t.object}"
        )
    w = 0.0 if fact.weight is None else fact.weight
    return f"- {prefix}{t.subject} --[{rel} (w={w:.2f}, stored)]--> {t.object}"


def pack_query_facts_within_budget(
    facts: Sequence[QueryFact],
    token_counter: TokenCounter,
    *,
    max_context_tokens: int = 850,
    include_source_sentences: bool = False,
    source_format: str = "inline_dedup",
) -> tuple[str, int]:
    """Pack ranked QueryFacts (optionally with deduplicated source sentences) <= max_context_tokens."""
    if max_context_tokens <= 0 or not facts:
        return "", 0

    if not include_source_sentences:
        picked: list[str] = []
        running_tok = 0
        for f in facts:
            line = _format_fact_only(f)
            ltok = token_counter.count_tokens(line) + (1 if picked else 0)
            if picked and running_tok + ltok > max_context_tokens + 8:
                continue
            trial = "\n".join([*picked, line])
            exact = token_counter.count_tokens(trial)
            if exact <= max_context_tokens:
                picked.append(line)
                running_tok = exact
        if not picked:
            clipped = token_counter.truncate_to_tokens(_format_fact_only(facts[0]), max_context_tokens)
            return clipped, token_counter.count_tokens(clipped)
        ctx = "\n".join(picked)
        return ctx, token_counter.count_tokens(ctx)

    if source_format == "inline_dedup":
        picked = []
        seen_sents: set[str] = set()
        running_tok = 0
        for f in facts:
            base = _format_fact_only(f)
            sent = f.triple.source_text.strip()
            if sent and "::chunk_" not in sent and sent not in seen_sents:
                cand_with = f"{base} | Source: {sent}"
                ltok_with = token_counter.count_tokens(cand_with) + (1 if picked else 0)
                if not (picked and running_tok + ltok_with > max_context_tokens + 8):
                    exact = token_counter.count_tokens("\n".join([*picked, cand_with]))
                    if exact <= max_context_tokens:
                        picked.append(cand_with)
                        seen_sents.add(sent)
                        running_tok = exact
                        continue
            # Fall back to triple line alone if sentence is duplicate or would overflow remaining headroom.
            ltok_base = token_counter.count_tokens(base) + (1 if picked else 0)
            if picked and running_tok + ltok_base > max_context_tokens + 8:
                continue
            exact_base = token_counter.count_tokens("\n".join([*picked, base]))
            if exact_base <= max_context_tokens:
                picked.append(base)
                running_tok = exact_base

        if not picked:
            first_sent = facts[0].triple.source_text.strip()
            first_str = (
                f"{_format_fact_only(facts[0])} | Source: {first_sent}"
                if first_sent and "::chunk_" not in first_sent
                else _format_fact_only(facts[0])
            )
            clipped = token_counter.truncate_to_tokens(first_str, max_context_tokens)
            return clipped, token_counter.count_tokens(clipped)
        ctx = "\n".join(picked)
        return ctx, token_counter.count_tokens(ctx)

    if source_format == "reserve_sources":
        fact_budget = int(max_context_tokens * 0.60)
        picked_facts: list[str] = []
        used_sources: list[str] = []
        seen_sents = set()
        running_tok = 0
        for f in facts:
            line = _format_fact_only(f)
            ltok = token_counter.count_tokens(line) + (1 if picked_facts else 0)
            if picked_facts and running_tok + ltok > fact_budget + 8:
                continue
            exact = token_counter.count_tokens("\n".join([*picked_facts, line]))
            if exact <= fact_budget:
                picked_facts.append(line)
                running_tok = exact
                sent = f.triple.source_text.strip()
                if sent and "::chunk_" not in sent and sent not in seen_sents:
                    seen_sents.add(sent)
                    used_sources.append(sent)

        picked_sources: list[str] = []
        for s in used_sources:
            s_line = f"- Source: {s}"
            trial_lines = [*picked_facts, "Sources:", *picked_sources, s_line]
            exact = token_counter.count_tokens("\n".join(trial_lines))
            if exact <= max_context_tokens:
                picked_sources.append(s_line)

        if picked_sources:
            ctx = "\n".join([*picked_facts, "Sources:", *picked_sources])
        else:
            ctx = "\n".join(picked_facts)
        if not ctx:
            clipped = token_counter.truncate_to_tokens(_format_fact_only(facts[0]), max_context_tokens)
            return clipped, token_counter.count_tokens(clipped)
        return ctx, token_counter.count_tokens(ctx)

    raise ValueError(f"Unknown source_format: {source_format!r}")


class _Phase1BFSRetriever:
    """Adapter exposing Phase 1 BFSQueryEngine settings as a stateless Stage 3 retriever."""

    def __init__(
        self,
        system: str,
        engine: BFSQueryEngine,
        token_counter: TokenCounter,
        *,
        max_context_tokens: int = 850,
        use_semantic_seeds: bool = False,
        semantic_fact_ranking: bool = False,
        include_source_sentences: bool = False,
        semantic_seed_weight: float = 0.50,
        distance_penalty: float = 0.04,
        source_format: str = "inline_dedup",
    ) -> None:
        self.system = system
        self.engine = engine
        self.token_counter = token_counter
        self.max_context_tokens = max_context_tokens
        self.use_semantic_seeds = use_semantic_seeds
        self.semantic_fact_ranking = semantic_fact_ranking
        self.include_source_sentences = include_source_sentences
        self.semantic_seed_weight = semantic_seed_weight
        self.distance_penalty = distance_penalty
        self.source_format = source_format

    def retrieve(self, question: str) -> RetrievalOutput:
        res = self.engine.query(
            question,
            reinforce=False,
            use_reasoning=True,
            bfs_mode="hub_balanced",
            use_semantic_seeds=self.use_semantic_seeds,
            semantic_fact_ranking=self.semantic_fact_ranking,
            include_source_sentences=self.include_source_sentences,
            semantic_seed_weight=self.semantic_seed_weight,
            distance_penalty=self.distance_penalty,
        )
        ctx, ctok = pack_query_facts_within_budget(
            res.facts,
            self.token_counter,
            max_context_tokens=self.max_context_tokens,
            include_source_sentences=self.include_source_sentences,
            source_format=self.source_format,
        )
        stored_count = sum(1 for f in res.facts if f.status == "stored")
        derived_count = sum(1 for f in res.facts if f.status == "derived")
        return RetrievalOutput(
            system=self.system,
            context=ctx,
            context_tokens=ctok,
            metadata={
                "bfs_mode": "hub_balanced",
                "use_semantic_seeds": self.use_semantic_seeds,
                "semantic_fact_ranking": self.semantic_fact_ranking,
                "include_source_sentences": self.include_source_sentences,
                "semantic_seed_weight": self.semantic_seed_weight if self.use_semantic_seeds else None,
                "distance_penalty": self.distance_penalty if self.semantic_fact_ranking else None,
                "source_format": self.source_format if self.include_source_sentences else None,
                "seed_nodes": list(res.seed_nodes),
                "total_stored": stored_count,
                "total_derived": derived_count,
                "reasoning_used": bool(res.reasoning_used),
            },
        )


def _evaluate_setting(
    engine: BFSQueryEngine,
    dev_questions: Sequence[Any],
    token_counter: TokenCounter,
    *,
    label: str,
    complexity_rank: int,
    max_context_tokens: int = 850,
    use_semantic_seeds: bool = False,
    semantic_fact_ranking: bool = False,
    include_source_sentences: bool = False,
    semantic_seed_weight: float = 0.50,
    distance_penalty: float = 0.04,
    source_format: str = "inline_dedup",
) -> dict[str, Any]:
    retriever = _Phase1BFSRetriever(
        label,
        engine,
        token_counter,
        max_context_tokens=max_context_tokens,
        use_semantic_seeds=use_semantic_seeds,
        semantic_fact_ranking=semantic_fact_ranking,
        include_source_sentences=include_source_sentences,
        semantic_seed_weight=semantic_seed_weight,
        distance_penalty=distance_penalty,
        source_format=source_format,
    )
    outs: list[RetrievalOutput] = []
    latencies: list[float] = []
    for q in dev_questions:
        t0 = time.perf_counter()
        ret = retriever.retrieve(q.question)
        latencies.append(time.perf_counter() - t0)
        outs.append(ret)

    summary = compute_retrieval_hit_summary(dev_questions, outs)
    return {
        "label": label,
        "complexity_rank": complexity_rank,
        "model": engine.config.semantic_model if (use_semantic_seeds or semantic_fact_ranking) else None,
        "use_semantic_seeds": use_semantic_seeds,
        "semantic_fact_ranking": semantic_fact_ranking,
        "include_source_sentences": include_source_sentences,
        "semantic_seed_weight": semantic_seed_weight if use_semantic_seeds else None,
        "distance_penalty": distance_penalty if semantic_fact_ranking else None,
        "source_format": source_format if include_source_sentences else None,
        "mean_latency_ms": round(statistics.mean(latencies) * 1000.0, 2) if latencies else 0.0,
        **summary,
    }


def _select_simplest_unless_two_question_gain(
    trials: Sequence[dict[str, Any]],
    *,
    min_gain: int = MIN_IMPROVEMENT_QUESTIONS,
) -> dict[str, Any]:
    """Pick lowest-complexity baseline unless a candidate improves answerable_hits by >= min_gain."""
    ordered = sorted(trials, key=lambda t: t["complexity_rank"])
    simplest = ordered[0]
    best_cand = max(
        ordered,
        key=lambda t: (
            t["answerable_hits"],
            t["multi_hop_two_hop_hits"],
            t["single_fact_hits"],
            -t["complexity_rank"],
        ),
    )
    if (best_cand["answerable_hits"] - simplest["answerable_hits"]) >= min_gain:
        return best_cand
    return simplest


def estimate_dev_eval_cost(
    baseline_mean_ctx_tokens: float,
    best_mean_ctx_tokens: float,
    *,
    dev_question_count: int = 30,
    batch_size: int = 15,
) -> dict[str, Any]:
    """Estimate dev answer + blind G2 grading AICredits spend using settled v1.0 pricing."""
    # Exact observed v1.0 Stage 3 dev rate:
    # 180 dev answers (148,168 prompt + 921 completion tokens) + 12 grading batches -> INR 4.7273 settled.
    # Observed per-answer-call spend at ~800 ctx tokens: ~INR 0.01826 in 10-call trial;
    # full 6-system dev settled at INR 4.7273 across 180 answers + 12 grading batches (~INR 0.0246/prompt-heavy item avg).
    # Calibrate explicitly from both token rate and Stage 3 settled test rate (INR 10.35 for 414 answers + 28 grades).
    # Answer call prompt = ~95 wrapper tokens + context_tokens; completion ~5 tokens.
    wrapper_prompt_tokens = 95.0
    comp_tokens_per_answer = 5.0

    # Derive conservative empirical per-1M INR rates consistent with v1.0 AICredits settlement
    # (~INR 26.5 / 1M input equivalent incl. grading overhead ratio).
    total_v1_dev_prompt = 2123 + 27188 + 24206 + 24291 + 24330 + 26030  # 128,168 answer prompt tok
    total_v1_dev_comp = 187 + 156 + 146 + 146 + 140 + 146  # 921 answer comp tok
    # Plus 12 blind grading batches (~1,600 prompt + ~500 comp each = 19,200 + 6,000) -> ~147k in / 6.9k out -> INR 4.7273.
    # DeepSeek v4.1 flash output tokens cost ~3x input tokens -> effective_in = 147,368 + 3 * 6,921 = 168,131
    # Rate = 4.7273 / 168,131 = INR 0.02812 per 1k effective input tokens (output ~INR 0.0844 per 1k).
    inr_per_1k_input = 0.0285
    inr_per_1k_output = 0.0855

    def _estimate_one_system(mean_ctx: float) -> dict[str, Any]:
        ans_prompt_tok = int(round(dev_question_count * (wrapper_prompt_tokens + mean_ctx)))
        ans_comp_tok = int(round(dev_question_count * comp_tokens_per_answer))
        ans_cost = (ans_prompt_tok / 1000.0) * inr_per_1k_input + (ans_comp_tok / 1000.0) * inr_per_1k_output

        batches = (dev_question_count + batch_size - 1) // batch_size
        grd_prompt_tok = batches * 1650
        grd_comp_tok = batches * 520
        grd_cost = (grd_prompt_tok / 1000.0) * inr_per_1k_input + (grd_comp_tok / 1000.0) * inr_per_1k_output

        return {
            "answer_calls": dev_question_count,
            "grading_batches": batches,
            "estimated_prompt_tokens": ans_prompt_tok + grd_prompt_tok,
            "estimated_completion_tokens": ans_comp_tok + grd_comp_tok,
            "estimated_answer_cost_inr": round(ans_cost, 4),
            "estimated_grading_cost_inr": round(grd_cost, 4),
            "estimated_total_inr": round(ans_cost + grd_cost, 4),
        }

    base_est = _estimate_one_system(baseline_mean_ctx_tokens)
    best_est = _estimate_one_system(best_mean_ctx_tokens)
    combined = round(base_est["estimated_total_inr"] + best_est["estimated_total_inr"], 4)
    return {
        "pricing_basis": "Calibrated from settled v1.0 dev AICredits spend (INR 4.7273 across 180 dev answers + 12 G2 batches)",
        "baseline": base_est,
        "best_setting": best_est,
        "combined_two_systems_inr": combined,
        "total_http_calls": (dev_question_count * 2) + base_est["grading_batches"] + best_est["grading_batches"],
    }


def run_phase1_dev_study(
    *,
    source_db: Path = DEFAULT_SOURCE_DB,
    work_db: Path = DEFAULT_WORK_DB,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    tuning_ref_path: Path = DEFAULT_TUNING_REPORT_PATH,
    corpus_dir: Path = CORPUS_DIR,
    emb_cache_dir: Path = DEFAULT_EMB_CACHE_DIR,
    report_path: Path = DEFAULT_REPORT_PATH,
) -> dict[str, Any]:
    """Run local dev Phase 1 semantic retrieval tuning & ablation (0 API calls)."""
    if not source_db.exists():
        raise FileNotFoundError(f"Source DB not found: {source_db}")
    src_hash_before = sha256_file(source_db)
    work_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, work_db)
    if sha256_file(source_db) != src_hash_before:
        raise RuntimeError("Source DB hash changed during copy")

    dev_questions = load_frozen_questions(frozen_csv, split="dev")
    graph = SQLiteStorage(work_db).load()
    tok_counter = LocalHFTokenCounter("sentence-transformers/all-mpnet-base-v2")

    base_bfs_kwargs = dict(
        max_depth=3,
        max_nodes=30,
        max_edges=60,
        max_seeds=8,
        min_edge_weight=0.1,
        min_activation=0.03,
        hop_decay=0.6,
        include_incoming=True,
        reinforce_on_query=False,
        use_reasoning=True,
        corpus_dir=str(corpus_dir),
        embedding_cache_dir=str(emb_cache_dir),
    )

    # Load cached local embedders once
    embedders = {
        "sentence-transformers/all-MiniLM-L6-v2": LocalSentenceEmbedder("sentence-transformers/all-MiniLM-L6-v2"),
        "sentence-transformers/all-mpnet-base-v2": LocalSentenceEmbedder("sentence-transformers/all-mpnet-base-v2"),
    }

    # 0. v1.0.1 hub_balanced baseline on dev
    base_engine = BFSQueryEngine(graph, BFSQueryConfig(**base_bfs_kwargs, bfs_mode="hub_balanced"))
    baseline_res = _evaluate_setting(
        base_engine,
        dev_questions,
        tok_counter,
        label="v1_0_hub_balanced_baseline",
        complexity_rank=0,
    )

    # Load reference v1.0 (a) Plain Vector and (e) Hybrid dev hit rates directly from frozen report (unchanged!)
    ref_data = json.loads(tuning_ref_path.read_text(encoding="utf-8"))
    ref_sys = ref_data["hybrid_split_tuning"]["dev_hit_rates_by_system"]
    vector_a_ref = ref_sys["a_vector_search"]
    hybrid_e_ref = ref_sys["e_hybrid_vector_jarvis"]

    settings_tried = 0

    # 1. Tune Seeds ONLY (6 small settings: 2 models x 3 blend weights)
    seed_trials: list[dict[str, Any]] = []
    seed_specs = [
        (0, "sentence-transformers/all-MiniLM-L6-v2", 0.50),
        (1, "sentence-transformers/all-MiniLM-L6-v2", 0.35),
        (2, "sentence-transformers/all-MiniLM-L6-v2", 0.70),
        (3, "sentence-transformers/all-mpnet-base-v2", 0.50),
        (4, "sentence-transformers/all-mpnet-base-v2", 0.35),
        (5, "sentence-transformers/all-mpnet-base-v2", 0.70),
    ]
    for rank, model_name, w in seed_specs:
        eng = BFSQueryEngine(
            graph,
            BFSQueryConfig(
                **base_bfs_kwargs,
                bfs_mode="hub_balanced",
                use_semantic_seeds=True,
                semantic_fact_ranking=False,
                include_source_sentences=False,
                semantic_model=model_name,
                semantic_seed_weight=w,
            ),
            embedder=embedders[model_name],
        )
        res = _evaluate_setting(
            eng,
            dev_questions,
            tok_counter,
            label=f"seeds_only_{model_name.split('/')[-1]}_w{w:.2f}",
            complexity_rank=rank,
            use_semantic_seeds=True,
            semantic_seed_weight=w,
        )
        seed_trials.append(res)
        settings_tried += 1
    chosen_seeds = _select_simplest_unless_two_question_gain(seed_trials)

    # 2. Tune Fact Similarity + Graph Distance Ranking ONLY (4 settings)
    ranking_trials: list[dict[str, Any]] = []
    rank_specs = [
        (0, "sentence-transformers/all-MiniLM-L6-v2", 0.00),
        (1, "sentence-transformers/all-MiniLM-L6-v2", 0.05),
        (2, "sentence-transformers/all-MiniLM-L6-v2", 0.10),
        (3, "sentence-transformers/all-mpnet-base-v2", 0.05),
    ]
    for rank, model_name, pen in rank_specs:
        eng = BFSQueryEngine(
            graph,
            BFSQueryConfig(
                **base_bfs_kwargs,
                bfs_mode="hub_balanced",
                use_semantic_seeds=False,
                semantic_fact_ranking=True,
                include_source_sentences=False,
                semantic_model=model_name,
                distance_penalty=pen,
            ),
            embedder=embedders[model_name],
        )
        res = _evaluate_setting(
            eng,
            dev_questions,
            tok_counter,
            label=f"ranking_only_{model_name.split('/')[-1]}_pen{pen:.2f}",
            complexity_rank=rank,
            semantic_fact_ranking=True,
            distance_penalty=pen,
        )
        ranking_trials.append(res)
        settings_tried += 1
    chosen_ranking = _select_simplest_unless_two_question_gain(ranking_trials)

    # 3. Tune Source Sentences Switch ONLY (2 formats)
    source_trials: list[dict[str, Any]] = []
    for rank, fmt in ((0, "inline_dedup"), (1, "reserve_sources")):
        eng = BFSQueryEngine(
            graph,
            BFSQueryConfig(
                **base_bfs_kwargs,
                bfs_mode="hub_balanced",
                use_semantic_seeds=False,
                semantic_fact_ranking=False,
                include_source_sentences=True,
            ),
        )
        res = _evaluate_setting(
            eng,
            dev_questions,
            tok_counter,
            label=f"sources_only_{fmt}",
            complexity_rank=rank,
            include_source_sentences=True,
            source_format=fmt,
        )
        source_trials.append(res)
        settings_tried += 1
    chosen_source = _select_simplest_unless_two_question_gain(source_trials)

    # 4. Combined configurations using chosen per-component settings (2 combinations)
    best_model = chosen_seeds["model"] or chosen_ranking["model"] or "sentence-transformers/all-MiniLM-L6-v2"
    if chosen_ranking["answerable_hits"] >= chosen_seeds["answerable_hits"] + MIN_IMPROVEMENT_QUESTIONS and chosen_ranking["model"]:
        best_model = chosen_ranking["model"]

    combo_engine = BFSQueryEngine(
        graph,
        BFSQueryConfig(
            **base_bfs_kwargs,
            bfs_mode="hub_balanced",
            use_semantic_seeds=True,
            semantic_fact_ranking=True,
            include_source_sentences=False,
            semantic_model=best_model,
            semantic_seed_weight=float(chosen_seeds["semantic_seed_weight"]),
            distance_penalty=float(chosen_ranking["distance_penalty"]),
        ),
        embedder=embedders[best_model],
    )
    seeds_plus_ranking = _evaluate_setting(
        combo_engine,
        dev_questions,
        tok_counter,
        label="seeds_plus_ranking",
        complexity_rank=1,
        use_semantic_seeds=True,
        semantic_fact_ranking=True,
        include_source_sentences=False,
        semantic_seed_weight=float(chosen_seeds["semantic_seed_weight"]),
        distance_penalty=float(chosen_ranking["distance_penalty"]),
    )
    settings_tried += 1

    all_three = _evaluate_setting(
        combo_engine,
        dev_questions,
        tok_counter,
        label="seeds_plus_ranking_plus_sources",
        complexity_rank=2,
        use_semantic_seeds=True,
        semantic_fact_ranking=True,
        include_source_sentences=True,
        semantic_seed_weight=float(chosen_seeds["semantic_seed_weight"]),
        distance_penalty=float(chosen_ranking["distance_penalty"]),
        source_format=str(chosen_source["source_format"]),
    )
    settings_tried += 1

    # Select overall simplest winning Phase 1 configuration unless another achieves >= +2 hits
    all_phase1_candidates = [
        baseline_res,
        {**chosen_seeds, "complexity_rank": 1},
        {**chosen_ranking, "complexity_rank": 1},
        {**chosen_source, "complexity_rank": 1},
        {**seeds_plus_ranking, "complexity_rank": 2},
        {**all_three, "complexity_rank": 3},
    ]
    overall_best = _select_simplest_unless_two_question_gain(all_phase1_candidates)

    cost_est = estimate_dev_eval_cost(
        baseline_res["mean_context_tokens"],
        overall_best["mean_context_tokens"],
        dev_question_count=len(dev_questions),
    )

    # Confirm original DB untouched
    if sha256_file(source_db) != src_hash_before:
        raise RuntimeError("Source DB hash changed during Phase 1 run")

    try:
        live_bal = fetch_aicredits_balance(include_credits=True)
    except Exception:
        live_bal = None

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "v1.1 Phase 1 — Semantic Retrieval (dev only, 0 API calls)",
        "split": "dev",
        "dev_question_count": len(dev_questions),
        "answerable_question_count": 25,
        "max_context_tokens": 850,
        "api_calls_used": 0,
        "selection_rule": f"Pick simplest setting unless another gains >= {MIN_IMPROVEMENT_QUESTIONS} answerable hits on dev (out of 25).",
        "settings_tried": settings_tried,
        "source_db_sha256": src_hash_before,
        "v1_0_references": {
            "a_vector_search": vector_a_ref,
            "d_jarvis_hub_balanced_baseline": baseline_res,
            "e_hybrid_vector_jarvis": hybrid_e_ref,
        },
        "ablation_summary": {
            "baseline_v1_0_hub_balanced": baseline_res,
            "chosen_seeds_only": chosen_seeds,
            "chosen_ranking_only": chosen_ranking,
            "chosen_source_sentences_only": chosen_source,
            "seeds_plus_ranking": seeds_plus_ranking,
            "all_three_combined": all_three,
            "overall_selected_setting": overall_best,
        },
        "trials": {
            "seeds_only": seed_trials,
            "ranking_only": ranking_trials,
            "source_sentences_only": source_trials,
        },
        "dev_answer_and_grading_cost_estimate": cost_est,
        "live_aicredits_balance": live_bal,
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return report


def summarize_question_changes(
    questions: Sequence[Any],
    answers_cache: dict[str, dict[str, Any]],
    grades_cache: dict[str, dict[str, Any]],
    *,
    baseline_system: str = BASELINE_SYSTEM_NAME,
    candidate_system: str = ALL_THREE_SYSTEM_NAME,
    split: str = "dev",
) -> dict[str, Any]:
    """Compare per-question graded outcomes and identify all questions that changed."""
    common_qs = [
        q
        for q in questions
        if f"{split}:{baseline_system}:{q.id}" in grades_cache
        and f"{split}:{candidate_system}:{q.id}" in grades_cache
    ]
    base_outcomes = [bool(grades_cache[f"{split}:{baseline_system}:{q.id}"]["correct"]) for q in common_qs]
    cand_outcomes = [bool(grades_cache[f"{split}:{candidate_system}:{q.id}"]["correct"]) for q in common_qs]

    by_type: dict[str, Any] = {}
    for qtype in ("single_fact", "multi_hop", "unanswerable"):
        idxs = [i for i, q in enumerate(common_qs) if q.question_type == qtype]
        if idxs:
            by_type[qtype] = exact_mcnemar_test(
                [base_outcomes[i] for i in idxs],
                [cand_outcomes[i] for i in idxs],
            )
    paired_mcnemar = {
        **exact_mcnemar_test(base_outcomes, cand_outcomes),
        "by_type": by_type,
    }

    improved: list[dict[str, Any]] = []
    regressed: list[dict[str, Any]] = []
    for q, base_ok, cand_ok in zip(common_qs, base_outcomes, cand_outcomes):
        if base_ok == cand_ok:
            continue
        base_key = f"{split}:{baseline_system}:{q.id}"
        cand_key = f"{split}:{candidate_system}:{q.id}"
        base_a = answers_cache.get(base_key, {})
        cand_a = answers_cache.get(cand_key, {})
        base_g = grades_cache[base_key]
        cand_g = grades_cache[cand_key]
        entry = {
            "qid": q.id,
            "question_type": q.question_type,
            "article": q.article,
            "article_2": q.article_2,
            "question": q.question,
            "reference_answer": q.answer,
            "direction": "improved" if cand_ok else "regressed",
            "baseline": {
                "correct": base_ok,
                "label": base_g.get("label"),
                "answer": base_a.get("answer"),
                "reason": base_g.get("reason", ""),
                "retrieval_hit": base_a.get("retrieval_hit", {}).get("answer_hit"),
                "two_hop_hit": base_a.get("retrieval_hit", {}).get("two_hop_hit"),
                "context_tokens": base_a.get("context_tokens"),
            },
            "all_three_combined": {
                "correct": cand_ok,
                "label": cand_g.get("label"),
                "answer": cand_a.get("answer"),
                "reason": cand_g.get("reason", ""),
                "retrieval_hit": cand_a.get("retrieval_hit", {}).get("answer_hit"),
                "two_hop_hit": cand_a.get("retrieval_hit", {}).get("two_hop_hit"),
                "context_tokens": cand_a.get("context_tokens"),
            },
        }
        if cand_ok:
            improved.append(entry)
        else:
            regressed.append(entry)

    return {
        "paired_baseline_vs_all_three": paired_mcnemar,
        "question_changes": {
            "n_paired": len(common_qs),
            "changed_count": len(improved) + len(regressed),
            "improved_count": len(improved),
            "regressed_count": len(regressed),
            "both_correct_count": paired_mcnemar["both_correct"],
            "both_wrong_count": paired_mcnemar["both_wrong"],
            "improved": improved,
            "regressed": regressed,
        },
    }


def _load_v1_0_dev_reference(report_path: Path) -> dict[str, Any]:
    if not report_path.exists():
        return {}
    raw = json.loads(report_path.read_text(encoding="utf-8"))
    systems = raw.get("systems", {})
    out: dict[str, Any] = {}
    for key in ("a_vector_search", "d_jarvis_merges_reasoning", "e_hybrid_vector_jarvis"):
        if key in systems:
            s = systems[key]
            out[key] = {
                "overall_correct": s.get("overall_correct"),
                "graded_count": s.get("graded_count"),
                "overall_accuracy": s.get("overall_accuracy"),
                "overall_wilson_95_ci": s.get("overall_wilson_95_ci"),
                "accuracy_by_type": s.get("accuracy_by_type"),
                "retrieval_answer_hits": s.get("retrieval_answer_hits"),
                "retrieval_answer_hit_rate": s.get("retrieval_answer_hit_rate"),
                "retrieval_two_hop_hit_rate": s.get("retrieval_two_hop_hit_rate"),
                "mean_context_tokens": s.get("mean_context_tokens"),
            }
    return out


def run_phase1_dev_llm_eval(
    *,
    source_db: Path = DEFAULT_SOURCE_DB,
    work_db: Path = DEFAULT_WORK_DB,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    tuning_ref_path: Path = DEFAULT_TUNING_REPORT_PATH,
    v1_0_dev_report_path: Path = DEFAULT_V1_0_DEV_REPORT_PATH,
    corpus_dir: Path = CORPUS_DIR,
    emb_cache_dir: Path = DEFAULT_EMB_CACHE_DIR,
    answers_cache_path: Path = DEFAULT_LLM_ANSWERS_CACHE,
    grades_cache_path: Path = DEFAULT_LLM_GRADES_CACHE,
    ledger_path: Path = DEFAULT_LLM_SPEND_LEDGER,
    report_path: Path = DEFAULT_LLM_REPORT_PATH,
    max_spend_inr: float = DEFAULT_V1_1_SPEND_CAP_INR,
    batch_size: int = 15,
    max_context_tokens: int = 850,
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2",
    semantic_seed_weight: float = 0.50,
    distance_penalty: float = 0.0,
    source_format: str = "inline_dedup",
    client_factory: Callable[[], LLMClient] | None = None,
    balance_fetcher: Callable[..., dict[str, Any]] = fetch_aicredits_balance,
    token_counter: TokenCounter | None = None,
    embedder: TextEmbedder | None = None,
) -> dict[str, Any]:
    """Run Option 1: dev answers + blind G2 grading for baseline vs all_three_combined only."""
    if not source_db.exists():
        raise FileNotFoundError(f"Source DB not found: {source_db}")
    src_hash_before = sha256_file(source_db)
    work_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, work_db)
    if sha256_file(source_db) != src_hash_before:
        raise RuntimeError("Source DB hash changed during copy")

    graph = SQLiteStorage(work_db).load()
    tok_counter = token_counter or LocalHFTokenCounter("sentence-transformers/all-mpnet-base-v2")
    sem_embedder = embedder or LocalSentenceEmbedder(semantic_model)

    base_bfs_kwargs = dict(
        max_depth=3,
        max_nodes=30,
        max_edges=60,
        max_seeds=8,
        min_edge_weight=0.1,
        min_activation=0.03,
        hop_decay=0.6,
        include_incoming=True,
        reinforce_on_query=False,
        use_reasoning=True,
        corpus_dir=str(corpus_dir),
        embedding_cache_dir=str(emb_cache_dir),
    )

    baseline_engine = BFSQueryEngine(graph, BFSQueryConfig(**base_bfs_kwargs, bfs_mode="hub_balanced"))
    combined_engine = BFSQueryEngine(
        graph,
        BFSQueryConfig(
            **base_bfs_kwargs,
            bfs_mode="hub_balanced",
            use_semantic_seeds=True,
            semantic_fact_ranking=True,
            include_source_sentences=True,
            semantic_model=semantic_model,
            semantic_seed_weight=semantic_seed_weight,
            distance_penalty=distance_penalty,
        ),
        embedder=sem_embedder,
    )

    systems = (BASELINE_SYSTEM_NAME, ALL_THREE_SYSTEM_NAME)
    retrievers = {
        BASELINE_SYSTEM_NAME: _Phase1BFSRetriever(
            BASELINE_SYSTEM_NAME,
            baseline_engine,
            tok_counter,
            max_context_tokens=max_context_tokens,
            use_semantic_seeds=False,
            semantic_fact_ranking=False,
            include_source_sentences=False,
        ),
        ALL_THREE_SYSTEM_NAME: _Phase1BFSRetriever(
            ALL_THREE_SYSTEM_NAME,
            combined_engine,
            tok_counter,
            max_context_tokens=max_context_tokens,
            use_semantic_seeds=True,
            semantic_fact_ranking=True,
            include_source_sentences=True,
            semantic_seed_weight=semantic_seed_weight,
            distance_penalty=distance_penalty,
            source_format=source_format,
        ),
    }

    ans_summary = run_answering(
        split="dev",
        frozen_csv=frozen_csv,
        tuning_report_path=tuning_ref_path,
        answers_cache_path=answers_cache_path,
        ledger_path=ledger_path,
        max_spend_inr=max_spend_inr,
        systems=systems,
        client_factory=client_factory,
        balance_fetcher=balance_fetcher,
        retrievers_override=retrievers,
        token_counter=tok_counter,
    )

    grd_summary = run_blind_grading(
        split="dev",
        frozen_csv=frozen_csv,
        answers_cache_path=answers_cache_path,
        grades_cache_path=grades_cache_path,
        ledger_path=ledger_path,
        batch_size=batch_size,
        max_spend_inr=max_spend_inr,
        systems=systems,
        seed=42,
        client_factory=client_factory,
        balance_fetcher=balance_fetcher,
    )

    split_report = generate_split_report(
        split="dev",
        frozen_csv=frozen_csv,
        answers_cache_path=answers_cache_path,
        grades_cache_path=grades_cache_path,
        systems=systems,
    )

    questions = load_frozen_questions(frozen_csv, split="dev")
    answers_cache = _read_json(answers_cache_path, {})
    grades_cache = _read_json(grades_cache_path, {})
    change_info = summarize_question_changes(
        questions,
        answers_cache,
        grades_cache,
        baseline_system=BASELINE_SYSTEM_NAME,
        candidate_system=ALL_THREE_SYSTEM_NAME,
        split="dev",
    )

    final_bal = balance_fetcher(include_credits=True)
    ledger = _load_spend_ledger(ledger_path)
    settled_spend = _sync_cumulative_spend(ledger, final_bal)
    _atomic_write_json(ledger_path, ledger)

    events = ledger.get("events", [])
    ans_events = [e for e in events if e.get("kind") == "answer"]
    grd_events = [e for e in events if e.get("kind") == "grade"]

    if sha256_file(source_db) != src_hash_before:
        raise RuntimeError("Source DB hash changed during Phase 1 dev LLM eval")

    report = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "phase": "v1.1 Phase 1 — Dev Answers & Blind G2 Grading (Option 1: baseline vs all_three_combined)",
        "split": "dev",
        "dev_question_count": len(questions),
        "max_context_tokens": max_context_tokens,
        "frozen_all_three_settings": {
            "bfs_mode": "hub_balanced",
            "use_semantic_seeds": True,
            "semantic_fact_ranking": True,
            "include_source_sentences": True,
            "semantic_model": semantic_model,
            "semantic_seed_weight": semantic_seed_weight,
            "distance_penalty": distance_penalty,
            "source_format": source_format,
        },
        "source_db_sha256": src_hash_before,
        "v1_0_dev_reference": _load_v1_0_dev_reference(v1_0_dev_report_path),
        "systems": split_report["systems"],
        **change_info,
        "execution": {
            "answer_calls_made_this_run": ans_summary["calls_made_this_run"],
            "answer_split_cached": ans_summary["split_cached_count"],
            "answer_split_needed": ans_summary["split_total_needed"],
            "answer_stopped_reason": ans_summary["stopped_reason"],
            "grading_batches_run_this_run": grd_summary["batches_run"],
            "grading_items_graded_this_run": grd_summary["items_graded"],
            "grading_stopped_reason": grd_summary["stopped_reason"],
        },
        "spend_summary": {
            "spend_cap_inr": max_spend_inr,
            "initial_key_usage_inr": ledger.get("initial_key_usage_inr"),
            "final_key_usage_inr": ledger.get("last_known_key_usage_inr"),
            "settled_v1_1_spend_inr": round(settled_spend, 6),
            "remaining_v1_1_cap_inr": round(max(0.0, max_spend_inr - settled_spend), 6),
            "answer_calls_logged": len(ans_events),
            "answer_event_delta_sum_inr": round(sum(float(e.get("cost_delta_inr", 0.0)) for e in ans_events), 6),
            "grading_batches_logged": len(grd_events),
            "grading_event_delta_sum_inr": round(sum(float(e.get("cost_delta_inr", 0.0)) for e in grd_events), 6),
            "end_balance": final_bal,
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    _atomic_write_json(report_path, report)
    return report


def _print_llm_eval_summary(rep: dict[str, Any]) -> None:
    print("\n=== v1.1 PHASE 1 DEV LLM ACCURACY (BLIND G2, dev=30) ===")
    for sys_name in (BASELINE_SYSTEM_NAME, ALL_THREE_SYSTEM_NAME):
        s = rep["systems"][sys_name]
        by_t = s["accuracy_by_type"]
        sf = by_t["single_fact"]
        mh = by_t["multi_hop"]
        un = by_t["unanswerable"]
        print(
            f"{sys_name:32s} | all={s['overall_correct']:2d}/{s['graded_count']} ({s['overall_accuracy']:.2%}) | "
            f"sf={sf['correct']:2d}/{sf['total']} | mh={mh['correct']:2d}/{mh['total']} | "
            f"un={un['correct']:2d}/{un['total']} | hit={s['retrieval_answer_hits']} | "
            f"ctx={s['mean_context_tokens']:.1f} tok"
        )
    ch = rep["question_changes"]
    mc = rep["paired_baseline_vs_all_three"]
    print(
        f"\nPAIRED: both_correct={ch['both_correct_count']}, improved={ch['improved_count']}, "
        f"regressed={ch['regressed_count']}, both_wrong={ch['both_wrong_count']}, "
        f"delta={mc['delta_accuracy']:+.4f}, exact_mcnemar_p={mc['exact_p_value']}"
    )
    for item in ch["improved"]:
        print(
            f"  [IMPROVED] {item['qid']} ({item['question_type']}): "
            f"base='{item['baseline']['answer']}' ({item['baseline']['label']}) -> "
            f"comb='{item['all_three_combined']['answer']}'"
        )
    for item in ch["regressed"]:
        print(
            f"  [REGRESSED] {item['qid']} ({item['question_type']}): "
            f"base='{item['baseline']['answer']}' -> "
            f"comb='{item['all_three_combined']['answer']}' ({item['all_three_combined']['label']})"
        )
    sp = rep["spend_summary"]
    print(
        f"\nSPEND: settled=INR {sp['settled_v1_1_spend_inr']:.4f} / cap INR {sp['spend_cap_inr']:.2f} "
        f"(key usage {sp['initial_key_usage_inr']} -> {sp['final_key_usage_inr']}, "
        f"credits left INR {sp['end_balance'].get('credits_inr')})"
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="JARVIS v1.1 Phase 1 dev scripts.")
    parser.add_argument(
        "--llm-eval",
        action="store_true",
        help="Run Option 1: dev answers and blind G2 grading for baseline vs all_three_combined.",
    )
    parser.add_argument("--max-spend-inr", type=float, default=DEFAULT_V1_1_SPEND_CAP_INR)
    parser.add_argument("--batch-size", type=int, default=15)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.llm_eval:
        rep = run_phase1_dev_llm_eval(
            max_spend_inr=args.max_spend_inr,
            batch_size=args.batch_size,
        )
        _print_llm_eval_summary(rep)
        return 0

    rep = run_phase1_dev_study()
    print("SETTINGS_TRIED:", rep["settings_tried"])
    print("\n=== DEV COMPARISON (answerable=25, budget=850 tok) ===")
    rows = [
        ("v1.0 (a) Plain vector", rep["v1_0_references"]["a_vector_search"]),
        ("v1.0 (e) Hybrid (0.40/0.60)", rep["v1_0_references"]["e_hybrid_vector_jarvis"]),
        ("v1.0 (d) JARVIS baseline", rep["ablation_summary"]["baseline_v1_0_hub_balanced"]),
        ("Phase1: Seeds only", rep["ablation_summary"]["chosen_seeds_only"]),
        ("Phase1: Ranking only", rep["ablation_summary"]["chosen_ranking_only"]),
        ("Phase1: Source sentences only", rep["ablation_summary"]["chosen_source_sentences_only"]),
        ("Phase1: Seeds + Ranking", rep["ablation_summary"]["seeds_plus_ranking"]),
        ("Phase1: All 3 combined", rep["ablation_summary"]["all_three_combined"]),
    ]
    for name, s in rows:
        print(
            f"{name:30s} | ans={s['answerable_hits']:2d}/25 ({s['answerable_hit_rate']:.2%}) | "
            f"sf={s['single_fact_hits']:2d}/15 | mh={s['multi_hop_answer_hits']:2d}/10 (2h={s['multi_hop_two_hop_hits']:2d}/10) | "
            f"ctx={s['mean_context_tokens']:.1f} tok"
        )
    print("\nOVERALL SELECTED:", rep["ablation_summary"]["overall_selected_setting"]["label"])
    print("COST ESTIMATE:", json.dumps(rep["dev_answer_and_grading_cost_estimate"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
