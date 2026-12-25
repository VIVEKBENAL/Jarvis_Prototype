"""Stage 1 Design B workflow: local 0.55/0.20 preflight, DeepSeek judge dry-run, and reversible selective apply."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import tempfile
from collections import deque
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.engine import Jarvis
from jarvis.graph import KnowledgeGraph
from jarvis.llm import LLMClient
from jarvis.merging import (
    DEFAULT_DESIGN_B_BI_MODEL,
    DEFAULT_DESIGN_B_CE_MODEL,
    DEFAULT_DESIGN_B_STAGE1_THRESHOLD,
    DEFAULT_DESIGN_B_STAGE2_THRESHOLD,
    DEFAULT_JUDGE_MODEL,
    EntityMerger,
    build_design_b_merger,
    build_node_source_sentence_lookup,
    fetch_aicredits_balance,
)
from jarvis.models import MergeProposal

DEFAULT_SOURCE_DB = Path("data/corpus.db")
DEFAULT_WORK_DB = Path("data/corpus_stage1_copy.db")
DEFAULT_BACKUP_DB = Path("data/corpus_stage1_copy.backup.db")
DEFAULT_CORPUS_DIR = Path("data/corpus")
DEFAULT_CANDIDATES_CACHE = Path("data/stage1_candidates.json")
DEFAULT_JUDGE_CACHE = Path("data/stage1_judge_cache.json")
DEFAULT_PROPOSALS_CACHE = Path("data/stage1_judge_proposals.json")
DEFAULT_REVIEW_CSV = Path("data/stage1_merges_to_approve.csv")
DEFAULT_PREFLIGHT_REPORT = Path("results/stage1_preflight_report.json")
DEFAULT_PROPOSALS_REPORT = Path("results/stage1_proposals_report.json")
DEFAULT_APPLIED_REPORT = Path("results/stage1_applied_report.json")


def _count_connected_components(graph: KnowledgeGraph) -> int:
    seen: set[str] = set()
    components = 0
    for nid in graph.nodes:
        if nid in seen:
            continue
        components += 1
        q: deque[str] = deque([nid])
        seen.add(nid)
        while q:
            u = q.popleft()
            for edge in graph.neighbors(u):
                v = edge.target if edge.source == u else edge.source
                if v not in seen:
                    seen.add(v)
                    q.append(v)
    return components


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def prepare_work_db_copy(source_db: Path, work_db: Path, *, overwrite: bool = True) -> Path:
    """Create a working copy of the SQLite database so the original database stays untouched."""
    if source_db.resolve() == work_db.resolve():
        raise ValueError("work_db must differ from source_db so original database is never modified")
    if not source_db.is_file():
        raise FileNotFoundError(f"Source database not found: {source_db}")
    work_db.parent.mkdir(parents=True, exist_ok=True)
    if overwrite or not work_db.exists():
        shutil.copy2(source_db, work_db)
    return work_db


def _proposal_to_dict(idx: int, prop: MergeProposal) -> dict[str, Any]:
    return {
        "index": idx,
        "source_id": prop.source_id,
        "target_id": prop.target_id,
        "source_label": prop.source_label,
        "target_label": prop.target_label,
        "score": round(float(prop.score), 6),
        "stage1_score": round(float(prop.stage1_score), 6) if prop.stage1_score is not None else None,
        "stage2_score": round(float(prop.stage2_score), 6) if prop.stage2_score is not None else None,
        "would_drop_self_loops": [list(k) for k in prop.would_drop_self_loops],
        "conflict_previews": list(prop.conflict_previews),
        "judge_verdict": prop.judge_verdict,
        "judge_reason": prop.judge_reason,
    }


def _proposal_from_dict(item: dict[str, Any]) -> MergeProposal:
    return MergeProposal(
        source_id=str(item["source_id"]),
        target_id=str(item["target_id"]),
        source_label=str(item["source_label"]),
        target_label=str(item["target_label"]),
        score=float(item["score"]),
        stage1_score=(
            float(item["stage1_score"]) if item.get("stage1_score") is not None else None
        ),
        would_drop_self_loops=[
            (str(x[0]), str(x[1]), str(x[2]))
            for x in item.get("would_drop_self_loops", ())
        ],
        conflict_previews=[str(x) for x in item.get("conflict_previews", ())],
        stage2_score=(
            float(item["stage2_score"]) if item.get("stage2_score") is not None else None
        ),
        judge_verdict=(
            bool(item["judge_verdict"]) if item.get("judge_verdict") is not None else None
        ),
        judge_reason=str(item["judge_reason"]) if item.get("judge_reason") is not None else None,
    )


def run_stage1_preflight(
    *,
    source_db: Path = DEFAULT_SOURCE_DB,
    work_db: Path = DEFAULT_WORK_DB,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    candidates_cache_path: Path = DEFAULT_CANDIDATES_CACHE,
    preflight_report_path: Path = DEFAULT_PREFLIGHT_REPORT,
    stage1_threshold: float = DEFAULT_DESIGN_B_STAGE1_THRESHOLD,
    stage2_threshold: float = DEFAULT_DESIGN_B_STAGE2_THRESHOLD,
    judge_batch_size: int = 10,
    merger: EntityMerger | None = None,
    overwrite_copy: bool = True,
) -> dict[str, Any]:
    """Copy DB safely, run local 0.55/0.20 filter ONLY (0 API calls), and report candidate count & cost."""
    source_hash_before = _sha256(source_db)
    prepare_work_db_copy(source_db, work_db, overwrite=overwrite_copy)

    active_merger = merger or build_design_b_merger(
        stage1_threshold=stage1_threshold,
        stage2_threshold=stage2_threshold,
        judge_batch_size=judge_batch_size,
    )
    jarvis = Jarvis(db_path=work_db, entity_merger=active_merger, auto_merge=False)
    try:
        assert jarvis.auto_merge is False
        total_pairs, stage1_count, candidates = jarvis.filter_merge_candidates(
            threshold=stage1_threshold,
            verifier_threshold=stage2_threshold,
        )
        sentence_lookup = build_node_source_sentence_lookup(
            jarvis.graph, corpus_dir=corpus_dir
        )
        cost = jarvis.estimate_merge_judge_cost(
            candidates,
            total_node_pairs=total_pairs,
            stage1_survivors=stage1_count,
            source_sentence_lookup=sentence_lookup,
            batch_size=judge_batch_size,
        )
        stats = jarvis.stats()
        components = _count_connected_components(jarvis.graph)
    finally:
        jarvis.close()

    assert _sha256(source_db) == source_hash_before

    # Save full local candidate details + source sentences to gitignored data/ for reuse in --judge.
    candidates_cache_path.parent.mkdir(parents=True, exist_ok=True)
    candidates_payload = {
        "stage1_threshold": stage1_threshold,
        "stage2_threshold": stage2_threshold,
        "total_node_pairs": total_pairs,
        "stage1_survivors": stage1_count,
        "stage2_survivors": len(candidates),
        "candidates": [
            {
                **_proposal_to_dict(idx, p),
                "source_sentence": sentence_lookup.get(p.source_id, ""),
                "target_sentence": sentence_lookup.get(p.target_id, ""),
            }
            for idx, p in enumerate(candidates)
        ],
    }
    candidates_cache_path.write_text(
        json.dumps(candidates_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    report = {
        "stage": "Stage 1 Preflight (local 0.55 / 0.20 filter only, ZERO API calls)",
        "auto_merge": False,
        "dry_run": True,
        "design_b_config": {
            "bi_encoder": DEFAULT_DESIGN_B_BI_MODEL,
            "bi_encoder_max_seq_length": 32,
            "stage1_threshold": stage1_threshold,
            "cross_encoder": DEFAULT_DESIGN_B_CE_MODEL,
            "stage2_threshold": stage2_threshold,
            "judge_model": DEFAULT_JUDGE_MODEL,
            "judge_batch_size": judge_batch_size,
        },
        "graph_snapshot": {
            "node_count": stats["node_count"],
            "edge_count": stats["edge_count"],
            "connected_components": components,
        },
        "candidate_funnel": {
            "total_unordered_node_pairs": total_pairs,
            "stage1_survivors_ge_0_55": stage1_count,
            "stage2_survivors_ge_0_20": len(candidates),
            "candidates_with_self_loops": sum(1 for p in candidates if p.would_drop_self_loops),
            "candidates_with_conflicts": sum(1 for p in candidates if p.conflict_previews),
        },
        "api_cost_estimate_before_calls": asdict(cost),
        "cost_assumptions": {
            "input_usd_per_1m_tokens": 0.30,
            "output_usd_per_1m_tokens": 1.20,
            "inr_per_usd": 85.0,
            "note": "Exact token count depends on tokenizer/response length; live AICredits INR billing may differ slightly.",
        },
    }
    preflight_report_path.parent.mkdir(parents=True, exist_ok=True)
    preflight_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def export_review_csv(
    accepted_proposals: Sequence[MergeProposal],
    sentence_lookup: dict[str, str],
    review_csv_path: Path = DEFAULT_REVIEW_CSV,
) -> Path:
    """Export proposed merges sorted lowest-confidence / most doubtful first for manual approve/reject."""
    rows: list[tuple[tuple[Any, ...], list[str]]] = []
    for idx, prop in enumerate(accepted_proposals):
        s2 = float(prop.stage2_score) if prop.stage2_score is not None else float(prop.score)
        s1 = float(prop.stage1_score) if prop.stage1_score is not None else float(prop.score)
        flags: list[str] = []
        if prop.conflict_previews:
            flags.append(f"conflicts({len(prop.conflict_previews)})")
        if prop.would_drop_self_loops:
            flags.append(f"self_loops({len(prop.would_drop_self_loops)})")
        if s2 < 0.85:
            flags.append("low_ce")
        if s1 < 0.70:
            flags.append("low_mpnet")

        has_graph_risk = 1 if (prop.conflict_previews or prop.would_drop_self_loops) else 0
        # Sort lowest Stage-2 confidence first, then lowest Stage-1 similarity, prioritizing any graph conflicts/loops.
        sort_key = (round(s2, 6), round(s1, 6), -has_graph_risk, idx)
        rows.append(
            (
                sort_key,
                [
                    str(idx),
                    "",
                    f"{s2:.6f}",
                    f"{s1:.6f}",
                    prop.source_label,
                    prop.target_label,
                    prop.judge_reason or "",
                    sentence_lookup.get(prop.source_id, ""),
                    sentence_lookup.get(prop.target_id, ""),
                    "; ".join(flags),
                    "; ".join(f"{a} {r} {b}" for a, r, b in prop.would_drop_self_loops),
                    "; ".join(prop.conflict_previews),
                    prop.source_id,
                    prop.target_id,
                ],
            )
        )

    rows.sort(key=lambda item: item[0])
    review_csv_path.parent.mkdir(parents=True, exist_ok=True)
    with review_csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "index",
                "decision",
                "confidence_stage2",
                "similarity_stage1",
                "source_label",
                "target_label",
                "judge_reason",
                "source_sentence",
                "target_sentence",
                "doubt_flags",
                "would_drop_self_loops",
                "conflict_previews",
                "source_id",
                "target_id",
            ]
        )
        for _, row in rows:
            writer.writerow(row)
    return review_csv_path


def run_stage1_judge_dry_run(
    *,
    work_db: Path = DEFAULT_WORK_DB,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    candidates_cache_path: Path = DEFAULT_CANDIDATES_CACHE,
    judge_cache_path: Path = DEFAULT_JUDGE_CACHE,
    proposals_cache_path: Path = DEFAULT_PROPOSALS_CACHE,
    proposals_report_path: Path = DEFAULT_PROPOSALS_REPORT,
    review_csv_path: Path = DEFAULT_REVIEW_CSV,
    stage1_threshold: float = DEFAULT_DESIGN_B_STAGE1_THRESHOLD,
    stage2_threshold: float = 0.65,
    judge_model: str = DEFAULT_JUDGE_MODEL,
    judge_batch_size: int = 10,
    max_batches: int | None = None,
    max_total_spend_inr: float = 50.0,
    judge_client: LLMClient | Callable[..., str] | None = None,
    merger: EntityMerger | None = None,
    balance_fn: Callable[[], dict[str, Any]] | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Run the frozen DeepSeek judge on filtered survivors in strict dry-run mode with spend cap."""
    if not work_db.is_file():
        raise FileNotFoundError(
            f"Working copy DB not found ({work_db}); run --plan first to create copy from data/corpus.db"
        )

    eff_balance_before_after = balance_fn
    eff_loop_balance_fn = balance_fn
    if balance_fn is None and judge_client is None:
        eff_balance_before_after = lambda: fetch_aicredits_balance(include_credits=True)
        eff_loop_balance_fn = lambda: fetch_aicredits_balance(include_credits=False)
    balance_before = eff_balance_before_after() if eff_balance_before_after is not None else None

    active_merger = merger or build_design_b_merger(
        stage1_threshold=stage1_threshold,
        stage2_threshold=stage2_threshold,
        judge_model=judge_model,
        judge_client=judge_client,
        judge_batch_size=judge_batch_size,
        judge_cache_path=judge_cache_path,
    )
    jarvis = Jarvis(db_path=work_db, entity_merger=active_merger, auto_merge=False)
    sentence_lookup: dict[str, str] | None = None
    try:
        assert jarvis.auto_merge is False
        node_before = len(jarvis.graph.nodes)
        edge_before = len(jarvis.graph.edges)

        candidate_pairs: list[tuple[str, str]] | None = None
        if candidates_cache_path.is_file():
            cached = json.loads(candidates_cache_path.read_text(encoding="utf-8"))
            cached_s1 = float(cached.get("stage1_threshold", stage1_threshold))
            cached_s2 = float(cached.get("stage2_threshold", stage2_threshold))
            if cached_s1 <= stage1_threshold and cached_s2 <= stage2_threshold:
                cached_items = [
                    c
                    for c in cached.get("candidates", [])
                    if (c.get("stage1_score") is None or float(c["stage1_score"]) >= stage1_threshold)
                    and (c.get("stage2_score") is None or float(c["stage2_score"]) >= stage2_threshold)
                ]
                cached_items.sort(
                    key=lambda c: (-float(c.get("stage2_score", c["score"])), str(c["source_id"]), str(c["target_id"]))
                )
                candidate_pairs = [
                    (str(c["source_id"]), str(c["target_id"])) for c in cached_items
                ]
                sentence_lookup = {}
                for c in cached_items:
                    if c.get("source_sentence"):
                        sentence_lookup[str(c["source_id"])] = str(c["source_sentence"])
                    if c.get("target_sentence"):
                        sentence_lookup[str(c["target_id"])] = str(c["target_sentence"])

        if sentence_lookup is None:
            sentence_lookup = build_node_source_sentence_lookup(
                jarvis.graph, corpus_dir=corpus_dir
            )

        result = jarvis.propose_merges_detailed(
            threshold=stage1_threshold,
            verifier_threshold=stage2_threshold,
            candidate_pairs=candidate_pairs,
            source_sentence_lookup=sentence_lookup,
            corpus_dir=corpus_dir,
            use_judge=True,
            judge_cache_path=judge_cache_path,
            judge_progress_fn=progress_fn or (lambda m: print(m, flush=True)),
            max_batches=max_batches,
            max_spend_inr=max_total_spend_inr,
            balance_fn=eff_loop_balance_fn,
        )
        # Dry-run invariant: graph must NOT change during proposal generation
        assert len(jarvis.graph.nodes) == node_before
        assert len(jarvis.graph.edges) == edge_before
        assert jarvis.graph.merge_history == []
    finally:
        jarvis.close()

    balance_after = eff_balance_before_after() if eff_balance_before_after is not None else None
    billing_summary: dict[str, Any] = {}
    if balance_before is not None and balance_after is not None:
        credits_before = float(balance_before["credits_inr"])
        credits_after = float(balance_after["credits_inr"])
        usage_before = float(balance_before["key_usage_inr"])
        usage_after = float(balance_after["key_usage_inr"])
        actual_run_cost = max(0.0, round(credits_before - credits_after, 6))
        key_delta = max(0.0, round(usage_after - usage_before, 6))
        queried_now = int(result.judge_usage.get("candidates_queried", 0))
        remaining = int(result.judge_usage.get("candidates_remaining", 0))
        total_cands = len(result.stage2_candidates)
        batches_now = int(result.judge_usage.get("batches_run", 0))
        measured_cost = actual_run_cost if actual_run_cost > 0 else key_delta
        cost_per_pair = (measured_cost / queried_now) if queried_now > 0 else 0.0
        cost_per_batch = (measured_cost / batches_now) if batches_now > 0 else 0.0
        proj_remaining = round(cost_per_pair * remaining, 4)
        proj_full_run = round(cost_per_pair * total_cands, 4)
        billing_summary = {
            "credits_inr_before": round(credits_before, 6),
            "credits_inr_after": round(credits_after, 6),
            "actual_run_cost_inr": round(actual_run_cost, 6),
            "key_usage_before_inr": round(usage_before, 6),
            "key_usage_after_inr": round(usage_after, 6),
            "key_usage_delta_inr": round(key_delta, 6),
            "key_limit_inr": balance_after.get("key_limit_inr"),
            "cost_per_pair_inr": round(cost_per_pair, 6),
            "cost_per_batch_inr": round(cost_per_batch, 6),
            "projected_remaining_cost_inr": proj_remaining,
            "projected_total_run_cost_inr": proj_full_run,
            "projected_total_key_usage_inr": round(usage_before + proj_full_run, 4),
            "fits_remaining_balance": proj_remaining <= credits_after,
            "fits_50_inr_key_cap_including_prior_spend": (usage_after + proj_remaining) <= max_total_spend_inr,
        }

    proposals_dicts = [
        _proposal_to_dict(idx, p) for idx, p in enumerate(result.accepted_proposals)
    ]
    rejected_dicts = [
        {
            **_proposal_to_dict(idx, dec.proposal),
            "judge_verdict": dec.same_concept,
            "judge_reason": dec.reason,
        }
        for idx, dec in enumerate(result.rejected_candidates)
    ]

    export_review_csv(
        result.accepted_proposals,
        sentence_lookup or {},
        review_csv_path=review_csv_path,
    )

    proposals_cache_path.parent.mkdir(parents=True, exist_ok=True)
    proposals_cache_path.write_text(
        json.dumps(
            {
                "accepted_proposals": proposals_dicts,
                "rejected_candidates": rejected_dicts,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    report = {
        "stage": (
            f"Stage 1 Judge Dry-Run ({stage1_threshold:.2f}/{stage2_threshold:.2f} "
            f"+ {judge_model}; auto_merge=False, dry_run=True)"
        ),
        "auto_merge": False,
        "dry_run": True,
        "stage1_threshold": stage1_threshold,
        "stage2_threshold": stage2_threshold,
        "batch_size": judge_batch_size,
        "max_batches_limit": max_batches,
        "max_total_spend_inr": max_total_spend_inr,
        "judge_model": judge_model,
        "review_csv": review_csv_path.name,
        "usage": result.judge_usage,
        "billing": billing_summary,
        "summary": {
            "stage2_candidates_total": len(result.stage2_candidates),
            "candidates_judged_so_far": len(result.judged_decisions),
            "candidates_remaining": len(result.stage2_candidates) - len(result.judged_decisions),
            "proposed_merges_count": len(result.accepted_proposals),
            "rejected_by_judge_count": len(result.rejected_candidates),
        },
        "proposed_merges": proposals_dicts,
        "rejected_sample_25": rejected_dicts[:25],
    }
    proposals_report_path.parent.mkdir(parents=True, exist_ok=True)
    proposals_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def parse_index_selection(spec: str, total: int) -> list[int]:
    """Parse user approval specification such as 'all' or '0,2,4-6' into sorted unique indices."""
    cleaned = spec.strip().lower()
    if not cleaned or cleaned == "none":
        return []
    if cleaned == "all":
        return list(range(total))
    indices: list[int] = []
    seen: set[int] = set()
    for part in cleaned.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            a_str, b_str = token.split("-", 1)
            a, b = int(a_str.strip()), int(b_str.strip())
            if a > b:
                raise ValueError(f"Invalid descending range in selection: {token!r}")
            for i in range(a, b + 1):
                if not (0 <= i < total):
                    raise IndexError(f"Selection index {i} out of range 0..{total - 1}")
                if i not in seen:
                    seen.add(i)
                    indices.append(i)
        else:
            i = int(token)
            if not (0 <= i < total):
                raise IndexError(f"Selection index {i} out of range 0..{total - 1}")
            if i not in seen:
                seen.add(i)
                indices.append(i)
    return indices


def verify_work_db_unmerge_reversible(
    work_db: Path,
    *,
    expected_original_nodes: int,
    expected_original_edges: int,
    expected_original_components: int,
) -> dict[str, Any]:
    """Copy the merged DB to a temp directory, test single + full unmerge after reload, and verify exact restoration."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        tmp_db = Path(tmp_dir) / "unmerge_verify.db"
        shutil.copy2(work_db, tmp_db)

        reloaded = KnowledgeGraph.load(tmp_db)
        active_recs = [rec for rec in reloaded.merge_history if not rec.reverted]
        if not active_recs:
            return {
                "verified": True,
                "active_merges_tested": 0,
                "single_unmerge_id": None,
                "restored_node_count": len(reloaded.nodes),
                "restored_edge_count": len(reloaded.edges),
                "restored_connected_components": _count_connected_components(reloaded),
                "matches_original_counts": (
                    len(reloaded.nodes) == expected_original_nodes
                    and len(reloaded.edges) == expected_original_edges
                    and _count_connected_components(reloaded) == expected_original_components
                ),
            }

        # Verify single latest-merge undo + SQLite save/reload
        last_rec = active_recs[-1]
        reloaded.unmerge(last_rec.merge_id)
        reloaded.save(tmp_db)
        reloaded_after_one = KnowledgeGraph.load(tmp_db)
        one_reverted = any(
            rec.merge_id == last_rec.merge_id and rec.reverted
            for rec in reloaded_after_one.merge_history
        )
        nodes_after_one = len(reloaded_after_one.nodes)

        # Verify reverting all remaining active merges in reverse order + reload restores exact original graph
        reverted_ids = unmerge_stage1("all", work_db=tmp_db)
        restored = KnowledgeGraph.load(tmp_db)
        restored_nodes = len(restored.nodes)
        restored_edges = len(restored.edges)
        restored_comps = _count_connected_components(restored)
        remaining_active = sum(1 for rec in restored.merge_history if not rec.reverted)

    matches = (
        one_reverted
        and remaining_active == 0
        and restored_nodes == expected_original_nodes
        and restored_edges == expected_original_edges
        and restored_comps == expected_original_components
    )
    return {
        "verified": matches,
        "active_merges_tested": len(active_recs),
        "single_unmerge_id": last_rec.merge_id,
        "single_unmerge_reverted_after_reload": one_reverted,
        "nodes_after_single_unmerge": nodes_after_one,
        "full_unmerge_count": 1 + len(reverted_ids),
        "remaining_active_merges": remaining_active,
        "restored_node_count": restored_nodes,
        "restored_edge_count": restored_edges,
        "restored_connected_components": restored_comps,
        "matches_original_counts": matches,
    }


def apply_approved_stage1_merges(
    selection: str,
    *,
    work_db: Path = DEFAULT_WORK_DB,
    backup_db: Path | None = None,
    proposals_cache_path: Path = DEFAULT_PROPOSALS_CACHE,
    proposals_report_path: Path = DEFAULT_PROPOSALS_REPORT,
    applied_report_path: Path = DEFAULT_APPLIED_REPORT,
    review_provenance: str | None = None,
    csv_summary: dict[str, Any] | None = None,
    verify_unmerge: bool = True,
) -> dict[str, Any]:
    """Apply ONLY approved merge proposals onto the working copy DB and persist reversibly."""
    if not work_db.is_file():
        raise FileNotFoundError(f"Working copy DB not found: {work_db}")
    if backup_db is not None:
        if backup_db.resolve() == work_db.resolve():
            raise ValueError("backup_db must differ from work_db")
        backup_db.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(work_db, backup_db)

    src_json = proposals_cache_path if proposals_cache_path.is_file() else proposals_report_path
    if not src_json.is_file():
        raise FileNotFoundError(
            f"Proposals file not found ({proposals_cache_path} or {proposals_report_path}); run --judge first"
        )

    payload = json.loads(src_json.read_text(encoding="utf-8"))
    raw_props = payload.get("accepted_proposals") or payload.get("proposed_merges") or []
    all_proposals = [_proposal_from_dict(item) for item in raw_props]
    chosen_indices = parse_index_selection(selection, len(all_proposals))
    chosen_proposals = [all_proposals[i] for i in chosen_indices]

    jarvis = Jarvis(db_path=work_db, auto_merge=False)
    records = []
    skipped_overlapping: list[dict[str, Any]] = []
    try:
        before_stats = jarvis.stats()
        before_comps = _count_connected_components(jarvis.graph)
        for idx, prop in zip(chosen_indices, chosen_proposals):
            if prop.source_id not in jarvis.graph.nodes or prop.target_id not in jarvis.graph.nodes:
                skipped_overlapping.append(
                    {
                        "index": idx,
                        "source_id": prop.source_id,
                        "target_id": prop.target_id,
                        "source_label": prop.source_label,
                        "target_label": prop.target_label,
                        "reason": "endpoint_already_merged_by_earlier_approved_pair",
                    }
                )
                continue
            if prop.source_id == prop.target_id:
                continue
            records.extend(jarvis.apply_approved_merges([prop], drop_self_loops=True))
        jarvis.flush(incremental=True)
        after_stats = jarvis.stats()
        after_comps = _count_connected_components(jarvis.graph)
    finally:
        jarvis.close()

    # Reload from SQLite to confirm merge_history persistence and reversibility metadata.
    reloaded = KnowledgeGraph.load(work_db)
    reloaded_ids = {rec.merge_id: rec for rec in reloaded.merge_history if not rec.reverted}
    applied_entries = [
        {
            "merge_id": rec.merge_id,
            "source_id": rec.source_id,
            "target_id": rec.target_id,
            "score": round(float(rec.score), 6) if rec.score is not None else None,
            "reason": rec.reason,
            "self_loops_dropped": [list(k) for k in rec.self_loops_dropped],
            "conflicts_detected": list(rec.conflicts_detected),
            "persisted_active_in_sqlite": rec.merge_id in reloaded_ids,
        }
        for rec in records
    ]

    unmerge_check: dict[str, Any] | None = None
    if verify_unmerge:
        unmerge_check = verify_work_db_unmerge_reversible(
            work_db,
            expected_original_nodes=int(before_stats["node_count"]),
            expected_original_edges=int(before_stats["edge_count"]),
            expected_original_components=before_comps,
        )

    report = {
        "stage": "Stage 1 Approved Merges Applied (reversible via jarvis.unmerge)",
        "auto_merge": False,
        "review_provenance": review_provenance or "manual",
        "csv_decision_summary": csv_summary,
        "approved_selection": selection,
        "approved_indices": chosen_indices,
        "requested_count": len(chosen_proposals),
        "applied_count": len(records),
        "skipped_overlapping_count": len(skipped_overlapping),
        "skipped_overlapping": skipped_overlapping,
        "graph_before": {
            "node_count": before_stats["node_count"],
            "edge_count": before_stats["edge_count"],
            "connected_components": before_comps,
        },
        "graph_after": {
            "node_count": after_stats["node_count"],
            "edge_count": after_stats["edge_count"],
            "connected_components": after_comps,
        },
        "unmerge_verification": unmerge_check,
        "applied_merges": applied_entries,
    }
    applied_report_path.parent.mkdir(parents=True, exist_ok=True)
    applied_report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def apply_approved_review_csv(
    review_csv_path: Path = DEFAULT_REVIEW_CSV,
    *,
    work_db: Path = DEFAULT_WORK_DB,
    backup_db: Path | None = None,
    proposals_cache_path: Path = DEFAULT_PROPOSALS_CACHE,
    proposals_report_path: Path = DEFAULT_PROPOSALS_REPORT,
    applied_report_path: Path = DEFAULT_APPLIED_REPORT,
    review_provenance: str | None = None,
    verify_unmerge: bool = True,
) -> dict[str, Any]:
    """Read approve/reject marks from the review CSV (UTF-8 or UTF-8 BOM) and apply ONLY approved merges reversibly."""
    if not review_csv_path.is_file():
        raise FileNotFoundError(f"Review CSV not found: {review_csv_path}")
    approved_indices: list[int] = []
    rejected_count = 0
    blank_count = 0
    total_rows = 0
    with review_csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            total_rows += 1
            dec = (row.get("decision") or "").strip().lower()
            if dec in {"approve", "approved", "yes", "y", "true", "1"}:
                approved_indices.append(int(row["index"]))
            elif dec in {"reject", "rejected", "no", "n", "false", "0"}:
                rejected_count += 1
            elif dec == "":
                blank_count += 1
            else:
                raise ValueError(
                    f"Unsupported decision {dec!r} in {review_csv_path}; expected approve/reject or blank"
                )
    approved_indices.sort()
    selection = ",".join(str(i) for i in approved_indices) if approved_indices else "none"
    return apply_approved_stage1_merges(
        selection,
        work_db=work_db,
        backup_db=backup_db,
        proposals_cache_path=proposals_cache_path,
        proposals_report_path=proposals_report_path,
        applied_report_path=applied_report_path,
        review_provenance=review_provenance,
        csv_summary={
            "total_rows": total_rows,
            "approved_rows": len(approved_indices),
            "rejected_rows": rejected_count,
            "blank_rows": blank_count,
        },
        verify_unmerge=verify_unmerge,
    )


def unmerge_stage1(
    target: str,
    *,
    work_db: Path = DEFAULT_WORK_DB,
) -> list[str]:
    """Revert a single merge_id or all active merges on the working copy DB."""
    jarvis = Jarvis(db_path=work_db, auto_merge=False)
    reverted_ids: list[str] = []
    try:
        if target.strip().lower() == "all":
            while any(not rec.reverted for rec in jarvis.graph.merge_history):
                rec = jarvis.unmerge(None)
                reverted_ids.append(rec.merge_id)
        else:
            rec = jarvis.unmerge(target.strip())
            reverted_ids.append(rec.merge_id)
        jarvis.flush(incremental=True)
    finally:
        jarvis.close()
    return reverted_ids


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Stage 1 Design B entity merge pipeline: "
            "0.55/0.20 preflight (--plan), DeepSeek dry-run (--judge), and reversible selective apply (--apply)."
        )
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--plan",
        action="store_true",
        help="Copy corpus.db and run local 0.55/0.20 filter only (0 API calls) to show candidate count and cost estimate",
    )
    mode.add_argument(
        "--judge",
        action="store_true",
        help="Run frozen DeepSeek v4.1 flash judge on surviving candidates in dry-run mode (auto_merge off)",
    )
    mode.add_argument(
        "--apply",
        type=str,
        default=None,
        help="Apply ONLY approved proposal indices (e.g. 'all' or '0,1,3-5') reversibly to the copy DB",
    )
    mode.add_argument(
        "--apply-csv",
        type=Path,
        default=None,
        help="Read 'approve'/'reject' marks from review CSV and apply ONLY approved rows reversibly",
    )
    mode.add_argument(
        "--unmerge",
        type=str,
        default=None,
        help="Revert a specific merge_id or 'all' active merges on the copy DB",
    )
    parser.add_argument("--source-db", type=Path, default=DEFAULT_SOURCE_DB)
    parser.add_argument("--work-db", type=Path, default=DEFAULT_WORK_DB)
    parser.add_argument("--backup-db", type=Path, default=DEFAULT_BACKUP_DB)
    parser.add_argument("--corpus-dir", type=Path, default=DEFAULT_CORPUS_DIR)
    parser.add_argument("--stage1-threshold", type=float, default=DEFAULT_DESIGN_B_STAGE1_THRESHOLD)
    parser.add_argument("--stage2-threshold", type=float, default=0.65)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--max-batches", type=int, default=None)
    parser.add_argument("--max-spend-inr", type=float, default=50.0)
    parser.add_argument("--provenance", type=str, default=None)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_arg_parser().parse_args(list(argv) if argv is not None else None)
    if args.apply is not None:
        report = apply_approved_stage1_merges(
            args.apply,
            work_db=args.work_db,
            backup_db=args.backup_db,
            review_provenance=args.provenance,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.apply_csv is not None:
        report = apply_approved_review_csv(
            args.apply_csv,
            work_db=args.work_db,
            backup_db=args.backup_db,
            review_provenance=args.provenance,
        )
        print(json.dumps(report, indent=2))
        return 0
    if args.unmerge is not None:
        reverted = unmerge_stage1(args.unmerge, work_db=args.work_db)
        print(json.dumps({"reverted_merge_ids": reverted}, indent=2))
        return 0
    if args.judge:
        report = run_stage1_judge_dry_run(
            work_db=args.work_db,
            corpus_dir=args.corpus_dir,
            stage1_threshold=args.stage1_threshold,
            stage2_threshold=args.stage2_threshold,
            judge_batch_size=args.batch_size,
            max_batches=args.max_batches,
            max_total_spend_inr=args.max_spend_inr,
        )
        print(json.dumps(report, indent=2))
        return 0

    report = run_stage1_preflight(
        source_db=args.source_db,
        work_db=args.work_db,
        corpus_dir=args.corpus_dir,
        stage1_threshold=args.stage1_threshold,
        stage2_threshold=args.stage2_threshold,
        judge_batch_size=args.batch_size,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
