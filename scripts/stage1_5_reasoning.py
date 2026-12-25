"""Stage 1.5 Step B runner: migrate a merged graph copy to v3, run symbolic reasoning, and export the 50-fact acceptance sample."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from jarvis.engine import Jarvis
from jarvis.graph import KnowledgeGraph
from jarvis.reasoning import (
    RULE_HAS_PROPERTY,
    RULE_IS_A,
    RULE_PART_OF,
    RULE_SYMMETRIC,
    ReasoningConfig,
    ReasoningEngine,
)
from jarvis.storage import SCHEMA_VERSION, SQLiteStorage

DEFAULT_SOURCE_DB = Path("data/corpus_stage1_copy.db")
DEFAULT_WORK_DB = Path("data/corpus_stage1_reasoning.db")
DEFAULT_JSON_REPORT = Path("results/stage1_5_reasoning_sample.json")
DEFAULT_MD_REPORT = Path("results/stage1_5_acceptance_sample.md")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_acceptance_sample(
    engine: ReasoningEngine,
    *,
    sample_size: int = 50,
    seed: int = 42,
    corpus_dir: Path | None = Path("data/corpus"),
) -> list[dict[str, Any]]:
    """Build deterministic sample including ALL PART_OF and HAS_PROPERTY derived facts plus random IS_A/SYMMETRIC."""
    all_facts = list(engine.graph.derived_facts.values())
    all_facts.sort(key=lambda d: (d.rule, d.depth, -d.confidence, d.subject, d.relation, d.object))

    mandatory = [
        d for d in all_facts if d.rule in {RULE_PART_OF, RULE_HAS_PROPERTY}
    ]
    remainder_pool = [
        d for d in all_facts if d.rule not in {RULE_PART_OF, RULE_HAS_PROPERTY}
    ]

    rng = random.Random(seed)
    need_extra = max(0, sample_size - len(mandatory))
    if need_extra >= len(remainder_pool):
        sampled_extra = list(remainder_pool)
    else:
        sampled_extra = rng.sample(remainder_pool, need_extra)
        sampled_extra.sort(key=lambda d: (d.rule, d.depth, d.subject, d.relation, d.object))

    selected = mandatory + sampled_extra
    if len(selected) > sample_size:
        # Preserve mandatory rows first if sample_size were ever smaller than mandatory
        selected = selected[:sample_size]

    entries: list[dict[str, Any]] = []
    for idx, df in enumerate(selected, start=1):
        exp = engine.explain(df, corpus_dir=corpus_dir)
        entries.append(
            {
                "index": idx,
                "rule": df.rule,
                "depth": df.depth,
                "confidence": round(df.confidence, 6),
                "fact": {
                    "subject": exp.subject_label,
                    "relation": df.relation,
                    "object": exp.object_label,
                    "subject_id": df.subject,
                    "object_id": df.object,
                },
                "chain_formatted": exp.formatted,
                "source_edges": [
                    {
                        "edge_key": list(item["edge_key"]),
                        "subject": item["subject_label"],
                        "relation": item["relation"],
                        "object": item["object_label"],
                        "source_texts": item["source_texts"],
                        "confidence": round(float(item["confidence"]), 6),
                    }
                    for item in exp.source_sentences
                ],
                "user_verdict": None,
            }
        )
    return entries


def _compute_accuracy_by_rule(sample: list[dict[str, Any]]) -> dict[str, Any]:
    per_rule: dict[str, dict[str, Any]] = {}
    total = 0
    total_true = 0
    for item in sample:
        rule = str(item["rule"])
        verdict = item.get("user_verdict")
        bucket = per_rule.setdefault(rule, {"true": 0, "false": 0, "total": 0})
        if verdict is True:
            bucket["true"] += 1
            total_true += 1
            total += 1
            bucket["total"] += 1
        elif verdict is False:
            bucket["false"] += 1
            total += 1
            bucket["total"] += 1
    for bucket in per_rule.values():
        bucket["accuracy"] = (
            round(bucket["true"] / bucket["total"], 4) if bucket["total"] else None
        )
    return {
        "total": total,
        "true": total_true,
        "false": total - total_true,
        "overall_accuracy": round(total_true / total, 4) if total else None,
        "per_rule": per_rule,
    }


def _render_markdown(report: dict[str, Any]) -> str:
    lines: list[str] = [
        "# Stage 1.5 Symbolic Reasoning v0.1 — 50-Fact Acceptance Sample",
        "",
        "- **Database copy used**: `data/corpus_stage1_reasoning.db` (copied from `data/corpus_stage1_copy.db`; `data/corpus.db` and `data/corpus_stage1_copy.db` untouched)",
        f"- **Schema version**: `{report['schema_version']}`",
        f"- **Total derived facts (initial run)**: `{report['derived_count']}`",
        f"- **Counts by rule**: {report['counts_by_rule']}",
        f"- **Depth breakdown**: {report['counts_by_depth']}",
        f"- **Overrides blocked**: `{report['override_count']}` | **Conflicts**: `{report['conflict_count']}`",
        f"- **Reasoning runtime**: `{report['elapsed_seconds']:.4f}s` (0 LLM calls)",
        f"- **Sample composition (`n={len(report['sample'])}`, `seed={report['sample_seed']}`)**: {report['sample_counts_by_rule']} — includes ALL `{report['counts_by_rule'].get(RULE_PART_OF, 0)}` `PART_OF` facts and ALL `{report['counts_by_rule'].get(RULE_HAS_PROPERTY, 0)}` inherited `HAS_PROPERTY` facts.",
        "",
    ]

    acc = report.get("acceptance_summary")
    if acc:
        lines.extend(
            [
                "## Recorded Acceptance Verdicts",
                "",
                f"- **Review provenance**: {report.get('review_note', 'Reviewed assisted by AI, not completely hand-checked')}",
                f"- **Overall sample accuracy**: **{acc['true']} / {acc['total']}** (`{acc['overall_accuracy']:.1%}`), `FALSE = {report.get('false_indices', [])}`",
                "",
                "| Rule | True | False | Total | Accuracy |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for rule_name, row in acc["per_rule"].items():
            pct = f"{row['accuracy']:.1%}" if row["accuracy"] is not None else "n/a"
            lines.append(
                f"| `{rule_name}` | {row['true']} | {row['false']} | {row['total']} | `{pct}` |"
            )
        lines.append("")

    post = report.get("post_premise_removal")
    if post:
        rem = post["removed_edge"]
        lines.extend(
            [
                "## Post-Premise Removal Recompute (Reasoning Copy Only)",
                "",
                f"- **Removed edge on `data/corpus_stage1_reasoning.db`**: `({rem[0]}, {rem[1]}, {rem[2]})` (`source_db_unchanged={post['source_db_unchanged']}`)",
                f"- **Invalidated immediately before recompute**: `{post['invalidated_immediately']}`",
                f"- **New derived facts total**: **`{post['derived_count']}`** (down from `{report['derived_count']}`, runtime `{post['elapsed_seconds']:.4f}s`)",
                f"- **New counts by rule**: {post['counts_by_rule']}",
                f"- **Removed derived facts**: {[list(x) for x in post['removed_derived_keys']]}",
                "",
            ]
        )

    if not acc:
        lines.extend(["Please mark each item `TRUE` or `FALSE`.", ""])

    for item in report["sample"]:
        f = item["fact"]
        v = item.get("user_verdict")
        verdict_badge = "[TRUE]" if v is True else ("[FALSE]" if v is False else "[   ]")
        lines.append(
            f"### {item['index']}. `{f['subject']} --[{f['relation']}]--> {f['object']}` "
            f"| Rule: `{item['rule']}` | Depth: `{item['depth']}` | Conf: `{item['confidence']:.3f}` | Verdict: `{verdict_badge}`"
        )
        lines.append("```text")
        lines.append(item["chain_formatted"])
        lines.append("```")
        lines.append("")
    return "\n".join(lines)


def run_stage1_5(
    *,
    source_db: Path = DEFAULT_SOURCE_DB,
    work_db: Path = DEFAULT_WORK_DB,
    json_out: Path = DEFAULT_JSON_REPORT,
    md_out: Path = DEFAULT_MD_REPORT,
    sample_size: int = 50,
    seed: int = 42,
) -> dict[str, Any]:
    if not source_db.exists():
        raise FileNotFoundError(f"Source merged DB not found: {source_db}")

    src_hash_before = _sha256(source_db)
    work_db.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source_db, work_db)

    with SQLiteStorage(work_db) as storage:
        pre_meta = storage.read_metadata()
        pre_ver = pre_meta.get("schema_version")
        migrated_ver = storage.migrate()

    with Jarvis(db_path=work_db, reasoning_config=ReasoningConfig(), llm_client=None) as jarvis:
        run_res = jarvis.reason()
        save_stats = jarvis.flush()
        graph_stats = jarvis.stats()

        reloaded = KnowledgeGraph.load(work_db)
        roundtrip_match = (
            len(reloaded.derived_facts) == run_res.derived_count
            and len(reloaded.inference_conflicts) == run_res.conflict_count
        )
        sample = build_acceptance_sample(
            jarvis.reasoning_engine, sample_size=sample_size, seed=seed
        )

    depth_counts = dict(sorted(Counter(df.depth for df in reloaded.derived_facts.values()).items()))
    sample_rule_counts = dict(Counter(item["rule"] for item in sample))
    src_hash_after = _sha256(source_db)
    if src_hash_before != src_hash_after:
        raise RuntimeError("Source database checksum changed unexpectedly!")

    report: dict[str, Any] = {
        "source_db": "data/corpus_stage1_copy.db",
        "work_db": "data/corpus_stage1_reasoning.db",
        "source_db_unchanged": src_hash_before == src_hash_after,
        "migrated_from_version": pre_ver,
        "schema_version": migrated_ver,
        "expected_schema_version": SCHEMA_VERSION,
        "graph_stats": graph_stats,
        "derived_count": run_res.derived_count,
        "counts_by_rule": run_res.counts_by_rule,
        "counts_by_depth": {str(k): v for k, v in depth_counts.items()},
        "conflict_count": run_res.conflict_count,
        "override_count": run_res.override_count,
        "truncated": run_res.truncated,
        "elapsed_seconds": run_res.elapsed_seconds,
        "roundtrip_persistence_ok": roundtrip_match,
        "save_mode": save_stats.mode if save_stats is not None else None,
        "llm_calls": 0,
        "config": ReasoningConfig().to_dict(),
        "conflicts": [
            {
                "subject": c.subject,
                "relation": c.relation,
                "object": c.object,
                "reason": c.reason,
                "resolution": c.resolution,
                "conflicting_facts": c.conflicting_facts,
            }
            for c in reloaded.inference_conflicts
        ],
        "sample_seed": seed,
        "sample_size": len(sample),
        "sample_counts_by_rule": sample_rule_counts,
        "sample": sample,
    }

    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def finalize_acceptance(
    *,
    source_db: Path = DEFAULT_SOURCE_DB,
    work_db: Path = DEFAULT_WORK_DB,
    json_out: Path = DEFAULT_JSON_REPORT,
    md_out: Path = DEFAULT_MD_REPORT,
    false_indices: set[int] = frozenset({3, 4, 5, 8, 16, 36, 50}),
    remove_edge_triple: tuple[str, str, str] = (
        "non-volatile memory",
        "is_a",
        "semiconductor memory",
    ),
    review_note: str = "Reviewed assisted by AI, not completely hand-checked",
) -> dict[str, Any]:
    """Record sample verdicts, remove bad premise edge on reasoning copy only, and recompute."""
    if not json_out.exists():
        raise FileNotFoundError(f"Expected initial sample report at {json_out}")
    report = json.loads(json_out.read_text(encoding="utf-8"))

    for item in report["sample"]:
        idx = int(item["index"])
        item["user_verdict"] = idx not in false_indices

    report["false_indices"] = sorted(false_indices)
    report["review_note"] = review_note
    report["acceptance_summary"] = _compute_accuracy_by_rule(report["sample"])

    src_hash_before = _sha256(source_db)
    with Jarvis(db_path=work_db, reasoning_config=ReasoningConfig(), llm_client=None) as jarvis:
        before_derived_keys = set(jarvis.graph.derived_facts.keys())
        before_count = len(jarvis.graph.derived_facts)
        removed = jarvis.graph.remove_edge(*remove_edge_triple)
        if removed is None:
            raise ValueError(f"Edge not found on {work_db}: {remove_edge_triple}")
        invalidated_now = before_count - len(jarvis.graph.derived_facts)
        res_after = jarvis.reason()
        jarvis.flush()
        after_stats = jarvis.stats()
        after_derived_keys = set(jarvis.graph.derived_facts.keys())

    reloaded = KnowledgeGraph.load(work_db)
    roundtrip_ok = len(reloaded.derived_facts) == res_after.derived_count
    depth_counts = dict(
        sorted(Counter(df.depth for df in reloaded.derived_facts.values()).items())
    )
    src_hash_after = _sha256(source_db)
    if src_hash_before != src_hash_after:
        raise RuntimeError("Source database checksum changed unexpectedly!")

    removed_derived_keys = sorted(before_derived_keys - after_derived_keys)
    report["post_premise_removal"] = {
        "removed_edge": list(remove_edge_triple),
        "source_db_unchanged": src_hash_before == src_hash_after,
        "invalidated_immediately": invalidated_now,
        "node_count": after_stats["node_count"],
        "edge_count": after_stats["edge_count"],
        "derived_count": res_after.derived_count,
        "counts_by_rule": res_after.counts_by_rule,
        "counts_by_depth": {str(k): v for k, v in depth_counts.items()},
        "elapsed_seconds": res_after.elapsed_seconds,
        "conflict_count": res_after.conflict_count,
        "override_count": res_after.override_count,
        "roundtrip_persistence_ok": roundtrip_ok,
        "removed_derived_keys": [list(k) for k in removed_derived_keys],
    }

    json_out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    md_out.write_text(_render_markdown(report), encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-db", type=Path, default=DEFAULT_SOURCE_DB)
    parser.add_argument("--work-db", type=Path, default=DEFAULT_WORK_DB)
    parser.add_argument("--json-out", type=Path, default=DEFAULT_JSON_REPORT)
    parser.add_argument("--md-out", type=Path, default=DEFAULT_MD_REPORT)
    parser.add_argument("--sample-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--finalize", action="store_true")
    parser.add_argument("--false-indices", type=str, default="3,4,5,8,16,36,50")
    args = parser.parse_args()

    if args.finalize:
        false_set = {int(x.strip()) for x in args.false_indices.split(",") if x.strip()}
        report = finalize_acceptance(
            source_db=args.source_db,
            work_db=args.work_db,
            json_out=args.json_out,
            md_out=args.md_out,
            false_indices=false_set,
        )
        acc = report["acceptance_summary"]
        post = report["post_premise_removal"]
        print(f"Sample verdict total: {acc['true']}/{acc['total']} ({acc['overall_accuracy']:.1%})")
        print(f"Per rule: {acc['per_rule']}")
        print(
            f"Post-removal ({post['removed_edge']}): edges={post['edge_count']}, "
            f"derived={post['derived_count']} (invalidated immediately={post['invalidated_immediately']}), "
            f"by_rule={post['counts_by_rule']}, elapsed={post['elapsed_seconds']:.4f}s, "
            f"roundtrip_ok={post['roundtrip_persistence_ok']}"
        )
        print(f"Removed derived facts ({len(post['removed_derived_keys'])}): {post['removed_derived_keys']}")
        return

    report = run_stage1_5(
        source_db=args.source_db,
        work_db=args.work_db,
        json_out=args.json_out,
        md_out=args.md_out,
        sample_size=args.sample_size,
        seed=args.seed,
    )
    print(f"Schema migrated: v{report['migrated_from_version']} -> v{report['schema_version']}")
    print(f"Nodes: {report['graph_stats']['node_count']}, Stored edges: {report['graph_stats']['edge_count']}")
    print(f"Derived facts: {report['derived_count']} in {report['elapsed_seconds']:.4f}s")
    print(f"By rule: {report['counts_by_rule']}")
    print(f"By depth: {report['counts_by_depth']}")
    print(f"Overrides: {report['override_count']}, Conflicts: {report['conflict_count']}")
    print(f"Round-trip persistence OK: {report['roundtrip_persistence_ok']}")
    print(f"Sample ({report['sample_size']} facts) by rule: {report['sample_counts_by_rule']}")


if __name__ == "__main__":
    main()
