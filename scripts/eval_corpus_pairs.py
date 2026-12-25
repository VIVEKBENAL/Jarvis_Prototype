"""Evaluate Phase 2 entity-merging models once on hand-labelled data/pairs_labelled.csv."""

from __future__ import annotations

import csv
import json
import os
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.merging import (
    BinaryMetrics,
    CrossEncoderScorer,
    LabeledPair,
    SentenceTransformerScorer,
    compute_binary_metrics,
    evaluate_two_stage_pipeline,
    select_precision_threshold,
    select_two_stage_thresholds,
)

_WHITESPACE_RE = re.compile(r"\s+")

DEFAULT_LABELLED_CSV = Path("data/pairs_labelled.csv")
DEFAULT_REPORT_PATH = Path("results/corpus_eval_report.json")
MIN_PRECISION_FLOOR = 0.90
MAX_SEQ_LEN_MPNET = 32
SPLIT_SEED = 42


@dataclass(frozen=True)
class CsvLoadResult:
    """Loaded rows, raw label counts, and valid LabeledPair instances after dropping blanks."""

    total_rows: int
    ones_count: int
    zeros_count: int
    blank_count: int
    pairs: list[LabeledPair]


def load_labelled_pairs_with_counts(csv_path: str | Path) -> CsvLoadResult:
    """Read a hand-labelled pair CSV, drop blank labels, and report 1/0/blank counts."""
    path = Path(csv_path)
    total_rows = 0
    ones_count = 0
    zeros_count = 0
    blank_count = 0
    pairs: list[LabeledPair] = []

    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            total_rows += 1
            raw_label = (row.get("label") or "").strip()
            if raw_label == "":
                blank_count += 1
                continue
            if raw_label not in {"0", "1"}:
                raise ValueError(
                    f"Row {idx} in {path} has invalid label {raw_label!r}; expected '', '0', or '1'."
                )
            term_a = (row.get("term_a") or row.get("node_a_label") or row.get("word1") or "").strip()
            term_b = (row.get("term_b") or row.get("node_b_label") or row.get("word2") or "").strip()
            if not term_a or not term_b:
                raise ValueError(f"Row {idx} in {path} is missing term columns")

            label = int(raw_label)
            if label == 1:
                ones_count += 1
            else:
                zeros_count += 1

            pairs.append(
                LabeledPair(
                    term_a=_WHITESPACE_RE.sub(" ", term_a.replace("_", " ").strip()),
                    term_b=_WHITESPACE_RE.sub(" ", term_b.replace("_", " ").strip()),
                    label=label,
                    relation_type="manual_pos" if label == 1 else "manual_neg",
                )
            )

    return CsvLoadResult(
        total_rows=total_rows,
        ones_count=ones_count,
        zeros_count=zeros_count,
        blank_count=blank_count,
        pairs=pairs,
    )


def stratified_half_split(
    pairs: list[LabeledPair], *, seed: int = SPLIT_SEED
) -> tuple[list[LabeledPair], list[LabeledPair]]:
    """Split pairs into tuning and test halves preserving the share of positives."""
    rng = random.Random(seed)
    pos = [p for p in pairs if p.label == 1]
    neg = [p for p in pairs if p.label == 0]
    rng.shuffle(pos)
    rng.shuffle(neg)

    # Alternate rounding direction if odd counts so total sizes remain within 1
    pos_mid = len(pos) // 2
    neg_mid = len(neg) - (len(neg) // 2) if (len(pos) % 2 == 1 and len(neg) % 2 == 1) else (len(neg) // 2)

    tuning = pos[:pos_mid] + neg[:neg_mid]
    test = pos[pos_mid:] + neg[neg_mid:]
    rng.shuffle(tuning)
    rng.shuffle(test)
    return tuning, test


def _metrics_dict(m: BinaryMetrics) -> dict[str, Any]:
    return {
        "threshold": m.threshold,
        "precision": round(m.precision, 4),
        "recall": round(m.recall, 4),
        "f1": round(m.f1, 4),
        "f05": round(m.f05, 4),
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
        "tn": m.tn,
        "predicted_pos": m.tp + m.fp,
        "support_pos": m.support_pos,
        "support_neg": m.support_neg,
    }


def _split_summary(pairs: list[LabeledPair]) -> dict[str, Any]:
    ones = sum(1 for p in pairs if p.label == 1)
    zeros = len(pairs) - ones
    return {
        "count": len(pairs),
        "ones": ones,
        "zeros": zeros,
        "positive_share": round(ones / len(pairs), 4) if pairs else 0.0,
    }


def run_evaluation(
    csv_path: Path = DEFAULT_LABELLED_CSV,
    report_path: Path = DEFAULT_REPORT_PATH,
    *,
    min_precision: float = MIN_PRECISION_FLOOR,
    seed: int = SPLIT_SEED,
) -> dict[str, Any]:
    """Tune thresholds on tuning half only, then evaluate all models once on test half."""
    loaded = load_labelled_pairs_with_counts(csv_path)
    tuning_pairs, test_pairs = stratified_half_split(loaded.pairs, seed=seed)

    tune_text_pairs = [(p.term_a, p.term_b) for p in tuning_pairs]
    test_text_pairs = [(p.term_a, p.term_b) for p in test_pairs]

    # Bi-encoder grid covers cosine thresholds 0.10..0.99
    bi_grid = [round(0.10 + 0.01 * i, 2) for i in range(90)]
    # Cross-encoder probability grid covers 0.02..0.98 cleanly
    ce_grid = [round(0.02 + 0.02 * i, 2) for i in range(49)]

    minilm_base = SentenceTransformerScorer("sentence-transformers/all-MiniLM-L6-v2", batch_size=256)
    entity_merger_10k = SentenceTransformerScorer("models/phase2/best_entity_merger", batch_size=256)
    mpnet_full = SentenceTransformerScorer("models/phase2/best_bi_encoder_full", batch_size=256)
    mpnet_full.model.max_seq_length = MAX_SEQ_LEN_MPNET
    cross_enc = CrossEncoderScorer("models/phase2/best_cross_encoder", batch_size=256)

    # 1. Tuning half ONLY: score and select thresholds
    tune_scores_base = minilm_base.score_pairs(tune_text_pairs)
    tune_m_base = select_precision_threshold(
        tuning_pairs, tune_scores_base, beta=0.5, min_precision=min_precision, candidate_thresholds=bi_grid
    )

    tune_scores_10k = entity_merger_10k.score_pairs(tune_text_pairs)
    tune_m_10k = select_precision_threshold(
        tuning_pairs, tune_scores_10k, beta=0.5, min_precision=min_precision, candidate_thresholds=bi_grid
    )

    tune_scores_mpnet = mpnet_full.score_pairs(tune_text_pairs)
    tune_m_mpnet = select_precision_threshold(
        tuning_pairs, tune_scores_mpnet, beta=0.5, min_precision=min_precision, candidate_thresholds=bi_grid
    )

    tune_scores_ce = cross_enc.score_pairs(tune_text_pairs)
    tune_m_ce_only = select_precision_threshold(
        tuning_pairs, tune_scores_ce, beta=0.5, min_precision=min_precision, candidate_thresholds=ce_grid
    )

    tau_bi, tau_ce, tune_m_two_stage = select_two_stage_thresholds(
        tuning_pairs,
        tune_scores_mpnet,
        tune_scores_ce,
        min_precision=min_precision,
        stage1_grid=[round(0.30 + 0.05 * i, 2) for i in range(12)],
        stage2_grid=ce_grid,
    )

    # 2. Test half: ONE-TIME evaluation using frozen tuning thresholds
    test_scores_base = minilm_base.score_pairs(test_text_pairs)
    test_m_base = compute_binary_metrics(test_pairs, test_scores_base, tune_m_base.threshold)

    test_scores_10k = entity_merger_10k.score_pairs(test_text_pairs)
    test_m_10k = compute_binary_metrics(test_pairs, test_scores_10k, tune_m_10k.threshold)

    test_scores_mpnet = mpnet_full.score_pairs(test_text_pairs)
    test_m_mpnet = compute_binary_metrics(test_pairs, test_scores_mpnet, tune_m_mpnet.threshold)

    test_scores_ce = cross_enc.score_pairs(test_text_pairs)
    test_m_ce_only = compute_binary_metrics(test_pairs, test_scores_ce, tune_m_ce_only.threshold)

    test_m_two_stage = evaluate_two_stage_pipeline(
        test_pairs, test_scores_mpnet, test_scores_ce, tau_bi, tau_ce
    )

    report = {
        "evaluation_note": (
            "Hand-labelled JARVIS corpus evaluation; thresholds chosen strictly on tuning half "
            f"(min_precision={min_precision:.2f} with F0.5 fallback), test half evaluated once."
        ),
        "dataset_counts": {
            "total_rows": loaded.total_rows,
            "ones": loaded.ones_count,
            "zeros": loaded.zeros_count,
            "blanks_dropped": loaded.blank_count,
            "kept_labelled_rows": len(loaded.pairs),
        },
        "splits": {
            "seed": seed,
            "tuning": _split_summary(tuning_pairs),
            "test": _split_summary(test_pairs),
        },
        "models": {
            "minilm_off_the_shelf_baseline": {
                "note": "Off-the-shelf all-MiniLM-L6-v2 (also selected the 150 high-similarity candidates)",
                "chosen_threshold_on_tuning": tune_m_base.threshold,
                "tuning_met_precision_floor": tune_m_base.precision >= min_precision,
                "tuning": _metrics_dict(tune_m_base),
                "test": _metrics_dict(test_m_base),
            },
            "best_entity_merger_10k_minilm": {
                "note": "Fine-tuned all-MiniLM-L6-v2 on 10k balanced WordNet pairs (OnlineContrastiveLoss)",
                "chosen_threshold_on_tuning": tune_m_10k.threshold,
                "tuning_met_precision_floor": tune_m_10k.precision >= min_precision,
                "tuning": _metrics_dict(tune_m_10k),
                "test": _metrics_dict(test_m_10k),
            },
            "best_bi_encoder_full_221k_mpnet": {
                "note": "Fine-tuned all-mpnet-base-v2 on 221k WordNet pairs (CosineSimilarityLoss)",
                "chosen_threshold_on_tuning": tune_m_mpnet.threshold,
                "tuning_met_precision_floor": tune_m_mpnet.precision >= min_precision,
                "tuning": _metrics_dict(tune_m_mpnet),
                "test": _metrics_dict(test_m_mpnet),
            },
            "two_stage_mpnet_plus_cross_encoder": {
                "note": "Stage-1 best_bi_encoder_full + Stage-2 best_cross_encoder (ms-marco-MiniLM-L-6-v2 fine-tuned)",
                "chosen_thresholds_on_tuning": {
                    "stage1_threshold": tau_bi,
                    "stage2_threshold": tau_ce,
                },
                "tuning_met_precision_floor": tune_m_two_stage.precision >= min_precision,
                "tuning": _metrics_dict(tune_m_two_stage),
                "test": _metrics_dict(test_m_two_stage),
            },
            "best_cross_encoder_standalone": {
                "note": "Standalone best_cross_encoder (ms-marco-MiniLM-L-6-v2 fine-tuned on Stage-1 hard negatives)",
                "chosen_threshold_on_tuning": tune_m_ce_only.threshold,
                "tuning_met_precision_floor": tune_m_ce_only.precision >= min_precision,
                "tuning": _metrics_dict(tune_m_ce_only),
                "test": _metrics_dict(test_m_ce_only),
            },
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_evaluation()
