"""Build the WordNet + SimLex-999 dataset and run the all-MiniLM-L6-v2 baseline."""

from __future__ import annotations

import json
import os
import random
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch

from jarvis.merging import (
    SentenceTransformerScorer,
    build_wordnet_dataset,
    compute_binary_metrics,
    load_simlex999,
    select_precision_threshold,
    spearman_correlation,
)

SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def main() -> None:
    set_seed(SEED)
    out_dir = Path("data/phase2")
    out_dir.mkdir(parents=True, exist_ok=True)

    simlex = load_simlex999()
    dataset = build_wordnet_dataset(
        seed=SEED,
        simlex_pair_keys=simlex.pair_keys,
        train_ratio=0.60,
        val_ratio=0.20,
        max_pos_per_split={"train": 4000, "val": 1000, "test": 1000},
        max_neg_ratio=1.5,
    )

    # Persist the exact fixed split to disk so fine-tuning uses the exact same pairs
    splits_payload = {
        "stats": dataset.stats,
        "train": [asdict(p) for p in dataset.train],
        "val": [asdict(p) for p in dataset.val],
        "test": [asdict(p) for p in dataset.test],
    }
    (out_dir / "wordnet_splits.json").write_text(
        json.dumps(splits_payload, indent=2), encoding="utf-8"
    )

    print("=== DATASET COUNTS (seed=42, word-disjoint, SimLex-999 excluded from train/val) ===")
    print(json.dumps(dataset.stats, indent=2))

    scorer = SentenceTransformerScorer("sentence-transformers/all-MiniLM-L6-v2")
    val_scores = scorer.score_pairs([(p.term_a, p.term_b) for p in dataset.val])
    test_scores = scorer.score_pairs([(p.term_a, p.term_b) for p in dataset.test])

    # Threshold sweep on validation set favoring precision (min_precision=0.85 and F0.5)
    sweep = {}
    for th in (0.50, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90):
        m = compute_binary_metrics(dataset.val, val_scores, th)
        sweep[f"{th:.2f}"] = {
            "precision": round(m.precision, 4),
            "recall": round(m.recall, 4),
            "f1": round(m.f1, 4),
            "f05": round(m.f05, 4),
            "tp": m.tp,
            "fp": m.fp,
            "fn": m.fn,
            "tn": m.tn,
        }

    val_best_f05 = select_precision_threshold(dataset.val, val_scores, beta=0.5, min_precision=None)
    val_best_p85 = select_precision_threshold(dataset.val, val_scores, beta=0.5, min_precision=0.85)

    test_at_f05 = compute_binary_metrics(dataset.test, test_scores, val_best_f05.threshold)
    test_at_p85 = compute_binary_metrics(dataset.test, test_scores, val_best_p85.threshold)

    # Evaluate on outside SimLex-999 benchmark
    simlex_scores_pred = scorer.score_pairs([(p.word1, p.word2) for p in simlex.pairs])
    simlex_human = [p.simlex999 for p in simlex.pairs]
    simlex_rho = spearman_correlation(simlex_human, simlex_scores_pred)

    simlex_bin_6 = simlex.to_labeled_pairs(similarity_threshold=6.0)
    simlex_bin_7 = simlex.to_labeled_pairs(similarity_threshold=7.0)
    simlex_m6_f05 = compute_binary_metrics(simlex_bin_6, simlex_scores_pred, val_best_f05.threshold)
    simlex_m6_p85 = compute_binary_metrics(simlex_bin_6, simlex_scores_pred, val_best_p85.threshold)
    simlex_m7_p85 = compute_binary_metrics(simlex_bin_7, simlex_scores_pred, val_best_p85.threshold)

    report = {
        "model": "sentence-transformers/all-MiniLM-L6-v2",
        "seed": SEED,
        "val_threshold_sweep": sweep,
        "val_selected_f05": asdict(val_best_f05),
        "val_selected_min_p85": asdict(val_best_p85),
        "wordnet_test_at_f05_threshold": asdict(test_at_f05),
        "wordnet_test_at_p85_threshold": asdict(test_at_p85),
        "simlex999": {
            "total_pairs": len(simlex.pairs),
            "spearman_rho": round(simlex_rho, 4),
            "pos_count_ge_6": sum(1 for p in simlex_bin_6 if p.label == 1),
            "pos_count_ge_7": sum(1 for p in simlex_bin_7 if p.label == 1),
            "binary_ge_6_at_f05_threshold": asdict(simlex_m6_f05),
            "binary_ge_6_at_p85_threshold": asdict(simlex_m6_p85),
            "binary_ge_7_at_p85_threshold": asdict(simlex_m7_p85),
        },
    }
    (out_dir / "baseline_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print("\n=== BASELINE EVALUATION REPORT ===")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
