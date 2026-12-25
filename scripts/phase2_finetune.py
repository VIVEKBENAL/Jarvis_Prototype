"""Validation-only model selection, 3-seed fine-tuning, and one-time test evaluation for Phase 2."""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

import numpy as np
import torch
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    CosineSimilarityLoss,
    OnlineContrastiveLoss,
)

from jarvis.merging import (
    BinaryMetrics,
    LabeledPair,
    SentenceTransformerScorer,
    base_rate_adjusted_precision,
    compute_binary_metrics,
    load_simlex999,
    select_precision_threshold,
    spearman_correlation,
)

BASE_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
PRECISION_FLOOR = 0.90
SEEDS = (42, 43, 44)
BATCH_SIZE = 64
LEARNING_RATE = 2e-5
MAX_EPOCHS = 4


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _score_pairs_with_model(
    model: SentenceTransformer, pairs: list[LabeledPair], batch_size: int = 256
) -> list[float]:
    if not pairs:
        return []
    unique_terms = list(dict.fromkeys(t for p in pairs for t in (p.term_a, p.term_b)))
    model.eval()
    with torch.no_grad():
        embeddings = model.encode(
            unique_terms,
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
    idx = {term: i for i, term in enumerate(unique_terms)}
    return [float((embeddings[idx[p.term_a]] * embeddings[idx[p.term_b]]).sum()) for p in pairs]


def _make_loss(model: SentenceTransformer, loss_name: str, margin: float) -> torch.nn.Module:
    if loss_name == "OnlineContrastiveLoss":
        return OnlineContrastiveLoss(model=model, margin=margin)
    if loss_name == "CosineSimilarityLoss":
        return CosineSimilarityLoss(model=model)
    raise ValueError(f"Unsupported loss: {loss_name}")


def train_and_eval_val_per_epoch(
    train_pairs: list[LabeledPair],
    val_pairs: list[LabeledPair],
    *,
    loss_name: str,
    margin: float,
    epochs: int,
    seed: int,
    save_dir: Path,
    batch_size: int = BATCH_SIZE,
    lr: float = LEARNING_RATE,
) -> list[dict[str, Any]]:
    """Train on train_pairs and evaluate STRICTLY on val_pairs after each epoch."""
    set_seed(seed)
    model = SentenceTransformer(BASE_MODEL)
    loss_fn = _make_loss(model, loss_name, margin)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)

    total_steps = max(1, math.ceil(len(train_pairs) / batch_size) * epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    epoch_logs: list[dict[str, Any]] = []
    rng = random.Random(seed)
    if save_dir.exists():
        shutil.rmtree(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        indices = list(range(len(train_pairs)))
        rng.shuffle(indices)

        model.train()
        running_loss = 0.0
        steps_in_epoch = 0

        for start in range(0, len(indices), batch_size):
            batch_idx = indices[start : start + batch_size]
            batch = [train_pairs[i] for i in batch_idx]
            f1 = {
                k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
                for k, v in model.preprocess([p.term_a for p in batch]).items()
            }
            f2 = {
                k: (v.to(model.device) if isinstance(v, torch.Tensor) else v)
                for k, v in model.preprocess([p.term_b for p in batch]).items()
            }
            labels = torch.tensor(
                [float(p.label) for p in batch],
                dtype=torch.float,
                device=model.device,
            )

            optimizer.zero_grad()
            loss = loss_fn([f1, f2], labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            running_loss += float(loss.item())
            steps_in_epoch += 1

        elapsed = time.perf_counter() - t0
        val_scores = _score_pairs_with_model(model, val_pairs)
        val_metrics = select_precision_threshold(
            val_pairs, val_scores, beta=0.5, min_precision=PRECISION_FLOOR
        )
        ckpt_dir = save_dir / f"epoch_{epoch}"
        model.save(str(ckpt_dir))

        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": running_loss / max(1, steps_in_epoch),
                "elapsed_sec": round(elapsed, 2),
                "checkpoint_dir": str(ckpt_dir),
                "val_met_precision_floor": val_metrics.precision >= PRECISION_FLOOR,
                "val_metrics": asdict(val_metrics),
            }
        )
        print(
            f"  [{loss_name} margin={margin} seed={seed} ep={epoch}] "
            f"loss={running_loss / max(1, steps_in_epoch):.4f} "
            f"val_P={val_metrics.precision:.4f} val_R={val_metrics.recall:.4f} "
            f"val_F1={val_metrics.f1:.4f} th={val_metrics.threshold:.2f} ({elapsed:.1f}s)"
        )

    return epoch_logs


def _metric_summary(m: BinaryMetrics) -> dict[str, Any]:
    return {
        "threshold": m.threshold,
        "precision": round(m.precision, 4),
        "recall": round(m.recall, 4),
        "f1": round(m.f1, 4),
        "f05": round(m.f05, 4),
        "precision_at_1_in_20": round(base_rate_adjusted_precision(m, 0.05), 4),
        "tp": m.tp,
        "fp": m.fp,
        "fn": m.fn,
        "tn": m.tn,
        "false_merge_by_type": m.false_merge_by_type,
        "neg_counts_by_type": m.neg_counts_by_type,
    }


def _aggregate_spread(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary: dict[str, Any] = {}
    for key in ("precision", "recall", "f1", "f05", "precision_at_1_in_20", "threshold"):
        vals = [float(r[key]) for r in rows]
        summary[key] = {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals, ddof=0)), 4),
            "min": round(float(min(vals)), 4),
            "max": round(float(max(vals)), 4),
        }
    return summary


def main() -> None:
    splits_path = Path("data/phase2/wordnet_splits.json")
    raw_splits = json.loads(splits_path.read_text(encoding="utf-8"))
    train_pairs = [LabeledPair(**row) for row in raw_splits["train"]]
    val_pairs = [LabeledPair(**row) for row in raw_splits["val"]]

    print(f"Device: {'cuda (' + torch.cuda.get_device_name(0) + ')' if torch.cuda.is_available() else 'cpu'}")
    print(f"Precision floor on val: {PRECISION_FLOOR:.2f}")

    # ------------------------------------------------------------------
    # STAGE 1: Choose loss, margin, and epochs STRICTLY on val ONLY
    # ------------------------------------------------------------------
    search_root = Path("models/phase2/val_search")
    if search_root.exists():
        shutil.rmtree(search_root)

    # Rule 1: Use OnlineContrastiveLoss first, then check alternatives strictly on val
    candidate_configs = [
        ("OnlineContrastiveLoss", 0.5),
        ("OnlineContrastiveLoss", 0.7),
        ("CosineSimilarityLoss", 0.0),
    ]

    val_search_results: list[dict[str, Any]] = []
    for loss_name, margin in candidate_configs:
        tag = f"{loss_name}_m{margin}"
        print(f"\n--- Val search: {tag} (seed={SEEDS[0]}) ---")
        logs = train_and_eval_val_per_epoch(
            train_pairs,
            val_pairs,
            loss_name=loss_name,
            margin=margin,
            epochs=MAX_EPOCHS,
            seed=SEEDS[0],
            save_dir=search_root / tag,
        )
        for entry in logs:
            val_search_results.append(
                {
                    "loss_name": loss_name,
                    "margin": margin,
                    "epoch": entry["epoch"],
                    "train_loss": entry["train_loss"],
                    "elapsed_sec": entry["elapsed_sec"],
                    "checkpoint_dir": entry["checkpoint_dir"],
                    "val_met_precision_floor": entry["val_met_precision_floor"],
                    "val_metrics": entry["val_metrics"],
                }
            )

    def _val_rank_key(item: dict[str, Any]) -> tuple[int, float, float, float, int]:
        m = item["val_metrics"]
        met = 1 if item["val_met_precision_floor"] else 0
        # Among configs meeting val precision >= 0.90, maximize val recall/F1;
        # prefer OnlineContrastiveLoss on exact ties per Rule 1.
        is_ocl = 1 if item["loss_name"] == "OnlineContrastiveLoss" else 0
        return (met, float(m["recall"]), float(m["f1"]), float(m["precision"]), is_ocl)

    best_val_cfg = max(val_search_results, key=_val_rank_key)
    chosen_loss = str(best_val_cfg["loss_name"])
    chosen_margin = float(best_val_cfg["margin"])
    chosen_epochs = int(best_val_cfg["epoch"])
    print(
        f"\n=== VAL-SELECTED CONFIG: loss={chosen_loss}, margin={chosen_margin}, "
        f"epochs={chosen_epochs}, val_P={best_val_cfg['val_metrics']['precision']:.4f}, "
        f"val_R={best_val_cfg['val_metrics']['recall']:.4f} ==="
    )

    # ------------------------------------------------------------------
    # STAGE 2: Train 3 seeds with the val-selected configuration
    # ------------------------------------------------------------------
    seed_runs: list[dict[str, Any]] = []
    seed_models_root = Path("models/phase2/seeds")
    if seed_models_root.exists():
        shutil.rmtree(seed_models_root)

    for seed in SEEDS:
        print(f"\n--- Training final config for seed={seed} ---")
        if seed == SEEDS[0]:
            # Exact same seed/config as Stage 1 -> copy its exact val-selected checkpoint
            best_ckpt = Path(best_val_cfg["checkpoint_dir"])
            dest_dir = seed_models_root / f"seed_{seed}"
            shutil.copytree(best_ckpt, dest_dir)
            val_metrics_dict = best_val_cfg["val_metrics"]
            elapsed_total = sum(
                r["elapsed_sec"]
                for r in val_search_results
                if r["loss_name"] == chosen_loss
                and r["margin"] == chosen_margin
                and r["epoch"] <= chosen_epochs
            )
            seed_runs.append(
                {
                    "seed": seed,
                    "model_dir": str(dest_dir),
                    "elapsed_sec": round(elapsed_total, 2),
                    "val_threshold": float(val_metrics_dict["threshold"]),
                    "val_metrics": val_metrics_dict,
                }
            )
        else:
            logs = train_and_eval_val_per_epoch(
                train_pairs,
                val_pairs,
                loss_name=chosen_loss,
                margin=chosen_margin,
                epochs=chosen_epochs,
                seed=seed,
                save_dir=seed_models_root / f"seed_{seed}_epochs",
            )
            final_entry = logs[-1]
            dest_dir = seed_models_root / f"seed_{seed}"
            shutil.copytree(final_entry["checkpoint_dir"], dest_dir)
            shutil.rmtree(seed_models_root / f"seed_{seed}_epochs")
            seed_runs.append(
                {
                    "seed": seed,
                    "model_dir": str(dest_dir),
                    "elapsed_sec": round(sum(e["elapsed_sec"] for e in logs), 2),
                    "val_threshold": float(final_entry["val_metrics"]["threshold"]),
                    "val_metrics": final_entry["val_metrics"],
                }
            )

    # Save best-val seed model to models/phase2/best_entity_merger
    best_seed_run = max(
        seed_runs,
        key=lambda r: (
            1 if float(r["val_metrics"]["precision"]) >= PRECISION_FLOOR else 0,
            float(r["val_metrics"]["recall"]),
            float(r["val_metrics"]["f1"]),
        ),
    )
    best_export_dir = Path("models/phase2/best_entity_merger")
    if best_export_dir.exists():
        shutil.rmtree(best_export_dir)
    shutil.copytree(best_seed_run["model_dir"], best_export_dir)

    # Clean temporary search checkpoints to keep disk tidy
    shutil.rmtree(search_root, ignore_errors=True)

    # ------------------------------------------------------------------
    # STAGE 3: ONE-TIME evaluation on held-out test and outside SimLex-999
    # ------------------------------------------------------------------
    print("\n=== ONE-TIME EVALUATION ON HELD-OUT TEST AND OUTSIDE SIMLEX-999 ===")
    test_pairs = [LabeledPair(**row) for row in raw_splits["test"]]
    simlex = load_simlex999()
    simlex_bin_6 = simlex.to_labeled_pairs(similarity_threshold=6.0)
    simlex_bin_7 = simlex.to_labeled_pairs(similarity_threshold=7.0)
    simlex_human = [p.simlex999 for p in simlex.pairs]

    # Baseline at exact same val min_precision=0.90 floor
    baseline_scorer = SentenceTransformerScorer(BASE_MODEL)
    base_val_scores = baseline_scorer.score_pairs([(p.term_a, p.term_b) for p in val_pairs])
    base_val_m = select_precision_threshold(
        val_pairs, base_val_scores, beta=0.5, min_precision=PRECISION_FLOOR
    )
    base_test_scores = baseline_scorer.score_pairs([(p.term_a, p.term_b) for p in test_pairs])
    base_test_m = compute_binary_metrics(test_pairs, base_test_scores, base_val_m.threshold)

    base_simlex_scores = baseline_scorer.score_pairs([(p.word1, p.word2) for p in simlex.pairs])
    base_simlex_rho = spearman_correlation(simlex_human, base_simlex_scores)
    base_simlex_6 = compute_binary_metrics(simlex_bin_6, base_simlex_scores, base_val_m.threshold)
    base_simlex_7 = compute_binary_metrics(simlex_bin_7, base_simlex_scores, base_val_m.threshold)

    finetuned_test_runs: list[dict[str, Any]] = []
    finetuned_simlex6_runs: list[dict[str, Any]] = []
    finetuned_simlex_rhos: list[float] = []

    for run in seed_runs:
        scorer = SentenceTransformerScorer(run["model_dir"])
        th = float(run["val_threshold"])

        t_scores = scorer.score_pairs([(p.term_a, p.term_b) for p in test_pairs])
        t_m = compute_binary_metrics(test_pairs, t_scores, th)
        t_summary = _metric_summary(t_m)
        t_summary["seed"] = run["seed"]
        t_summary["val_precision"] = round(float(run["val_metrics"]["precision"]), 4)
        t_summary["val_recall"] = round(float(run["val_metrics"]["recall"]), 4)
        finetuned_test_runs.append(t_summary)

        s_scores = scorer.score_pairs([(p.word1, p.word2) for p in simlex.pairs])
        s_rho = spearman_correlation(simlex_human, s_scores)
        s_m6 = compute_binary_metrics(simlex_bin_6, s_scores, th)
        s_summary = _metric_summary(s_m6)
        s_summary["seed"] = run["seed"]
        s_summary["spearman_rho"] = round(s_rho, 4)
        finetuned_simlex6_runs.append(s_summary)
        finetuned_simlex_rhos.append(s_rho)

    report = {
        "precision_floor_val": PRECISION_FLOOR,
        "val_search": [
            {k: v for k, v in r.items() if k != "checkpoint_dir"}
            for r in val_search_results
        ],
        "selected_config": {
            "loss": chosen_loss,
            "margin": chosen_margin,
            "epochs": chosen_epochs,
            "best_val_seed": best_seed_run["seed"],
            "exported_model_name": "best_entity_merger",
            "selected_on": "val",
        },
        "baseline": {
            "model": BASE_MODEL,
            "val": _metric_summary(base_val_m),
            "wordnet_test": _metric_summary(base_test_m),
            "simlex999": {
                "spearman_rho": round(base_simlex_rho, 4),
                "binary_ge_6": _metric_summary(base_simlex_6),
                "binary_ge_7": _metric_summary(base_simlex_7),
            },
        },
        "finetuned_3seeds": {
            "seeds": list(SEEDS),
            "per_seed_wordnet_test": finetuned_test_runs,
            "wordnet_test_spread": _aggregate_spread(finetuned_test_runs),
            "per_seed_simlex999_ge_6": finetuned_simlex6_runs,
            "simlex999_ge_6_spread": _aggregate_spread(finetuned_simlex6_runs),
            "simlex999_spearman_rho": {
                "mean": round(float(np.mean(finetuned_simlex_rhos)), 4),
                "std": round(float(np.std(finetuned_simlex_rhos, ddof=0)), 4),
                "min": round(float(min(finetuned_simlex_rhos)), 4),
                "max": round(float(max(finetuned_simlex_rhos)), 4),
            },
        },
    }

    report_path = Path("data/phase2/finetune_report.json")
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
