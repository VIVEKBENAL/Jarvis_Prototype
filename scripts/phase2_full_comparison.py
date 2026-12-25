"""Val-only Phase 2 comparison on full ~221k train pool: MiniLM vs MPNet, Cosine vs MNRL, + Cross-Encoder."""

from __future__ import annotations

import argparse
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
import torch.nn.functional as F
from sentence_transformers import CrossEncoder, SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    CosineSimilarityLoss,
    MultipleNegativesRankingLoss,
)

from jarvis.merging import (
    BinaryMetrics,
    CrossEncoderScorer,
    LabeledPair,
    SentenceTransformerScorer,
    base_rate_adjusted_precision,
    compute_binary_metrics,
    evaluate_two_stage_pipeline,
    load_simlex999,
    select_precision_threshold,
    select_two_stage_thresholds,
    spearman_correlation,
)

MINILM_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
MPNET_MODEL = "sentence-transformers/all-mpnet-base-v2"
CROSS_ENCODER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"

PRECISION_FLOOR = 0.90
SEED = 42
BI_EPOCHS = 2
CE_EPOCHS = 4
LR = 2e-5
CE_LR = 3e-5
MAX_SEQ_LEN = 32

STATE_PATH = Path("data/phase2/full_comparison_state.json")
MODELS_ROOT = Path("models/phase2/full_comparison")


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _metric_dict(m: BinaryMetrics) -> dict[str, Any]:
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


def _score_bi_pairs(
    model: SentenceTransformer, pairs: list[LabeledPair], batch_size: int = 512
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


def _score_ce_pairs(
    ce: CrossEncoder, pairs: list[LabeledPair], batch_size: int = 512
) -> list[float]:
    if not pairs:
        return []
    ce.model.eval()
    preds = ce.predict(
        [(p.term_a, p.term_b) for p in pairs],
        batch_size=batch_size,
        activation_fn=torch.nn.Sigmoid(),
        show_progress_bar=False,
        convert_to_numpy=True,
    )
    return [float(x) for x in preds]


def _build_hard_negative_index(
    train_pairs: list[LabeledPair],
) -> tuple[list[LabeledPair], dict[str, list[str]], list[str]]:
    neg_priority = {"antonym": 0, "hypernym": 1, "sibling": 2}
    pos_pairs = [p for p in train_pairs if p.label == 1]
    neg_pairs = [p for p in train_pairs if p.label == 0]
    neg_pairs.sort(key=lambda p: (neg_priority.get(p.relation_type, 9), p.term_a, p.term_b))

    hard_by_term: dict[str, list[str]] = {}
    fallback_negs: list[str] = []
    for p in neg_pairs:
        hard_by_term.setdefault(p.term_a, []).append(p.term_b)
        hard_by_term.setdefault(p.term_b, []).append(p.term_a)
        fallback_negs.append(p.term_b)
    return pos_pairs, hard_by_term, fallback_negs


def _make_mnrl_triplets_for_epoch(
    pos_pairs: list[LabeledPair],
    hard_by_term: dict[str, list[str]],
    fallback_negs: list[str],
    epoch: int,
    seed: int,
) -> list[tuple[str, str, str]]:
    rng = random.Random(seed + epoch * 1009)
    triplets: list[tuple[str, str, str]] = []
    for p in pos_pairs:
        # Alternate anchor orientation across epochs so both words get anchored
        if epoch % 2 == 1:
            anchor, pos = p.term_a, p.term_b
        else:
            anchor, pos = p.term_b, p.term_a

        cands = hard_by_term.get(anchor) or hard_by_term.get(pos)
        if cands:
            hard_neg = cands[(epoch - 1) % len(cands)]
        else:
            hard_neg = fallback_negs[rng.randrange(len(fallback_negs))]
        triplets.append((anchor, pos, hard_neg))
    rng.shuffle(triplets)
    return triplets


def _move_features(feats: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v) for k, v in feats.items()}


def train_bi_encoder_val_only(
    model_name: str,
    loss_name: str,
    train_pairs: list[LabeledPair],
    val_pairs: list[LabeledPair],
    *,
    tag: str,
    epochs: int = BI_EPOCHS,
    batch_size: int = 256,
    seed: int = SEED,
) -> list[dict[str, Any]]:
    """Train a bi-encoder on the full train pool and evaluate strictly on val."""
    set_seed(seed)
    model = SentenceTransformer(model_name, local_files_only=True)
    model.max_seq_length = MAX_SEQ_LEN

    if loss_name == "CosineSimilarityLoss":
        loss_fn: torch.nn.Module = CosineSimilarityLoss(model=model)
        steps_per_epoch = math.ceil(len(train_pairs) / batch_size)
    elif loss_name == "MultipleNegativesRankingLoss":
        loss_fn = MultipleNegativesRankingLoss(model=model, scale=20.0)
        pos_pairs, hard_by_term, fallback_negs = _build_hard_negative_index(train_pairs)
        steps_per_epoch = math.ceil(len(pos_pairs) / batch_size)
    else:
        raise ValueError(f"Unsupported loss: {loss_name}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    total_steps = max(1, steps_per_epoch * epochs)
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

    out_root = MODELS_ROOT / tag
    if out_root.exists():
        shutil.rmtree(out_root)
    out_root.mkdir(parents=True, exist_ok=True)

    logs: list[dict[str, Any]] = []
    rng = random.Random(seed)

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        model.train()
        running_loss = 0.0
        steps = 0

        if loss_name == "CosineSimilarityLoss":
            indices = list(range(len(train_pairs)))
            rng.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                b = [train_pairs[i] for i in indices[start : start + batch_size]]
                f1 = _move_features(model.preprocess([p.term_a for p in b]), model.device)
                f2 = _move_features(model.preprocess([p.term_b for p in b]), model.device)
                labels = torch.tensor(
                    [float(p.label) for p in b], dtype=torch.float, device=model.device
                )
                optimizer.zero_grad()
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = loss_fn([f1, f2], labels)
                else:
                    loss = loss_fn([f1, f2], labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())
                steps += 1
        else:
            triplets = _make_mnrl_triplets_for_epoch(
                pos_pairs, hard_by_term, fallback_negs, epoch=epoch, seed=seed
            )
            for start in range(0, len(triplets), batch_size):
                b_trip = triplets[start : start + batch_size]
                fa = _move_features(model.preprocess([t[0] for t in b_trip]), model.device)
                fp = _move_features(model.preprocess([t[1] for t in b_trip]), model.device)
                fn = _move_features(model.preprocess([t[2] for t in b_trip]), model.device)
                dummy_labels = torch.zeros(len(b_trip), dtype=torch.float, device=model.device)
                optimizer.zero_grad()
                if use_bf16:
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                        loss = loss_fn([fa, fp, fn], dummy_labels)
                else:
                    loss = loss_fn([fa, fp, fn], dummy_labels)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                running_loss += float(loss.item())
                steps += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        val_scores = _score_bi_pairs(model, val_pairs)
        val_m = select_precision_threshold(
            val_pairs, val_scores, beta=0.5, min_precision=PRECISION_FLOOR
        )
        ckpt_dir = out_root / f"epoch_{epoch}"
        model.save(str(ckpt_dir))

        entry = {
            "tag": tag,
            "base_model": model_name,
            "loss": loss_name,
            "epoch": epoch,
            "train_pairs_or_triplets": len(train_pairs)
            if loss_name == "CosineSimilarityLoss"
            else len(pos_pairs),
            "batch_size": batch_size,
            "train_loss": round(running_loss / max(1, steps), 4),
            "elapsed_sec": round(elapsed, 2),
            "checkpoint_dir": str(ckpt_dir),
            "val_met_precision_floor": val_m.precision >= PRECISION_FLOOR,
            "val_metrics": _metric_dict(val_m),
        }
        logs.append(entry)
        print(
            f"  [{tag} ep={epoch}] loss={entry['train_loss']:.4f} "
            f"val_P={val_m.precision:.4f} val_R={val_m.recall:.4f} "
            f"val_F1={val_m.f1:.4f} th={val_m.threshold:.2f} ({elapsed:.1f}s)",
            flush=True,
        )

    del model, loss_fn, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return logs


def _load_state() -> dict[str, Any]:
    if STATE_PATH.exists():
        return json.loads(STATE_PATH.read_text(encoding="utf-8"))
    return {}


def _save_state(state: dict[str, Any]) -> None:
    STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATE_PATH.write_text(json.dumps(state, indent=2), encoding="utf-8")


def run_stage1(train_pairs: list[LabeledPair], val_pairs: list[LabeledPair], state: dict[str, Any]) -> dict[str, Any]:
    """Stage 1: Baselines + 4 full-221k bi-encoder experiments strictly on val."""
    print("\n=== STAGE 1: FULL-221K BI-ENCODER COMPARISON (VAL ONLY) ===", flush=True)

    # Off-the-shelf baselines on val
    if "baselines_val" not in state:
        baselines_val = {}
        for short_name, model_id in (("minilm_base", MINILM_MODEL), ("mpnet_base", MPNET_MODEL)):
            scorer = SentenceTransformerScorer(model_id)
            scorer.model.max_seq_length = MAX_SEQ_LEN
            scores = scorer.score_pairs([(p.term_a, p.term_b) for p in val_pairs])
            m = select_precision_threshold(val_pairs, scores, beta=0.5, min_precision=PRECISION_FLOOR)
            baselines_val[short_name] = {
                "model": model_id,
                "val_met_precision_floor": m.precision >= PRECISION_FLOOR,
                "val_metrics": _metric_dict(m),
            }
            print(
                f"  [baseline {short_name}] val_P={m.precision:.4f} "
                f"val_R={m.recall:.4f} th={m.threshold:.2f}",
                flush=True,
            )
            del scorer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        state["baselines_val"] = baselines_val
        _save_state(state)

    experiments = [
        ("minilm_cosine", MINILM_MODEL, "CosineSimilarityLoss", 256),
        ("minilm_mnrl_hard", MINILM_MODEL, "MultipleNegativesRankingLoss", 256),
        ("mpnet_cosine", MPNET_MODEL, "CosineSimilarityLoss", 256),
        ("mpnet_mnrl_hard", MPNET_MODEL, "MultipleNegativesRankingLoss", 128),
    ]

    runs: list[dict[str, Any]] = state.get("stage1_runs", [])
    done_tags = {r["tag"] for r in runs}

    for tag, model_name, loss_name, bs in experiments:
        if tag in done_tags:
            print(f"\n--- Skipping already completed Stage 1 run: {tag} ---", flush=True)
            continue
        print(f"\n--- Stage 1 training: {tag} ({model_name}, {loss_name}, bs={bs}) ---", flush=True)
        logs = train_bi_encoder_val_only(
            model_name,
            loss_name,
            train_pairs,
            val_pairs,
            tag=tag,
            epochs=BI_EPOCHS,
            batch_size=bs,
            seed=SEED,
        )
        runs.extend(logs)
        state["stage1_runs"] = runs
        _save_state(state)

    best_bi = max(
        runs,
        key=lambda r: (
            1 if r["val_met_precision_floor"] else 0,
            float(r["val_metrics"]["recall"]),
            float(r["val_metrics"]["f1"]),
            float(r["val_metrics"]["precision"]),
        ),
    )
    state["selected_bi_encoder"] = best_bi
    _save_state(state)
    print(
        f"\n=== STAGE 1 WINNER (ON VAL): {best_bi['tag']} ep={best_bi['epoch']} "
        f"val_P={best_bi['val_metrics']['precision']:.4f} "
        f"val_R={best_bi['val_metrics']['recall']:.4f} ===",
        flush=True,
    )
    return state


def run_stage2(train_pairs: list[LabeledPair], val_pairs: list[LabeledPair], state: dict[str, Any]) -> dict[str, Any]:
    """Stage 2: Train Cross-Encoder on train + hard Stage-1 negatives and tune two-stage on val."""
    print("\n=== STAGE 2: CROSS-ENCODER VERIFIER & TWO-STAGE TUNING (VAL ONLY) ===", flush=True)
    best_bi = state["selected_bi_encoder"]
    bi_ckpt = best_bi["checkpoint_dir"]
    bi_scorer = SentenceTransformerScorer(bi_ckpt, batch_size=512)
    bi_scorer.model.max_seq_length = MAX_SEQ_LEN

    val_bi_scores = bi_scorer.score_pairs([(p.term_a, p.term_b) for p in val_pairs])

    # Mine hard negatives from train ONLY using the Stage-1 bi-encoder
    train_bi_scores = bi_scorer.score_pairs([(p.term_a, p.term_b) for p in train_pairs])
    del bi_scorer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    pos_train = [p for p in train_pairs if p.label == 1]
    neg_scored = [
        (s, p) for p, s in zip(train_pairs, train_bi_scores) if p.label == 0
    ]
    # Keep ALL train antonyms (upsampled 8x so antonyms are not drowned 70:1)
    # plus top Stage-1 bi-encoder false-positive hypernyms/siblings from train ONLY
    antonyms = [p for _, p in neg_scored if p.relation_type == "antonym"]
    non_ant_sorted = [
        p for _, p in sorted(
            [(s, p) for s, p in neg_scored if p.relation_type != "antonym"],
            key=lambda x: -x[0],
        )
    ]
    antonyms_upsampled = antonyms * 8
    max_neg_for_ce = 2 * len(pos_train)
    needed_non_ant = max(0, max_neg_for_ce - len(antonyms_upsampled))
    hard_neg_train = antonyms_upsampled + non_ant_sorted[:needed_non_ant]
    ce_train_pairs = pos_train + hard_neg_train
    print(
        f"Cross-Encoder train set (from train ONLY): {len(ce_train_pairs)} pairs "
        f"({len(pos_train)} pos, {len(hard_neg_train)} hard negs: "
        f"{len(antonyms)}x8={len(antonyms_upsampled)} ant + "
        f"{min(needed_non_ant, len(non_ant_sorted))} top Stage-1 FPs)",
        flush=True,
    )

    ce_candidates: list[dict[str, Any]] = []

    # 1. Evaluate off-the-shelf Cross-Encoder first on val
    base_ce = CrossEncoder(CROSS_ENCODER_MODEL, num_labels=1, local_files_only=True)
    base_ce_val_scores = _score_ce_pairs(base_ce, val_pairs)
    t1, t2, m_base = select_two_stage_thresholds(
        val_pairs, val_bi_scores, base_ce_val_scores, min_precision=PRECISION_FLOOR
    )
    ce_candidates.append(
        {
            "tag": "ce_pretrained_zeroshot",
            "model": CROSS_ENCODER_MODEL,
            "epoch": 0,
            "checkpoint_dir": CROSS_ENCODER_MODEL,
            "stage1_threshold": t1,
            "stage2_threshold": t2,
            "val_met_precision_floor": m_base.precision >= PRECISION_FLOOR,
            "val_metrics": _metric_dict(m_base),
        }
    )
    print(
        f"  [ce_pretrained_zeroshot] tau_bi={t1:.2f} tau_ce={t2:.2f} "
        f"val_P={m_base.precision:.4f} val_R={m_base.recall:.4f} val_F1={m_base.f1:.4f}",
        flush=True,
    )
    del base_ce
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 2. Fine-tune Cross-Encoder on mined train pairs and evaluate on val per epoch
    set_seed(SEED)
    ce = CrossEncoder(CROSS_ENCODER_MODEL, num_labels=1, local_files_only=True)
    optimizer = torch.optim.AdamW(ce.model.parameters(), lr=CE_LR, weight_decay=0.01)
    bs = 256
    total_steps = max(1, math.ceil(len(ce_train_pairs) / bs) * CE_EPOCHS)
    warmup_steps = max(1, int(0.1 * total_steps))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.0, 1.0 - progress)

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)
    use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()
    ce_out_root = MODELS_ROOT / "cross_encoder"
    if ce_out_root.exists():
        shutil.rmtree(ce_out_root)
    ce_out_root.mkdir(parents=True, exist_ok=True)

    rng = random.Random(SEED)
    for epoch in range(1, CE_EPOCHS + 1):
        t0 = time.perf_counter()
        indices = list(range(len(ce_train_pairs)))
        rng.shuffle(indices)
        ce.model.train()
        running_loss = 0.0
        steps = 0

        for start in range(0, len(indices), bs):
            b = [ce_train_pairs[i] for i in indices[start : start + bs]]
            toks = ce.tokenizer(
                [p.term_a for p in b],
                [p.term_b for p in b],
                padding=True,
                truncation=True,
                max_length=MAX_SEQ_LEN,
                return_tensors="pt",
            )
            toks = {k: v.to(ce.device) for k, v in toks.items()}
            labels = torch.tensor(
                [float(p.label) for p in b], dtype=torch.float, device=ce.device
            )
            optimizer.zero_grad()
            if use_bf16:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits = ce.model(**toks).logits.squeeze(-1)
                    loss = F.binary_cross_entropy_with_logits(logits, labels)
            else:
                logits = ce.model(**toks).logits.squeeze(-1)
                loss = F.binary_cross_entropy_with_logits(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(ce.model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            running_loss += float(loss.item())
            steps += 1

        if torch.cuda.is_available():
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        val_ce_scores = _score_ce_pairs(ce, val_pairs)
        t1, t2, m_val = select_two_stage_thresholds(
            val_pairs, val_bi_scores, val_ce_scores, min_precision=PRECISION_FLOOR
        )
        ckpt_dir = ce_out_root / f"epoch_{epoch}"
        ce.save(str(ckpt_dir))

        entry = {
            "tag": f"ce_finetuned_ep{epoch}",
            "model": CROSS_ENCODER_MODEL,
            "epoch": epoch,
            "train_loss": round(running_loss / max(1, steps), 4),
            "elapsed_sec": round(elapsed, 2),
            "checkpoint_dir": str(ckpt_dir),
            "stage1_threshold": t1,
            "stage2_threshold": t2,
            "val_met_precision_floor": m_val.precision >= PRECISION_FLOOR,
            "val_metrics": _metric_dict(m_val),
        }
        ce_candidates.append(entry)
        print(
            f"  [ce_finetuned ep={epoch}] loss={entry['train_loss']:.4f} "
            f"tau_bi={t1:.2f} tau_ce={t2:.2f} val_P={m_val.precision:.4f} "
            f"val_R={m_val.recall:.4f} val_F1={m_val.f1:.4f} ({elapsed:.1f}s)",
            flush=True,
        )

    del ce, optimizer
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    best_ce = max(
        ce_candidates,
        key=lambda r: (
            1 if r["val_met_precision_floor"] else 0,
            float(r["val_metrics"]["recall"]),
            float(r["val_metrics"]["f1"]),
            float(r["val_metrics"]["precision"]),
        ),
    )
    state["ce_train_summary"] = {
        "total": len(ce_train_pairs),
        "positive": len(pos_train),
        "negative": len(hard_neg_train),
        "antonyms_unique": len(antonyms),
        "antonyms_upsampled": len(antonyms_upsampled),
    }
    state["stage2_ce_candidates"] = ce_candidates
    state["selected_two_stage"] = best_ce
    _save_state(state)

    print(
        f"\n=== STAGE 2 WINNER (ON VAL): {best_ce['tag']} tau_bi={best_ce['stage1_threshold']} "
        f"tau_ce={best_ce['stage2_threshold']} val_P={best_ce['val_metrics']['precision']:.4f} "
        f"val_R={best_ce['val_metrics']['recall']:.4f} ===",
        flush=True,
    )
    return state


def run_stage3_final_test(
    test_pairs: list[LabeledPair],
    val_pairs: list[LabeledPair],
    state: dict[str, Any],
) -> dict[str, Any]:
    """Stage 3: SECOND AND FINAL evaluation on held-out test & SimLex-999."""
    print("\n=== STAGE 3: FINAL TEST EVALUATION (SECOND TIME TEST IS EVALUATED) ===", flush=True)

    best_bi = state["selected_bi_encoder"]
    best_ce = state["selected_two_stage"]

    bi_export = Path("models/phase2/best_bi_encoder_full")
    if bi_export.exists():
        shutil.rmtree(bi_export)
    shutil.copytree(best_bi["checkpoint_dir"], bi_export)

    ce_export = Path("models/phase2/best_cross_encoder")
    if ce_export.exists():
        shutil.rmtree(ce_export)
    if Path(best_ce["checkpoint_dir"]).exists():
        shutil.copytree(best_ce["checkpoint_dir"], ce_export)

    bi_scorer = SentenceTransformerScorer(str(bi_export), batch_size=512)
    bi_scorer.model.max_seq_length = MAX_SEQ_LEN
    ce_scorer = CrossEncoderScorer(best_ce["checkpoint_dir"], batch_size=512)

    simlex = load_simlex999()
    simlex_bin_6 = simlex.to_labeled_pairs(similarity_threshold=6.0)
    simlex_bin_7 = simlex.to_labeled_pairs(similarity_threshold=7.0)
    simlex_human = [p.simlex999 for p in simlex.pairs]

    # Single-stage bi-encoder evaluation on test & SimLex
    bi_val_th = float(best_bi["val_metrics"]["threshold"])
    test_bi_scores = bi_scorer.score_pairs([(p.term_a, p.term_b) for p in test_pairs])
    test_bi_metrics = compute_binary_metrics(test_pairs, test_bi_scores, bi_val_th)

    simlex_bi_scores = bi_scorer.score_pairs([(p.word1, p.word2) for p in simlex.pairs])
    simlex_bi_rho = spearman_correlation(simlex_human, simlex_bi_scores)
    simlex_bi_m6 = compute_binary_metrics(simlex_bin_6, simlex_bi_scores, bi_val_th)

    # Whole two-stage pipeline evaluation on test & SimLex
    tau_bi = float(best_ce["stage1_threshold"])
    tau_ce = float(best_ce["stage2_threshold"])

    test_ce_scores = ce_scorer.score_pairs([(p.term_a, p.term_b) for p in test_pairs])
    test_stage1_only = compute_binary_metrics(test_pairs, test_bi_scores, tau_bi)
    test_two_stage = evaluate_two_stage_pipeline(
        test_pairs, test_bi_scores, test_ce_scores, tau_bi, tau_ce
    )

    simlex_ce_scores = ce_scorer.score_pairs([(p.word1, p.word2) for p in simlex.pairs])
    simlex_two_stage_6 = evaluate_two_stage_pipeline(
        simlex_bin_6, simlex_bi_scores, simlex_ce_scores, tau_bi, tau_ce
    )
    simlex_two_stage_7 = evaluate_two_stage_pipeline(
        simlex_bin_7, simlex_bi_scores, simlex_ce_scores, tau_bi, tau_ce
    )

    # Also evaluate val Stage-1 candidate retention at tau_bi
    val_bi_scores = bi_scorer.score_pairs([(p.term_a, p.term_b) for p in val_pairs])
    val_stage1_only = compute_binary_metrics(val_pairs, val_bi_scores, tau_bi)

    def _strip_local_paths(entry: dict[str, Any]) -> dict[str, Any]:
        return {k: v for k, v in entry.items() if k != "checkpoint_dir"}

    report = {
        "evaluation_note": "Second evaluation of held-out WordNet test split; all model, loss, epoch, and threshold choices were made strictly on val at precision floor 0.90.",
        "precision_floor_val": PRECISION_FLOOR,
        "train_pool_size": state.get("train_pool_size"),
        "baselines_val": state["baselines_val"],
        "stage1_bi_encoder_val_comparison": [
            _strip_local_paths(r) for r in state["stage1_runs"]
        ],
        "selected_bi_encoder_val": _strip_local_paths(best_bi),
        "stage2_cross_encoder_train_summary": state["ce_train_summary"],
        "stage2_cross_encoder_val_comparison": [
            _strip_local_paths(r) for r in state["stage2_ce_candidates"]
        ],
        "selected_two_stage_val": {
            **_strip_local_paths(best_ce),
            "stage1_candidate_recall_val": round(val_stage1_only.recall, 4),
            "stage1_candidates_passed_val": val_stage1_only.tp + val_stage1_only.fp,
        },
        "final_test_evaluation_2nd_run": {
            "bi_encoder_single_stage": _metric_dict(test_bi_metrics),
            "two_stage_pipeline": {
                "stage1_threshold": tau_bi,
                "stage2_threshold": tau_ce,
                "stage1_candidate_recall": round(test_stage1_only.recall, 4),
                "stage1_candidates_passed": test_stage1_only.tp + test_stage1_only.fp,
                **_metric_dict(test_two_stage),
            },
        },
        "simlex999_evaluation": {
            "bi_encoder_spearman_rho": round(simlex_bi_rho, 4),
            "bi_encoder_binary_ge_6": _metric_dict(simlex_bi_m6),
            "two_stage_binary_ge_6": _metric_dict(simlex_two_stage_6),
            "two_stage_binary_ge_7": _metric_dict(simlex_two_stage_7),
        },
    }

    Path("data/phase2/full_comparison_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    Path("results/phase2_full_pipeline_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2), flush=True)
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage",
        choices=("stage1", "stage2", "stage3", "all"),
        default="all",
    )
    args = parser.parse_args()

    raw = json.loads(Path("data/phase2/wordnet_splits_full.json").read_text(encoding="utf-8"))
    train_pairs = [LabeledPair(**r) for r in raw["train"]]
    val_pairs = [LabeledPair(**r) for r in raw["val"]]
    test_pairs = [LabeledPair(**r) for r in raw["test"]]

    state = _load_state()
    state["train_pool_size"] = len(train_pairs)

    if args.stage in ("stage1", "all"):
        state = run_stage1(train_pairs, val_pairs, state)
    if args.stage in ("stage2", "all"):
        state = run_stage2(train_pairs, val_pairs, state)
    if args.stage in ("stage3", "all"):
        run_stage3_final_test(test_pairs, val_pairs, state)


if __name__ == "__main__":
    main()
