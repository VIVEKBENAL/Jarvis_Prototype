"""Blinded LLM teacher labelling of ONLY the 100 tuning pairs via Ollama Cloud, compared against CrossEncoder."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.llm import LLMClient, LLMError, OpenAICompatibleClient, load_dotenv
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
from scripts.eval_corpus_pairs import (
    DEFAULT_LABELLED_CSV,
    SPLIT_SEED,
    load_labelled_pairs_with_counts,
    stratified_half_split,
)

_WHITESPACE_RE = re.compile(r"\s+")
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

AICREDITS_DEFAULT_BASE_URL = "https://api.aicredits.in/v1"
AICREDITS_DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash"
OLLAMA_CLOUD_BASE_URL = "https://ollama.com/v1"
DEFAULT_TEACHER_MODEL = AICREDITS_DEFAULT_MODEL
FALLBACK_TEACHER_MODEL = None
DEFAULT_CACHE_PATH = Path("data/teacher_tuning_predictions.json")
DEFAULT_REPORT_PATH = Path("results/teacher_tuning_eval_report.json")
DEFAULT_TEST_ALONE_CACHE_PATH = Path("data/teacher_test_alone_predictions.json")
DEFAULT_TEST_FILTERED_CACHE_PATH = Path("data/teacher_test_filtered_predictions.json")
DEFAULT_TEST_REPORT_PATH = Path("results/teacher_test_eval_report.json")

_TEACHER_SYSTEM_PROMPT = (
    "You are an expert ontologist adjudicating whether two concept nodes extracted from a computer-science "
    "knowledge graph should be merged into a single node.\n"
    "Decision rule:\n"
    "- Answer true (same_concept=true) ONLY if term_a and term_b denote the exact SAME underlying concept, "
    "entity, synonym, spelling/hyphenation variant, or abbreviation/full-form equivalent as used in their source sentences.\n"
    "- Answer false (same_concept=false) if one is a narrower subtype, qualified variant, version, or broader category "
    'of the other (e.g., "protocol" vs "routing protocol", "1990s" vs "late 1990s"), or if they are distinct siblings, '
    "antonyms, components, or unrelated concepts.\n"
    "- Because a wrong merge corrupts the knowledge graph, only return true when clearly equivalent; if unsure or one term "
    "adds a meaningful modifier/qualifier, return false.\n"
    "Respond ONLY with a JSON array of objects, one per input pair in order, with exact keys:\n"
    '"id" (exact string id from input), "reason" (one brief concise sentence), and "same_concept" (boolean true or false).'
)


@dataclass(frozen=True)
class BlindedTuningPair:
    """One blinded tuning-half item exposed to the teacher LLM (no human label attribute)."""

    pair_id: str
    term_a: str
    sentence_a: str
    term_b: str
    sentence_b: str


@dataclass(frozen=True)
class TuningRecord:
    """Full tuning-half record keeping gold human label locally for offline evaluation only."""

    blinded: BlindedTuningPair
    gold_label: int
    labeled_pair: LabeledPair


def load_blinded_split_records(
    csv_path: Path = DEFAULT_LABELLED_CSV,
    *,
    split: str = "tuning",
    seed: int = SPLIT_SEED,
) -> list[TuningRecord]:
    """Reproduce exact seed=42 tuning or test split while stripping labels into BlindedTuningPair."""
    if split not in {"tuning", "test"}:
        raise ValueError(f"Unsupported split: {split!r}")

    raw_rows: list[dict[str, str]] = []
    with Path(csv_path).open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            raw_label = (row.get("label") or "").strip()
            if raw_label == "":
                continue
            if raw_label not in {"0", "1"}:
                raise ValueError(f"Invalid label {raw_label!r} in {csv_path}")
            raw_rows.append(row)

    # Follow identical RNG draw sequence as scripts.eval_corpus_pairs.stratified_half_split
    pos = [r for r in raw_rows if r["label"].strip() == "1"]
    neg = [r for r in raw_rows if r["label"].strip() == "0"]
    rng = random.Random(seed)
    rng.shuffle(pos)
    rng.shuffle(neg)

    pos_mid = len(pos) // 2
    neg_mid = len(neg) - (len(neg) // 2) if (len(pos) % 2 == 1 and len(neg) % 2 == 1) else (len(neg) // 2)
    tuning_rows = pos[:pos_mid] + neg[:neg_mid]
    test_rows = pos[pos_mid:] + neg[neg_mid:]
    rng.shuffle(tuning_rows)
    rng.shuffle(test_rows)

    selected_rows = tuning_rows if split == "tuning" else test_rows
    prefix = "tune" if split == "tuning" else "test"

    records: list[TuningRecord] = []
    for idx, row in enumerate(selected_rows):
        term_a = _WHITESPACE_RE.sub(
            " ",
            (row.get("term_a") or row.get("node_a_label") or row.get("word1") or "")
            .replace("_", " ")
            .strip(),
        )
        term_b = _WHITESPACE_RE.sub(
            " ",
            (row.get("term_b") or row.get("node_b_label") or row.get("word2") or "")
            .replace("_", " ")
            .strip(),
        )
        sent_a = (row.get("node_a_sentence") or row.get("sentence_a") or "").strip()
        sent_b = (row.get("node_b_sentence") or row.get("sentence_b") or "").strip()
        gold = int(row["label"].strip())
        pid = f"{prefix}_{idx:03d}"
        records.append(
            TuningRecord(
                blinded=BlindedTuningPair(
                    pair_id=pid,
                    term_a=term_a,
                    sentence_a=sent_a,
                    term_b=term_b,
                    sentence_b=sent_b,
                ),
                gold_label=gold,
                labeled_pair=LabeledPair(
                    term_a=term_a,
                    term_b=term_b,
                    label=gold,
                    relation_type="manual_pos" if gold == 1 else "manual_neg",
                ),
            )
        )

    # Cross-check exact alignment with eval_corpus_pairs
    loaded_check = load_labelled_pairs_with_counts(csv_path)
    ref_tune, ref_test = stratified_half_split(loaded_check.pairs, seed=seed)
    ref_split = ref_tune if split == "tuning" else ref_test
    assert [(r.labeled_pair.term_a, r.labeled_pair.term_b, r.gold_label) for r in records] == [
        (p.term_a, p.term_b, p.label) for p in ref_split
    ], f"{split} split diverged from scripts.eval_corpus_pairs.stratified_half_split"

    return records


def load_blinded_tuning_records(
    csv_path: Path = DEFAULT_LABELLED_CSV,
    *,
    seed: int = SPLIT_SEED,
) -> list[TuningRecord]:
    """Reproduce exact seed=42 tuning split while stripping labels into BlindedTuningPair."""
    return load_blinded_split_records(csv_path, split="tuning", seed=seed)


def format_teacher_batch_prompt(pairs: list[BlindedTuningPair]) -> str:
    """Serialize ONLY terms and source sentences for a batch of blinded pairs."""
    payload = [
        {
            "id": p.pair_id,
            "term_a": p.term_a,
            "sentence_a": p.sentence_a,
            "term_b": p.term_b,
            "sentence_b": p.sentence_b,
        }
        for p in pairs
    ]
    return (
        "Classify whether each candidate pair below should be merged (`same_concept`: true or false) "
        "based strictly on the terms and their source sentences:\n\n"
        + json.dumps(payload, indent=2, ensure_ascii=False)
    )


def parse_teacher_batch_response(
    raw: str, expected_ids: list[str]
) -> dict[str, dict[str, Any]]:
    """Parse teacher JSON response into {pair_id: {'same_concept': bool, 'pred': 0|1, 'reason': str}}."""
    cleaned = _THINK_RE.sub("", raw).strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()

    loaded: Any = None
    try:
        loaded = json.loads(cleaned)
    except json.JSONDecodeError:
        decoder = json.JSONDecoder()
        for start in sorted(idx for idx in (cleaned.find("["), cleaned.find("{")) if idx != -1):
            try:
                loaded, _ = decoder.raw_decode(cleaned, start)
                break
            except json.JSONDecodeError:
                continue

    if isinstance(loaded, dict):
        items = (
            loaded.get("results")
            or loaded.get("predictions")
            or loaded.get("pairs")
            or loaded.get("items")
            or [loaded]
        )
    elif isinstance(loaded, list):
        items = loaded
    else:
        raise ValueError("Teacher response did not contain a valid JSON array/object")

    expected_set = set(expected_ids)
    out: dict[str, dict[str, Any]] = {}
    for item in items:
        if not isinstance(item, dict):
            continue
        pid = str(item.get("id") or item.get("pair_id") or "").strip()
        if pid not in expected_set:
            continue
        raw_bool = item.get("same_concept")
        if raw_bool is None:
            raw_bool = item.get("label")
        if raw_bool is None:
            raw_bool = item.get("merge")
        if isinstance(raw_bool, bool):
            pred = 1 if raw_bool else 0
        elif isinstance(raw_bool, (int, float)) and raw_bool in (0, 1):
            pred = int(raw_bool)
        elif isinstance(raw_bool, str) and raw_bool.strip().lower() in {"true", "1", "yes", "false", "0", "no"}:
            pred = 1 if raw_bool.strip().lower() in {"true", "1", "yes"} else 0
        else:
            continue

        reason = str(item.get("reason") or item.get("explanation") or "").strip()
        out[pid] = {
            "id": pid,
            "pred": pred,
            "same_concept": bool(pred),
            "reason": reason,
        }

    missing = [pid for pid in expected_ids if pid not in out]
    if missing:
        raise ValueError(f"Teacher response missing predictions for pair IDs: {missing}")
    return out


def label_tuning_pairs_with_teacher(
    blinded_pairs: list[BlindedTuningPair],
    *,
    client: LLMClient,
    model_name: str,
    cache_path: Path = DEFAULT_CACHE_PATH,
    batch_size: int = 5,
    inter_batch_sleep: float = 0.5,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Run blinded batch classification sequentially, caching after each batch."""
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
        if cache.get("model") != model_name:
            cache = {"model": model_name, "predictions": {}, "batches_completed": 0, "elapsed_sec": 0.0}
    else:
        cache = {"model": model_name, "predictions": {}, "batches_completed": 0, "elapsed_sec": 0.0}

    preds: dict[str, dict[str, Any]] = cache.setdefault("predictions", {})
    t_start = time.perf_counter()

    pending = [p for p in blinded_pairs if p.pair_id not in preds]
    total_batches = (len(pending) + batch_size - 1) // batch_size
    for b_idx, start in enumerate(range(0, len(pending), batch_size), start=1):
        batch = pending[start : start + batch_size]
        prompt = format_teacher_batch_prompt(batch)
        expected_ids = [p.pair_id for p in batch]
        print(
            f"[teacher:{model_name}] batch {b_idx}/{total_batches} "
            f"({batch[0].pair_id}..{batch[-1].pair_id})...",
            flush=True,
        )

        if hasattr(client, "complete_with_metadata"):
            resp = client.complete_with_metadata(prompt, system_prompt=_TEACHER_SYSTEM_PROMPT)  # type: ignore[attr-defined]
            raw = resp.content
        else:
            raw = client.complete(prompt, system_prompt=_TEACHER_SYSTEM_PROMPT)

        parsed = parse_teacher_batch_response(raw, expected_ids=expected_ids)
        preds.update(parsed)
        cache["batches_completed"] = int(cache.get("batches_completed", 0)) + 1
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

        if inter_batch_sleep > 0 and (start + batch_size) < len(pending):
            time.sleep(inter_batch_sleep)

    run_elapsed = time.perf_counter() - t_start
    cache["elapsed_sec"] = round(float(cache.get("elapsed_sec", 0.0)) + run_elapsed, 2)
    cache_path.write_text(json.dumps(cache, indent=2), encoding="utf-8")

    usage = {
        "model": model_name,
        "http_calls": getattr(client, "call_count", 0),
        "retries": getattr(client, "retry_count", 0),
        "prompt_tokens": getattr(client, "total_prompt_tokens", 0),
        "completion_tokens": getattr(client, "total_completion_tokens", 0),
        "elapsed_sec": cache["elapsed_sec"],
    }
    return preds, usage


def build_aicredits_client(
    *,
    model: str = AICREDITS_DEFAULT_MODEL,
    timeout: float = 180.0,
    max_retries: int = 3,
    min_request_interval: float = 1.0,
) -> OpenAICompatibleClient:
    """Construct OpenAICompatibleClient pointed at AICredits using AICREDITS_API_KEY."""
    load_dotenv(".env", override=False)
    api_key = os.environ.get("AICREDITS_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("AICREDITS_API_KEY is not set in environment or .env")
    base_url = (
        os.environ.get("AICREDITS_BASE_URL", AICREDITS_DEFAULT_BASE_URL).strip()
        or AICREDITS_DEFAULT_BASE_URL
    )
    return OpenAICompatibleClient(
        base_url=base_url,
        api_key=api_key,
        model=model,
        timeout=timeout,
        temperature=0.0,
        max_retries=max_retries,
        min_request_interval=min_request_interval,
    )


def build_ollama_cloud_client(
    *,
    model: str = "kimi-k3.1-pro",
    timeout: float = 180.0,
    max_retries: int = 3,
    min_request_interval: float = 1.0,
) -> OpenAICompatibleClient:
    """Construct OpenAICompatibleClient pointed at https://ollama.com/v1 using OLLAMA_API_KEY."""
    load_dotenv(".env", override=False)
    api_key = os.environ.get("OLLAMA_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("OLLAMA_API_KEY is not set in environment or .env")
    return OpenAICompatibleClient(
        base_url=os.environ.get("OLLAMA_BASE_URL", OLLAMA_CLOUD_BASE_URL).strip() or OLLAMA_CLOUD_BASE_URL,
        api_key=api_key,
        model=model,
        timeout=timeout,
        temperature=0.0,
        max_retries=max_retries,
        min_request_interval=min_request_interval,
    )


def resolve_teacher_provider(
    provider: str = "auto",
    model: str | None = None,
) -> tuple[str, str]:
    """Resolve active provider ('aicredits' or 'ollama') and default model ID."""
    load_dotenv(".env", override=False)
    prov = provider.strip().lower()
    if prov == "auto":
        has_aicredits = bool(os.environ.get("AICREDITS_API_KEY", "").strip())
        if model and model.startswith(("deepseek/", "moonshotai/")):
            prov = "aicredits"
        elif has_aicredits:
            prov = "aicredits"
        else:
            prov = "ollama"

    if prov == "aicredits":
        eff_model = (model or AICREDITS_DEFAULT_MODEL).strip()
        return "aicredits", eff_model
    if prov == "ollama":
        eff_model = (model or "kimi-k3.1-pro").strip()
        return "ollama", eff_model
    raise ValueError(f"Unsupported provider: {provider!r}")


def _metric_dict(m: BinaryMetrics) -> dict[str, Any]:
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


def run_teacher_vs_cross_encoder_on_tuning(
    *,
    csv_path: Path = DEFAULT_LABELLED_CSV,
    cache_path: Path = DEFAULT_CACHE_PATH,
    report_path: Path = DEFAULT_REPORT_PATH,
    provider: str = "auto",
    model: str | None = None,
    fallback_model: str | None = FALLBACK_TEACHER_MODEL,
    batch_size: int = 10,
    client_factory: Callable[[str], LLMClient] | None = None,
    ce_scorer: Any | None = None,
    bi_scorer: Any | None = None,
) -> dict[str, Any]:
    """Evaluate teacher model against human labels on tuning half only and compare vs CrossEncoder."""
    records = load_blinded_tuning_records(csv_path, seed=SPLIT_SEED)
    blinded_pairs = [r.blinded for r in records]
    gold_pairs = [r.labeled_pair for r in records]

    if client_factory is not None:
        resolved_provider = provider
        eff_model = model or DEFAULT_TEACHER_MODEL
        make_client = client_factory
    else:
        resolved_provider, eff_model = resolve_teacher_provider(provider=provider, model=model)
        if resolved_provider == "aicredits":
            make_client = lambda m: build_aicredits_client(model=m)
        else:
            make_client = lambda m: build_ollama_cloud_client(model=m)

    used_model = eff_model
    fallback_note: str | None = None

    try:
        client = make_client(eff_model)
        preds_by_id, llm_usage = label_tuning_pairs_with_teacher(
            blinded_pairs,
            client=client,
            model_name=eff_model,
            cache_path=cache_path,
            batch_size=batch_size,
        )
    except (LLMError, ValueError, RuntimeError) as exc:
        if fallback_model and fallback_model != eff_model:
            fallback_note = f"{eff_model} failed ({exc}); fell back to {fallback_model}"
            used_model = fallback_model
            client = make_client(fallback_model)
            preds_by_id, llm_usage = label_tuning_pairs_with_teacher(
                blinded_pairs,
                client=client,
                model_name=fallback_model,
                cache_path=cache_path,
                batch_size=batch_size,
            )
        else:
            raise

    teacher_scores = [float(preds_by_id[r.blinded.pair_id]["pred"]) for r in records]
    teacher_metrics = compute_binary_metrics(gold_pairs, teacher_scores, threshold=0.5)

    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    for r in records:
        p = preds_by_id[r.blinded.pair_id]
        pred = int(p["pred"])
        if pred != r.gold_label:
            entry = {
                "pair_id": r.blinded.pair_id,
                "term_a": r.blinded.term_a,
                "term_b": r.blinded.term_b,
                "sentence_a": r.blinded.sentence_a,
                "sentence_b": r.blinded.sentence_b,
                "human_label": r.gold_label,
                "teacher_pred": pred,
                "teacher_reason": p["reason"],
            }
            if pred == 1 and r.gold_label == 0:
                false_positives.append(entry)
            else:
                false_negatives.append(entry)

    # Compare against CrossEncoder on the exact same 100 tuning pairs (NEVER touch test!)
    tune_text_pairs = [(r.blinded.term_a, r.blinded.term_b) for r in records]
    ce_grid = [round(0.02 + 0.02 * i, 2) for i in range(49)]

    ce_obj = ce_scorer or CrossEncoderScorer("models/phase2/best_cross_encoder", batch_size=256)
    ce_scores = ce_obj.score_pairs(tune_text_pairs)
    ce_tune_best = select_precision_threshold(
        gold_pairs, ce_scores, beta=0.5, min_precision=0.90, candidate_thresholds=ce_grid
    )
    ce_at_050 = compute_binary_metrics(gold_pairs, ce_scores, threshold=0.50)

    bi_obj = bi_scorer
    if bi_obj is None:
        bi_obj = SentenceTransformerScorer("models/phase2/best_bi_encoder_full", batch_size=256)
        bi_obj.model.max_seq_length = 32
    bi_scores = bi_obj.score_pairs(tune_text_pairs)
    tau_bi, tau_ce, two_stage_tune = select_two_stage_thresholds(
        gold_pairs,
        bi_scores,
        ce_scores,
        min_precision=0.90,
        stage1_grid=[round(0.30 + 0.05 * i, 2) for i in range(12)],
        stage2_grid=ce_grid,
    )
    two_stage_wordnet_val = evaluate_two_stage_pipeline(gold_pairs, bi_scores, ce_scores, 0.55, 0.20)

    report = {
        "evaluation_scope": "100 tuning-half pairs ONLY (human labels blinded from teacher LLM; test half untouched).",
        "split_counts": {
            "total_tuning_pairs": len(records),
            "human_ones": sum(r.gold_label == 1 for r in records),
            "human_zeros": sum(r.gold_label == 0 for r in records),
        },
        "teacher_model": {
            "provider": resolved_provider,
            "requested_model": eff_model,
            "model_used": used_model,
            "fallback_note": fallback_note,
            "usage": llm_usage,
            "metrics_vs_human": _metric_dict(teacher_metrics),
            "mistake_counts": {
                "total_mistakes": len(false_positives) + len(false_negatives),
                "false_positives": len(false_positives),
                "false_negatives": len(false_negatives),
            },
            "mistakes": {
                "false_positives": false_positives,
                "false_negatives": false_negatives,
            },
        },
        "cross_encoder_comparison_same_100_pairs": {
            "best_cross_encoder_tuned_th_0_98": _metric_dict(ce_tune_best),
            "best_cross_encoder_at_0_50": _metric_dict(ce_at_050),
            "two_stage_tuned_0_85_0_86": {
                "stage1_threshold": tau_bi,
                "stage2_threshold": tau_ce,
                **_metric_dict(two_stage_tune),
            },
            "two_stage_wordnet_val_0_55_0_20": {
                "stage1_threshold": 0.55,
                "stage2_threshold": 0.20,
                **_metric_dict(two_stage_wordnet_val),
            },
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def _collect_mistakes(
    records: list[TuningRecord], preds_by_id: dict[str, dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    false_positives: list[dict[str, Any]] = []
    false_negatives: list[dict[str, Any]] = []
    for r in records:
        p = preds_by_id[r.blinded.pair_id]
        pred = int(p["pred"])
        if pred != r.gold_label:
            entry = {
                "pair_id": r.blinded.pair_id,
                "term_a": r.blinded.term_a,
                "term_b": r.blinded.term_b,
                "human_label": r.gold_label,
                "teacher_pred": pred,
                "teacher_reason": p["reason"],
            }
            if pred == 1 and r.gold_label == 0:
                false_positives.append(entry)
            else:
                false_negatives.append(entry)
    return false_positives, false_negatives


def run_teacher_test_evaluation(
    *,
    csv_path: Path = DEFAULT_LABELLED_CSV,
    alone_cache_path: Path = DEFAULT_TEST_ALONE_CACHE_PATH,
    filtered_cache_path: Path = DEFAULT_TEST_FILTERED_CACHE_PATH,
    report_path: Path = DEFAULT_TEST_REPORT_PATH,
    provider: str = "auto",
    model: str | None = None,
    batch_size: int = 10,
    stage1_threshold: float = 0.55,
    stage2_threshold: float = 0.20,
    client_factory: Callable[[str], LLMClient] | None = None,
    ce_scorer: Any | None = None,
    bi_scorer: Any | None = None,
) -> dict[str, Any]:
    """Step 1: Evaluate frozen DeepSeek teacher once on 100 test pairs: (a) alone, (b) after 0.55/0.20 filter."""
    records = load_blinded_split_records(csv_path, split="test", seed=SPLIT_SEED)
    blinded_pairs = [r.blinded for r in records]
    gold_pairs = [r.labeled_pair for r in records]

    if client_factory is not None:
        resolved_provider = provider
        eff_model = model or DEFAULT_TEACHER_MODEL
        make_client = client_factory
    else:
        resolved_provider, eff_model = resolve_teacher_provider(provider=provider, model=model)
        if resolved_provider == "aicredits":
            make_client = lambda m: build_aicredits_client(model=m)
        else:
            make_client = lambda m: build_ollama_cloud_client(model=m)

    # (a) DeepSeek alone on all 100 test-half pairs
    client_alone = make_client(eff_model)
    preds_alone, usage_alone = label_tuning_pairs_with_teacher(
        blinded_pairs,
        client=client_alone,
        model_name=eff_model,
        cache_path=alone_cache_path,
        batch_size=batch_size,
    )
    scores_alone = [float(preds_alone[r.blinded.pair_id]["pred"]) for r in records]
    metrics_alone = compute_binary_metrics(gold_pairs, scores_alone, threshold=0.5)
    fp_alone, fn_alone = _collect_mistakes(records, preds_alone)

    # (b) Two-stage filter at 0.55 / 0.20, then DeepSeek on the survivors
    test_text_pairs = [(r.blinded.term_a, r.blinded.term_b) for r in records]
    t_filter_start = time.perf_counter()
    bi_obj = bi_scorer
    if bi_obj is None:
        bi_obj = SentenceTransformerScorer("models/phase2/best_bi_encoder_full", batch_size=256)
        bi_obj.model.max_seq_length = 32
    ce_obj = ce_scorer or CrossEncoderScorer("models/phase2/best_cross_encoder", batch_size=256)

    bi_scores = bi_obj.score_pairs(test_text_pairs)
    ce_scores = ce_obj.score_pairs(test_text_pairs)
    filter_metrics = evaluate_two_stage_pipeline(
        gold_pairs, bi_scores, ce_scores, stage1_threshold, stage2_threshold
    )

    survivors: list[BlindedTuningPair] = []
    survivor_ids: set[str] = set()
    for r, s1, s2 in zip(records, bi_scores, ce_scores):
        if s1 >= stage1_threshold and s2 >= stage2_threshold:
            survivors.append(r.blinded)
            survivor_ids.add(r.blinded.pair_id)
    filter_elapsed_sec = round(time.perf_counter() - t_filter_start, 2)

    client_filtered = make_client(eff_model)
    preds_survivors, usage_filtered = label_tuning_pairs_with_teacher(
        survivors,
        client=client_filtered,
        model_name=eff_model,
        cache_path=filtered_cache_path,
        batch_size=batch_size,
    )

    preds_pipeline: dict[str, dict[str, Any]] = {}
    for r in records:
        pid = r.blinded.pair_id
        if pid in survivor_ids:
            preds_pipeline[pid] = preds_survivors[pid]
        else:
            preds_pipeline[pid] = {
                "id": pid,
                "pred": 0,
                "same_concept": False,
                "reason": "Filtered out by two-stage filter before LLM verification.",
            }
    scores_pipeline = [float(preds_pipeline[r.blinded.pair_id]["pred"]) for r in records]
    metrics_pipeline = compute_binary_metrics(gold_pairs, scores_pipeline, threshold=0.5)
    fp_pipe, fn_pipe = _collect_mistakes(records, preds_pipeline)

    gate_passed = (metrics_alone.precision >= 0.85) and (metrics_alone.recall >= 0.85)

    report = {
        "evaluation_scope": "Step 1: One-time frozen evaluation on 100 test-half pairs (blinded, auto_merge off).",
        "split_counts": {
            "total_test_pairs": len(records),
            "human_ones": sum(r.gold_label == 1 for r in records),
            "human_zeros": sum(r.gold_label == 0 for r in records),
        },
        "provider": resolved_provider,
        "model": eff_model,
        "gate_0_85_precision_and_recall_passed": gate_passed,
        "deepseek_alone": {
            "metrics": _metric_dict(metrics_alone),
            "usage": usage_alone,
            "mistake_counts": {
                "total_mistakes": len(fp_alone) + len(fn_alone),
                "false_positives": len(fp_alone),
                "false_negatives": len(fn_alone),
            },
            "mistakes": {
                "false_positives": fp_alone,
                "false_negatives": fn_alone,
            },
        },
        "two_stage_filter_then_deepseek": {
            "stage1_threshold": stage1_threshold,
            "stage2_threshold": stage2_threshold,
            "survivors_count": len(survivors),
            "filtered_out_count": len(records) - len(survivors),
            "filter_only_metrics": _metric_dict(filter_metrics),
            "filter_elapsed_sec": filter_elapsed_sec,
            "llm_usage": usage_filtered,
            "total_elapsed_sec": round(filter_elapsed_sec + float(usage_filtered["elapsed_sec"]), 2),
            "metrics": _metric_dict(metrics_pipeline),
            "mistake_counts": {
                "total_mistakes": len(fp_pipe) + len(fn_pipe),
                "false_positives": len(fp_pipe),
                "false_negatives": len(fn_pipe),
            },
            "mistakes": {
                "false_positives": fp_pipe,
                "false_negatives": fn_pipe,
            },
        },
    }

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=("tuning", "test"), default="tuning")
    parser.add_argument("--provider", choices=("auto", "aicredits", "ollama"), default="auto")
    parser.add_argument("--model", type=str, default=None)
    parser.add_argument("--fallback-model", type=str, default=FALLBACK_TEACHER_MODEL)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--reset-cache", action="store_true")
    args = parser.parse_args()

    if args.split == "test":
        if args.reset_cache:
            for p in (DEFAULT_TEST_ALONE_CACHE_PATH, DEFAULT_TEST_FILTERED_CACHE_PATH):
                if p.exists():
                    p.unlink()
        report = run_teacher_test_evaluation(
            provider=args.provider,
            model=args.model,
            batch_size=args.batch_size,
        )
    else:
        if args.reset_cache and DEFAULT_CACHE_PATH.exists():
            DEFAULT_CACHE_PATH.unlink()
        report = run_teacher_vs_cross_encoder_on_tuning(
            provider=args.provider,
            model=args.model,
            fallback_model=args.fallback_model,
            batch_size=args.batch_size,
        )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
