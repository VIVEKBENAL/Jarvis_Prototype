"""Unit tests for blinded teacher-model tuning evaluation."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from jarvis.llm import CallableLLMClient
from jarvis.merging import CallablePairScorer
from scripts.eval_teacher_tuning import (
    BlindedTuningPair,
    format_teacher_batch_prompt,
    load_blinded_tuning_records,
    parse_teacher_batch_response,
    run_teacher_vs_cross_encoder_on_tuning,
)


def test_blinded_tuning_loader_and_prompt_never_expose_labels(tmp_path: Path) -> None:
    csv_path = tmp_path / "pairs_labelled.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_a_label", "node_a_sentence", "node_b_label", "node_b_sentence", "label"])
        for i in range(4):
            w.writerow([f"syn_a_{i}", f"Sent A {i}", f"syn_b_{i}", f"Sent B {i}", "1"])
        for i in range(8):
            w.writerow([f"neg_a_{i}", f"Neg A {i}", f"neg_b_{i}", f"Neg B {i}", "0"])

    records = load_blinded_tuning_records(csv_path, seed=42)
    assert len(records) == 6
    assert sum(r.gold_label == 1 for r in records) == 2
    assert not hasattr(records[0].blinded, "gold_label")
    assert not hasattr(records[0].blinded, "label")

    prompt = format_teacher_batch_prompt([r.blinded for r in records])
    assert '"label"' not in prompt
    assert '"gold_label"' not in prompt


def test_parse_teacher_response_strips_think_and_fences() -> None:
    raw = (
        "<think>Let me analyze pair 0 and pair 1 carefully.</think>\n"
        "```json\n"
        '[{"id": "tune_000", "reason": "Synonyms.", "same_concept": true}, '
        '{"id": "tune_001", "reason": "Distinct concepts.", "same_concept": false}]\n'
        "```"
    )
    parsed = parse_teacher_batch_response(raw, ["tune_000", "tune_001"])
    assert parsed["tune_000"]["pred"] == 1
    assert parsed["tune_001"]["pred"] == 0


def test_run_teacher_eval_computes_metrics_and_mistakes(tmp_path: Path) -> None:
    csv_path = tmp_path / "pairs_labelled.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_a_label", "node_a_sentence", "node_b_label", "node_b_sentence", "label"])
        for i in range(4):
            w.writerow([f"syn_a_{i}", f"Sent A {i}", f"syn_b_{i}", f"Sent B {i}", "1"])
        for i in range(6):
            w.writerow([f"neg_a_{i}", f"Neg A {i}", f"neg_b_{i}", f"Neg B {i}", "0"])

    records = load_blinded_tuning_records(csv_path, seed=42)
    assert len(records) == 5

    # Fake teacher gets 1 TP, 1 FP (on first neg), 1 FN (on second pos), 2 TN
    pos_seen = 0
    neg_seen = 0
    gold_lookup_only_for_test_oracle = {(r.blinded.term_a, r.blinded.term_b): r.gold_label for r in records}

    def fake_teacher(prompt: str, _sys: str = "") -> str:
        nonlocal pos_seen, neg_seen
        items = json.loads(prompt.split("\n\n", 1)[1])
        # Verify prompt contains ONLY tuning pairs (length 5 total) and no label keys
        for it in items:
            assert "label" not in it
        out = []
        for it in items:
            true_y = gold_lookup_only_for_test_oracle[(it["term_a"], it["term_b"])]
            if true_y == 1:
                pos_seen += 1
                pred = pos_seen == 1  # 1st pos -> TP, 2nd pos -> FN
            else:
                neg_seen += 1
                pred = neg_seen == 1  # 1st neg -> FP, others -> TN
            out.append({"id": it["id"], "reason": "test reason", "same_concept": pred})
        return json.dumps(out)

    ce_dummy = CallablePairScorer(lambda a, _b: 0.99 if a.startswith("syn a ") else 0.10)
    bi_dummy = CallablePairScorer(lambda a, _b: 0.90 if a.startswith("syn a ") else 0.20)

    report = run_teacher_vs_cross_encoder_on_tuning(
        csv_path=csv_path,
        cache_path=tmp_path / "cache.json",
        report_path=tmp_path / "report.json",
        model="fake-teacher",
        fallback_model=None,
        batch_size=3,
        client_factory=lambda _m: CallableLLMClient(fake_teacher),
        ce_scorer=ce_dummy,
        bi_scorer=bi_dummy,
    )
    tm = report["teacher_model"]["metrics_vs_human"]
    assert tm["tp"] == 1
    assert tm["fp"] == 1
    assert tm["fn"] == 1
    assert tm["tn"] == 2
    assert report["teacher_model"]["mistake_counts"] == {
        "total_mistakes": 2,
        "false_positives": 1,
        "false_negatives": 1,
    }
    assert report["cross_encoder_comparison_same_100_pairs"]["best_cross_encoder_at_0_50"]["precision"] == 1.0


def test_build_aicredits_client_and_provider_resolution(monkeypatch) -> None:
    from scripts.eval_teacher_tuning import build_aicredits_client, resolve_teacher_provider

    monkeypatch.setenv("AICREDITS_API_KEY", "sk-live-secret-should-redact")
    monkeypatch.setenv("AICREDITS_BASE_URL", "https://api.aicredits.in/v1")

    prov, model = resolve_teacher_provider("auto", None)
    assert prov == "aicredits"
    assert model == "deepseek/deepseek-v4.1-flash"

    client = build_aicredits_client()
    assert client.base_url == "https://api.aicredits.in/v1"
    assert client.model == "deepseek/deepseek-v4.1-flash"
    assert "sk-live-secret-should-redact" not in repr(client)


def test_run_teacher_test_evaluation_alone_and_filtered(tmp_path: Path) -> None:
    from scripts.eval_teacher_tuning import (
        load_blinded_split_records,
        run_teacher_test_evaluation,
    )

    csv_path = tmp_path / "pairs_labelled.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_a_label", "node_a_sentence", "node_b_label", "node_b_sentence", "label"])
        for i in range(4):
            w.writerow([f"syn a {i}", f"Sent A {i}", f"syn b {i}", f"Sent B {i}", "1"])
        for i in range(6):
            w.writerow([f"neg a {i}", f"Neg A {i}", f"neg b {i}", f"Neg B {i}", "0"])

    test_recs = load_blinded_split_records(csv_path, split="test", seed=42)
    assert len(test_recs) == 5
    oracle = {(r.blinded.term_a, r.blinded.term_b): r.gold_label for r in test_recs}

    calls_seen: list[int] = []

    def fake_teacher(prompt: str, _sys: str = "") -> str:
        items = json.loads(prompt.split("\n\n", 1)[1])
        calls_seen.append(len(items))
        for it in items:
            assert "label" not in it
        return json.dumps(
            [
                {
                    "id": it["id"],
                    "reason": "matched",
                    "same_concept": bool(oracle[(it["term_a"], it["term_b"])]),
                }
                for it in items
            ]
        )

    # Filter drops negatives and 1st positive, passes remaining positive + 1 negative (2 survivors)
    ce_dummy = CallablePairScorer(lambda a, _b: 0.90 if (a.startswith("syn a ") or a == "neg a 0") else 0.05)
    bi_dummy = CallablePairScorer(lambda a, _b: 0.80 if (a.startswith("syn a ") or a == "neg a 0") else 0.10)

    report = run_teacher_test_evaluation(
        csv_path=csv_path,
        alone_cache_path=tmp_path / "alone.json",
        filtered_cache_path=tmp_path / "filtered.json",
        report_path=tmp_path / "test_report.json",
        provider="aicredits",
        model="deepseek/deepseek-v4.1-flash",
        batch_size=10,
        client_factory=lambda _m: CallableLLMClient(fake_teacher),
        ce_scorer=ce_dummy,
        bi_scorer=bi_dummy,
    )
    assert report["gate_0_85_precision_and_recall_passed"] is True
    assert report["deepseek_alone"]["metrics"]["precision"] == 1.0
    assert report["deepseek_alone"]["metrics"]["recall"] == 1.0
    assert report["two_stage_filter_then_deepseek"]["survivors_count"] < 5
    assert len(calls_seen) == 2  # 1 batch for alone (5 pairs), 1 batch for filtered survivors!
