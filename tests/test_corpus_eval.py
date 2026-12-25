"""Unit tests for hand-labelled corpus pair loading and stratified tuning/test splitting."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from scripts.eval_corpus_pairs import load_labelled_pairs_with_counts, stratified_half_split


def test_load_labelled_pairs_drops_blanks_and_counts_labels(tmp_path: Path) -> None:
    csv_file = tmp_path / "pairs.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_a_id", "node_a_label", "node_b_id", "node_b_label", "label"])
        w.writerow(["a", "deep_network", "b", "deep neural network", "1"])
        w.writerow(["c", "cpu", "d", "gpu", "0"])
        w.writerow(["e", "ram", "f", "memory", ""])
        w.writerow(["g", "cache", "h", "l1 cache", "  "])
        w.writerow(["i", "disk", "j", "hard drive", "1"])

    res = load_labelled_pairs_with_counts(csv_file)
    assert res.total_rows == 5
    assert res.ones_count == 2
    assert res.zeros_count == 1
    assert res.blank_count == 2
    assert len(res.pairs) == 3
    assert res.pairs[0].term_a == "deep network"


def test_load_labelled_pairs_rejects_invalid_label(tmp_path: Path) -> None:
    csv_file = tmp_path / "bad.csv"
    csv_file.write_text(
        "node_a_label,node_b_label,label\ncpu,ram,maybe\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="invalid label"):
        load_labelled_pairs_with_counts(csv_file)


def test_stratified_half_split_preserves_positive_share(tmp_path: Path) -> None:
    csv_file = tmp_path / "pairs.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["node_a_label", "node_b_label", "label"])
        for i in range(10):
            w.writerow([f"p{i}_a", f"p{i}_b", "1"])
        for i in range(30):
            w.writerow([f"n{i}_a", f"n{i}_b", "0"])

    loaded = load_labelled_pairs_with_counts(csv_file)
    tune, test = stratified_half_split(loaded.pairs, seed=42)
    assert len(tune) == 20 and len(test) == 20
    assert sum(p.label == 1 for p in tune) == 5
    assert sum(p.label == 1 for p in test) == 5
    # Verify disjoint splits
    tune_keys = {(p.term_a, p.term_b) for p in tune}
    test_keys = {(p.term_a, p.term_b) for p in test}
    assert tune_keys.isdisjoint(test_keys)
