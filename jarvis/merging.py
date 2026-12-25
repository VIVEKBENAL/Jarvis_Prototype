"""WordNet/SimLex-999 dataset building, similarity evaluation, and reversible entity merging."""

from __future__ import annotations

import csv
import io
import math
import os
import random
import re
import urllib.request
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Protocol, Sequence, runtime_checkable

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from .graph import KnowledgeGraph
from .models import MergeProposal, MergeRecord, normalize_concept

_SIMLEX_URL = "https://fh295.github.io/SimLex-999.zip"
_WHITESPACE_RE = re.compile(r"\s+")
_SURFACE_STRIP_RE = re.compile(r"[^a-z0-9]+")


def clean_term(raw: str) -> str:
    """Convert a WordNet lemma or entity name into a clean lowercase surface string."""
    replaced = raw.replace("_", " ").strip()
    return _WHITESPACE_RE.sub(" ", replaced).lower()


def surface_canonical_key(raw: str) -> str:
    """Strip case, whitespace, and punctuation to detect trivial surface variants."""
    return _SURFACE_STRIP_RE.sub("", raw.lower())


def canonical_pair_key(term_a: str, term_b: str) -> tuple[str, str]:
    """Return a deterministic unordered canonical key for an entity/word pair."""
    a = normalize_concept(clean_term(term_a))
    b = normalize_concept(clean_term(term_b))
    return (a, b) if a <= b else (b, a)


def is_trivial_variant(term_a: str, term_b: str) -> bool:
    """Return True if two terms differ only in case, whitespace, or punctuation."""
    a_clean = clean_term(term_a)
    b_clean = clean_term(term_b)
    if not a_clean or not b_clean:
        return True
    if normalize_concept(a_clean) == normalize_concept(b_clean):
        return True
    return surface_canonical_key(a_clean) == surface_canonical_key(b_clean)


@dataclass(frozen=True)
class LabeledPair:
    """A binary entity-merge evaluation pair."""

    term_a: str
    term_b: str
    label: int
    relation_type: str


@dataclass(frozen=True)
class SimLexPair:
    """A single entry from the SimLex-999 lexical similarity benchmark."""

    word1: str
    word2: str
    pos: str
    simlex999: float
    assoc_usf: float


@dataclass
class SimLexDataset:
    """Parsed SimLex-999 dataset plus normalized unordered pair index."""

    pairs: list[SimLexPair]
    pair_keys: set[tuple[str, str]]

    def to_labeled_pairs(self, similarity_threshold: float = 6.0) -> list[LabeledPair]:
        """Convert SimLex-999 continuous ratings to binary merge labels at a stated cutoff."""
        return [
            LabeledPair(
                term_a=p.word1,
                term_b=p.word2,
                label=1 if p.simlex999 >= similarity_threshold else 0,
                relation_type="simlex_pos" if p.simlex999 >= similarity_threshold else "simlex_neg",
            )
            for p in self.pairs
        ]


def load_simlex999(
    simlex_path: str | Path = Path("data/simlex/SimLex-999.txt"),
    download_if_missing: bool = True,
) -> SimLexDataset:
    """Load SimLex-999 from disk, downloading from the official archive if requested."""
    path = Path(simlex_path)
    if not path.exists():
        if not download_if_missing:
            raise FileNotFoundError(f"SimLex-999 file not found: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        raw_zip = urllib.request.urlopen(_SIMLEX_URL, timeout=30).read()
        with zipfile.ZipFile(io.BytesIO(raw_zip)) as zf:
            found = False
            for name in zf.namelist():
                if name.endswith("SimLex-999.txt"):
                    path.write_bytes(zf.read(name))
                    found = True
                    break
            if not found:
                raise RuntimeError("SimLex-999.txt was not found inside downloaded archive")

    pairs: list[SimLexPair] = []
    pair_keys: set[tuple[str, str]] = set()
    with path.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter="\t")
        for row in reader:
            w1 = clean_term(row["word1"])
            w2 = clean_term(row["word2"])
            pair = SimLexPair(
                word1=w1,
                word2=w2,
                pos=row["POS"].strip(),
                simlex999=float(row["SimLex999"]),
                assoc_usf=float(row["Assoc(USF)"]),
            )
            pairs.append(pair)
            pair_keys.add(canonical_pair_key(w1, w2))

    return SimLexDataset(pairs=pairs, pair_keys=pair_keys)


@dataclass
class WordNetDataset:
    """Word-disjoint train/val/test WordNet pairs plus provenance statistics."""

    train: list[LabeledPair]
    val: list[LabeledPair]
    test: list[LabeledPair]
    stats: dict[str, Any]


def _default_wordnet() -> Any:
    import nltk
    from nltk.corpus import wordnet as wn

    try:
        wn.ensure_loaded()
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
        wn.ensure_loaded()
    return wn


def _split_counts(pairs: Sequence[LabeledPair]) -> dict[str, Any]:
    pos = sum(1 for p in pairs if p.label == 1)
    neg = len(pairs) - pos
    by_type: dict[str, int] = {}
    for p in pairs:
        by_type[p.relation_type] = by_type.get(p.relation_type, 0) + 1
    words = {tok for p in pairs for term in (p.term_a, p.term_b) for tok in term.split()}
    terms = {p.term_a for p in pairs} | {p.term_b for p in pairs}
    return {
        "total": len(pairs),
        "positive": pos,
        "negative": neg,
        "by_relation_type": dict(sorted(by_type.items())),
        "unique_terms": len(terms),
        "unique_words": len(words),
    }


def _balance_split_pairs(
    pairs: list[LabeledPair],
    max_pos: int | None,
    max_neg_ratio: float | None,
    rng: random.Random,
) -> list[LabeledPair]:
    positives = [p for p in pairs if p.label == 1]
    negatives = [p for p in pairs if p.label == 0]
    positives.sort(key=lambda p: canonical_pair_key(p.term_a, p.term_b))
    rng.shuffle(positives)
    if max_pos is not None and len(positives) > max_pos:
        positives = positives[:max_pos]

    if max_neg_ratio is not None and positives:
        target_neg = max(1, int(round(len(positives) * max_neg_ratio)))
    else:
        target_neg = len(negatives)

    # Stratified sampling across hard negative subtypes (antonym, hypernym, sibling)
    by_sub: dict[str, list[LabeledPair]] = {}
    for neg in negatives:
        by_sub.setdefault(neg.relation_type, []).append(neg)
    for sub_list in by_sub.values():
        sub_list.sort(key=lambda p: canonical_pair_key(p.term_a, p.term_b))
        rng.shuffle(sub_list)

    selected_neg: list[LabeledPair] = []
    if by_sub:
        remaining = target_neg
        subtypes = sorted(by_sub.keys())
        # First take equal quota from each subtype, then fill any leftover evenly
        while remaining > 0 and any(by_sub[s] for s in subtypes):
            active = [s for s in subtypes if by_sub[s]]
            per_sub = max(1, remaining // len(active))
            progressed = False
            for s in active:
                if remaining <= 0:
                    break
                take = min(per_sub, remaining, len(by_sub[s]))
                if take > 0:
                    selected_neg.extend(by_sub[s][:take])
                    del by_sub[s][:take]
                    remaining -= take
                    progressed = True
            if not progressed:
                break

    combined = positives + selected_neg
    rng.shuffle(combined)
    return combined


def build_wordnet_dataset(
    seed: int = 42,
    simlex_pair_keys: set[tuple[str, str]] | None = None,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    max_pos_per_split: dict[str, int] | None = None,
    max_neg_ratio: float | None = 1.5,
    wn_corpus: Any | None = None,
) -> WordNetDataset:
    """Build a leak-free, word-disjoint WordNet pair dataset excluding SimLex-999 train/val pairs."""
    if train_ratio <= 0 or val_ratio <= 0 or (train_ratio + val_ratio) >= 1.0:
        raise ValueError("train_ratio and val_ratio must be positive and sum to < 1.0")

    wn = _default_wordnet() if wn_corpus is None else wn_corpus
    rng = random.Random(seed)
    simlex_keys = simlex_pair_keys or set()

    pos_map: dict[tuple[str, str], LabeledPair] = {}
    neg_map: dict[tuple[str, str], LabeledPair] = {}
    neg_priority = {"antonym": 3, "hypernym": 2, "sibling": 1}

    dropped_case_or_punct = 0

    def _register_candidate(term_a: str, term_b: str, label: int, rel_type: str) -> None:
        nonlocal dropped_case_or_punct
        a = clean_term(term_a)
        b = clean_term(term_b)
        if is_trivial_variant(a, b):
            dropped_case_or_punct += 1
            return
        key = canonical_pair_key(a, b)
        pair = LabeledPair(term_a=key[0], term_b=key[1], label=label, relation_type=rel_type)
        if label == 1:
            pos_map.setdefault(key, pair)
        else:
            prev = neg_map.get(key)
            if prev is None or neg_priority.get(rel_type, 0) > neg_priority.get(prev.relation_type, 0):
                neg_map[key] = pair

    synsets = sorted(wn.all_synsets(), key=lambda s: s.name())

    # 1. Synonyms (positives) and Antonyms (hard negatives)
    for syn in synsets:
        lemmas = list(syn.lemmas())
        cleaned_names = []
        seen_names: set[str] = set()
        for lem in lemmas:
            name = clean_term(lem.name())
            if name and name not in seen_names:
                seen_names.add(name)
                cleaned_names.append(name)

        for i in range(len(cleaned_names)):
            for j in range(i + 1, len(cleaned_names)):
                _register_candidate(cleaned_names[i], cleaned_names[j], 1, "synonym")

        for lem in lemmas:
            src_name = clean_term(lem.name())
            for ant in lem.antonyms():
                _register_candidate(src_name, clean_term(ant.name()), 0, "antonym")

    # 2. Direct Hypernyms (hard negatives)
    for syn in synsets:
        child_names = sorted({clean_term(l.name()) for l in syn.lemmas()})[:3]
        for parent in sorted(syn.hypernyms(), key=lambda s: s.name()):
            parent_names = sorted({clean_term(l.name()) for l in parent.lemmas()})[:3]
            for c in child_names:
                for p in parent_names:
                    _register_candidate(c, p, 0, "hypernym")

    # 3. Siblings / Co-hyponyms sharing a direct parent synset (hard negatives)
    for parent in synsets:
        children = sorted(parent.hyponyms(), key=lambda s: s.name())
        if len(children) < 2:
            continue
        # Cap branching factor on ultra-broad parents to avoid quadratic explosion
        if len(children) > 12:
            step = max(1, len(children) // 12)
            children = children[::step][:12]
        rep_names = [
            sorted({clean_term(l.name()) for l in ch.lemmas()})[:2]
            for ch in children
        ]
        for i in range(len(children)):
            for j in range(i + 1, len(children)):
                for a in rep_names[i]:
                    for b in rep_names[j]:
                        _register_candidate(a, b, 0, "sibling")

    # Enforce strict positive/negative disjointness (WordNet polysemy can create overlaps)
    conflicted_keys = set(pos_map.keys()) & set(neg_map.keys())
    for key in conflicted_keys:
        pos_map.pop(key, None)
        neg_map.pop(key, None)

    assert set(pos_map.keys()).isdisjoint(set(neg_map.keys())), (
        "Found pair(s) labelled both positive and negative"
    )

    all_pairs = list(pos_map.values()) + list(neg_map.values())

    # Word-level vocabulary partitioning so NO word token appears in more than one split
    all_words = sorted({tok for p in all_pairs for term in (p.term_a, p.term_b) for tok in term.split()})
    rng.shuffle(all_words)

    n_words = len(all_words)
    n_train = max(1, int(n_words * train_ratio))
    n_val = max(1, int(n_words * val_ratio))
    train_words = set(all_words[:n_train])
    val_words = set(all_words[n_train : n_train + n_val])
    test_words = set(all_words[n_train + n_val :])

    raw_splits: dict[str, list[LabeledPair]] = {"train": [], "val": [], "test": []}
    dropped_cross_split = 0
    dropped_simlex = {"train": 0, "val": 0}

    for pair in all_pairs:
        words_a = set(pair.term_a.split())
        words_b = set(pair.term_b.split())
        combined_words = words_a | words_b
        if combined_words <= train_words:
            split_name = "train"
        elif combined_words <= val_words:
            split_name = "val"
        elif combined_words <= test_words:
            split_name = "test"
        else:
            dropped_cross_split += 1
            continue

        if split_name in ("train", "val"):
            if canonical_pair_key(pair.term_a, pair.term_b) in simlex_keys:
                dropped_simlex[split_name] += 1
                continue

        raw_splits[split_name].append(pair)

    limits = max_pos_per_split or {"train": 4000, "val": 1000, "test": 1000}
    train_pairs = _balance_split_pairs(raw_splits["train"], limits.get("train"), max_neg_ratio, rng)
    val_pairs = _balance_split_pairs(raw_splits["val"], limits.get("val"), max_neg_ratio, rng)
    test_pairs = _balance_split_pairs(raw_splits["test"], limits.get("test"), max_neg_ratio, rng)

    # Verify zero word overlap across splits and zero SimLex leakage into train/val
    def _word_set(ps: Sequence[LabeledPair]) -> set[str]:
        return {tok for p in ps for term in (p.term_a, p.term_b) for tok in term.split()}

    w_train, w_val, w_test = _word_set(train_pairs), _word_set(val_pairs), _word_set(test_pairs)
    assert w_train.isdisjoint(w_val), "Word overlap detected between train and val"
    assert w_train.isdisjoint(w_test), "Word overlap detected between train and test"
    assert w_val.isdisjoint(w_test), "Word overlap detected between val and test"

    train_keys = {canonical_pair_key(p.term_a, p.term_b) for p in train_pairs}
    val_keys = {canonical_pair_key(p.term_a, p.term_b) for p in val_pairs}
    assert train_keys.isdisjoint(simlex_keys), "SimLex-999 pair leaked into train"
    assert val_keys.isdisjoint(simlex_keys), "SimLex-999 pair leaked into val"

    stats = {
        "seed": seed,
        "dropped_case_or_punct": dropped_case_or_punct,
        "dropped_conflicted_pos_neg": len(conflicted_keys),
        "dropped_cross_split": dropped_cross_split,
        "dropped_simlex_train": dropped_simlex["train"],
        "dropped_simlex_val": dropped_simlex["val"],
        "pre_balance_counts": {
            name: _split_counts(items) for name, items in raw_splits.items()
        },
        "final_counts": {
            "train": _split_counts(train_pairs),
            "val": _split_counts(val_pairs),
            "test": _split_counts(test_pairs),
        },
    }
    return WordNetDataset(train=train_pairs, val=val_pairs, test=test_pairs, stats=stats)


@dataclass(frozen=True)
class BinaryMetrics:
    """Precision, recall, F1, F0.5, and error breakdown for binary entity merging."""

    threshold: float
    tp: int
    fp: int
    fn: int
    tn: int
    precision: float
    recall: float
    f1: float
    f05: float
    support_pos: int
    support_neg: int
    false_merge_by_type: dict[str, int] = field(default_factory=dict)
    neg_counts_by_type: dict[str, int] = field(default_factory=dict)


def _f_beta(precision: float, recall: float, beta: float) -> float:
    if precision == 0.0 and recall == 0.0:
        return 0.0
    b2 = beta * beta
    denom = b2 * precision + recall
    return ((1.0 + b2) * precision * recall / denom) if denom > 0.0 else 0.0


def compute_binary_metrics(
    pairs: Sequence[LabeledPair],
    scores: Sequence[float],
    threshold: float,
) -> BinaryMetrics:
    """Compute Precision, Recall, F1, F0.5, and hard-negative false-merge counts."""
    if len(pairs) != len(scores):
        raise ValueError("pairs and scores must have equal length")

    tp = fp = fn = tn = 0
    false_merge_by_type: dict[str, int] = {}
    neg_counts_by_type: dict[str, int] = {}

    for pair, score in zip(pairs, scores):
        pred = 1 if score >= threshold else 0
        if pair.label == 1:
            if pred == 1:
                tp += 1
            else:
                fn += 1
        else:
            neg_counts_by_type[pair.relation_type] = (
                neg_counts_by_type.get(pair.relation_type, 0) + 1
            )
            if pred == 1:
                fp += 1
                false_merge_by_type[pair.relation_type] = (
                    false_merge_by_type.get(pair.relation_type, 0) + 1
                )
            else:
                tn += 1

    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f1 = _f_beta(precision, recall, beta=1.0)
    f05 = _f_beta(precision, recall, beta=0.5)

    return BinaryMetrics(
        threshold=float(threshold),
        tp=tp,
        fp=fp,
        fn=fn,
        tn=tn,
        precision=precision,
        recall=recall,
        f1=f1,
        f05=f05,
        support_pos=tp + fn,
        support_neg=fp + tn,
        false_merge_by_type=dict(sorted(false_merge_by_type.items())),
        neg_counts_by_type=dict(sorted(neg_counts_by_type.items())),
    )


def select_precision_threshold(
    pairs: Sequence[LabeledPair],
    scores: Sequence[float],
    *,
    beta: float = 0.5,
    min_precision: float | None = 0.85,
    candidate_thresholds: Sequence[float] | None = None,
) -> BinaryMetrics:
    """Choose a decision threshold on validation pairs favoring precision."""
    if not pairs:
        raise ValueError("Cannot select threshold on empty pair sequence")

    candidates = (
        list(candidate_thresholds)
        if candidate_thresholds is not None
        else [round(0.30 + 0.01 * i, 2) for i in range(70)]
    )
    evaluated = [compute_binary_metrics(pairs, scores, th) for th in candidates]

    if min_precision is not None:
        meeting_floor = [m for m in evaluated if m.precision >= min_precision and m.tp > 0]
        if meeting_floor:
            return max(
                meeting_floor,
                key=lambda m: (m.f1, m.f05, m.precision, m.recall, m.threshold),
            )

    return max(
        evaluated,
        key=lambda m: (_f_beta(m.precision, m.recall, beta=beta), m.precision, m.recall, m.threshold),
    )


def spearman_correlation(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Compute Spearman rank correlation coefficient without external dependency issues."""
    from scipy.stats import spearmanr

    res = spearmanr(xs, ys)
    val = float(res.statistic)
    return 0.0 if math.isnan(val) else val


def base_rate_adjusted_precision(
    metrics: BinaryMetrics,
    positive_prevalence: float = 0.05,
) -> float:
    """Compute expected precision under a target base rate (e.g. 1/20 = 0.05) via Bayes' rule."""
    if not (0.0 < positive_prevalence < 1.0):
        raise ValueError("positive_prevalence must be in (0.0, 1.0)")
    tpr = metrics.tp / metrics.support_pos if metrics.support_pos > 0 else 0.0
    fpr = metrics.fp / metrics.support_neg if metrics.support_neg > 0 else 0.0
    num = positive_prevalence * tpr
    denom = num + (1.0 - positive_prevalence) * fpr
    return (num / denom) if denom > 0.0 else 0.0


@runtime_checkable
class PairScorer(Protocol):
    """Protocol for scoring similarity of concept term pairs in [0, 1]."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return cosine/similarity scores corresponding to each (term_a, term_b) pair."""
        ...


class CallablePairScorer:
    """Adapter wrapping a Python callable as a PairScorer."""

    def __init__(self, fn: Callable[[str, str], float]) -> None:
        self._fn = fn

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        return [float(self._fn(a, b)) for a, b in pairs]


class SentenceTransformerScorer:
    """Cosine-similarity pair scorer backed by a SentenceTransformer model."""

    def __init__(
        self,
        model_name_or_path: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 256,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name_or_path = model_name_or_path
        self.batch_size = batch_size
        self.model = SentenceTransformer(model_name_or_path, device=device)

    def encode_labels(self, labels: Sequence[str]) -> Any:
        """Encode concept labels into L2-normalized float32 embeddings once in batches."""
        return self.model.encode(
            list(labels),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        unique_terms = list(dict.fromkeys(t for pair in pairs for t in pair))
        embeddings = self.encode_labels(unique_terms)
        index = {term: idx for idx, term in enumerate(unique_terms)}
        scores: list[float] = []
        for a, b in pairs:
            va = embeddings[index[a]]
            vb = embeddings[index[b]]
            scores.append(float((va * vb).sum()))
        return scores


class CrossEncoderScorer:
    """Pair verifier backed by a SentenceTransformers CrossEncoder with sigmoid probability."""

    def __init__(
        self,
        model_name_or_path: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
        batch_size: int = 256,
        device: str | None = None,
    ) -> None:
        import torch
        from sentence_transformers import CrossEncoder

        self.model_name_or_path = model_name_or_path
        self.batch_size = batch_size
        self.model = CrossEncoder(
            model_name_or_path,
            num_labels=1,
            device=device,
            activation_fn=torch.nn.Sigmoid(),
        )

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        preds = self.model.predict(
            list(pairs),
            batch_size=self.batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
        )
        return [float(x) for x in preds]


def evaluate_two_stage_pipeline(
    pairs: Sequence[LabeledPair],
    stage1_scores: Sequence[float],
    stage2_scores: Sequence[float],
    stage1_threshold: float,
    stage2_threshold: float,
) -> BinaryMetrics:
    """Evaluate end-to-end two-stage gating: positive iff s1 >= th1 and s2 >= th2."""
    if not (len(pairs) == len(stage1_scores) == len(stage2_scores)):
        raise ValueError("pairs, stage1_scores, and stage2_scores must have equal length")

    effective_scores = [
        float(s2) if s1 >= stage1_threshold else -1.0
        for s1, s2 in zip(stage1_scores, stage2_scores)
    ]
    metrics = compute_binary_metrics(pairs, effective_scores, stage2_threshold)
    return metrics


def select_two_stage_thresholds(
    pairs: Sequence[LabeledPair],
    stage1_scores: Sequence[float],
    stage2_scores: Sequence[float],
    *,
    min_precision: float = 0.90,
    stage1_grid: Sequence[float] | None = None,
    stage2_grid: Sequence[float] | None = None,
) -> tuple[float, float, BinaryMetrics]:
    """Select (tau_stage1, tau_stage2) on validation pairs maximizing recall at min_precision."""
    if not pairs:
        raise ValueError("Cannot select thresholds on empty pair sequence")

    g1 = list(stage1_grid) if stage1_grid is not None else [
        round(0.30 + 0.05 * i, 2) for i in range(12)
    ]
    g2 = list(stage2_grid) if stage2_grid is not None else [
        round(0.10 + 0.02 * i, 2) for i in range(45)
    ]

    best_tuple: tuple[float, float, BinaryMetrics] | None = None
    best_key: tuple[int, float, float, float] | None = None

    for th1 in g1:
        effective = [
            float(s2) if s1 >= th1 else -1.0
            for s1, s2 in zip(stage1_scores, stage2_scores)
        ]
        for th2 in g2:
            m = compute_binary_metrics(pairs, effective, th2)
            met = 1 if (m.precision >= min_precision and m.tp > 0) else 0
            rank_key = (
                met,
                m.recall if met else m.f05,
                m.f1,
                m.precision,
            )
            if best_key is None or rank_key > best_key:
                best_key = rank_key
                best_tuple = (float(th1), float(th2), m)

    assert best_tuple is not None
    return best_tuple


class EntityMerger:
    """Proposes and optionally applies high-precision concept node merges."""

    def __init__(
        self,
        scorer: PairScorer | Callable[[str, str], float],
        threshold: float = 0.85,
        verifier: PairScorer | Callable[[str, str], float] | None = None,
        verifier_threshold: float | None = None,
    ) -> None:
        if not isinstance(scorer, PairScorer):
            scorer = CallablePairScorer(scorer)
        if verifier is not None and not isinstance(verifier, PairScorer):
            verifier = CallablePairScorer(verifier)
        self.scorer: PairScorer = scorer
        self.threshold = float(threshold)
        self.verifier: PairScorer | None = verifier
        self.verifier_threshold = (
            float(verifier_threshold)
            if verifier_threshold is not None
            else (0.85 if verifier is not None else None)
        )

    def propose_merges(
        self,
        graph: KnowledgeGraph,
        *,
        threshold: float | None = None,
        verifier_threshold: float | None = None,
        candidate_pairs: Iterable[tuple[str, str]] | None = None,
        drop_self_loops: bool = True,
    ) -> list[MergeProposal]:
        """Dry-run: score candidate pairs (and optional stage-2 verifier) without mutating graph."""
        cutoff = self.threshold if threshold is None else float(threshold)
        node_ids = sorted(graph.nodes.keys())
        if len(node_ids) < 2:
            return []

        if candidate_pairs is None:
            raw_pairs = [
                (node_ids[i], node_ids[j])
                for i in range(len(node_ids))
                for j in range(i + 1, len(node_ids))
            ]
        else:
            seen_pair_keys: set[tuple[str, str]] = set()
            raw_pairs = []
            for a, b in candidate_pairs:
                na = graph._resolve_node_id(a)
                nb = graph._resolve_node_id(b)
                if na in graph.nodes and nb in graph.nodes and na != nb:
                    pk = (na, nb) if na <= nb else (nb, na)
                    if pk not in seen_pair_keys:
                        seen_pair_keys.add(pk)
                        raw_pairs.append(pk)

        if not raw_pairs:
            return []

        label_pairs = [
            (graph.nodes[a].label, graph.nodes[b].label) for a, b in raw_pairs
        ]
        stage1_scores = self.scorer.score_pairs(label_pairs)

        candidates: list[tuple[tuple[str, str], tuple[str, str], float]] = []
        for pair_ids, labels, s1 in zip(raw_pairs, label_pairs, stage1_scores):
            if s1 >= cutoff:
                candidates.append((pair_ids, labels, float(s1)))

        if not candidates:
            return []

        if self.verifier is not None:
            v_cutoff = (
                self.verifier_threshold
                if verifier_threshold is None
                else float(verifier_threshold)
            )
            assert v_cutoff is not None
            stage2_scores = self.verifier.score_pairs([c[1] for c in candidates])
            verified = [
                (pair_ids, s2, s1)
                for (pair_ids, _labels, s1), s2 in zip(candidates, stage2_scores)
                if s2 >= v_cutoff
            ]
        else:
            verified = [(pair_ids, s1, None) for pair_ids, _labels, s1 in candidates]

        proposals: list[MergeProposal] = []
        for (id_a, id_b), final_score, s1_score in verified:
            # Keep the higher-degree (or lexicographically first) node as surviving target
            deg_a = len(graph.neighbors(id_a))
            deg_b = len(graph.neighbors(id_b))
            if deg_b > deg_a:
                source_id, target_id = id_a, id_b
            else:
                source_id, target_id = id_b, id_a

            self_loops, conflict_notes = graph.preview_merge(
                source_id, target_id, drop_self_loops=drop_self_loops
            )
            proposals.append(
                MergeProposal(
                    source_id=source_id,
                    target_id=target_id,
                    source_label=graph.nodes[source_id].label,
                    target_label=graph.nodes[target_id].label,
                    score=float(final_score),
                    stage1_score=s1_score,
                    would_drop_self_loops=self_loops,
                    conflict_previews=conflict_notes,
                )
            )

        proposals.sort(key=lambda p: (-p.score, p.source_id, p.target_id))
        return proposals

    def apply_merges(
        self,
        graph: KnowledgeGraph,
        proposals: Sequence[MergeProposal],
        drop_self_loops: bool = True,
    ) -> list[MergeRecord]:
        """Apply non-overlapping MergeProposals to the graph and return MergeRecords."""
        applied: list[MergeRecord] = []
        for prop in proposals:
            if prop.source_id not in graph.nodes or prop.target_id not in graph.nodes:
                continue
            if prop.source_id == prop.target_id:
                continue
            rec = graph.merge_nodes(
                prop.source_id,
                prop.target_id,
                score=prop.score,
                reason="entity_merger",
                drop_self_loops=drop_self_loops,
            )
            applied.append(rec)
        return applied


def export_unlabelled_graph_pairs(
    graph: KnowledgeGraph,
    output_csv: str | Path,
    *,
    limit: int = 200,
    scorer: PairScorer | None = None,
) -> Path:
    """Export up to `limit` node pairs with blank `label` column for manual human annotation."""
    node_ids = sorted(graph.nodes.keys())
    raw_pairs = [
        (node_ids[i], node_ids[j])
        for i in range(len(node_ids))
        for j in range(i + 1, len(node_ids))
    ]
    label_pairs = [(graph.nodes[a].label, graph.nodes[b].label) for a, b in raw_pairs]
    if scorer is not None and label_pairs:
        scores = scorer.score_pairs(label_pairs)
        ranked = sorted(
            zip(raw_pairs, label_pairs, scores),
            key=lambda item: (-item[2], item[0][0], item[0][1]),
        )[:limit]
    else:
        ranked = [
            (pair, labels, None)
            for pair, labels in list(zip(raw_pairs, label_pairs))[:limit]
        ]

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["node_a_id", "node_a_label", "node_b_id", "node_b_label", "score", "label"])
        for (id_a, id_b), (lab_a, lab_b), score in ranked:
            writer.writerow(
                [
                    id_a,
                    lab_a,
                    id_b,
                    lab_b,
                    f"{score:.6f}" if score is not None else "",
                    "",
                ]
            )
    return out_path


def export_mixed_unlabelled_pairs(
    graph: KnowledgeGraph,
    output_csv: str | Path,
    *,
    high_sim_count: int = 150,
    random_count: int = 50,
    scorer: PairScorer | None = None,
    seed: int = 42,
    source_sentence_lookup: Callable[[str], str] | dict[str, str] | None = None,
    progress_fn: Callable[[str], None] | None = None,
) -> Path:
    """Export shuffled high-similarity + random unlabelled pairs without score columns."""
    import numpy as np

    node_ids = sorted(graph.nodes.keys())
    if len(node_ids) < 2:
        raise ValueError("Graph must contain at least 2 nodes to export candidate pairs")

    labels = [graph.nodes[nid].label for nid in node_ids]
    n = len(node_ids)
    total_possible = n * (n - 1) // 2
    high_target = min(high_sim_count, total_possible)

    selected_indices: list[tuple[int, int]] = []
    selected_set: set[tuple[int, int]] = set()

    if high_target > 0 and scorer is not None:
        if hasattr(scorer, "encode_labels") and callable(scorer.encode_labels):
            if progress_fn is not None:
                progress_fn(f"Encoding {n} node labels in batches...")
            emb = scorer.encode_labels(labels)
            if progress_fn is not None:
                progress_fn(f"Scoring {total_possible:,} candidate pairs via matrix multiply...")
            sim_mat = emb @ emb.T
            np.fill_diagonal(sim_mat, -np.inf)
            iu, ju = np.triu_indices(n, k=1)
            upper_sims = sim_mat[iu, ju]
            if len(upper_sims) <= high_target:
                top_pos = np.argsort(-upper_sims)
            else:
                part = np.argpartition(-upper_sims, high_target)[:high_target]
                top_pos = part[np.argsort(-upper_sims[part])]
            for idx in top_pos:
                pair_ij = (int(iu[idx]), int(ju[idx]))
                selected_indices.append(pair_ij)
                selected_set.add(pair_ij)
        else:
            raw_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
            scores = scorer.score_pairs([(labels[i], labels[j]) for i, j in raw_pairs])
            ranked_idx = sorted(
                range(len(raw_pairs)),
                key=lambda k: (-scores[k], raw_pairs[k][0], raw_pairs[k][1]),
            )[:high_target]
            for k in ranked_idx:
                pair_ij = raw_pairs[k]
                selected_indices.append(pair_ij)
                selected_set.add(pair_ij)

    rng = random.Random(seed)
    rem_target = min(random_count, total_possible - len(selected_set))
    if progress_fn is not None:
        progress_fn(
            f"Selected {len(selected_indices)} high-similarity pairs; sampling {rem_target} random pairs..."
        )
    if rem_target > 0:
        if total_possible <= 200_000:
            remaining_pool = [
                (i, j)
                for i in range(n)
                for j in range(i + 1, n)
                if (i, j) not in selected_set
            ]
            sampled = rng.sample(remaining_pool, rem_target)
            selected_indices.extend(sampled)
        else:
            target_total = len(selected_indices) + rem_target
            while len(selected_indices) < target_total:
                i = rng.randrange(n)
                j = rng.randrange(n)
                if i == j:
                    continue
                pair_ij = (i, j) if i < j else (j, i)
                if pair_ij not in selected_set:
                    selected_set.add(pair_ij)
                    selected_indices.append(pair_ij)

    rng.shuffle(selected_indices)
    if progress_fn is not None:
        progress_fn(f"Writing {len(selected_indices)} pairs to {output_csv}...")

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        if source_sentence_lookup is not None:
            writer.writerow(
                [
                    "node_a_id",
                    "node_a_label",
                    "node_a_sentence",
                    "node_b_id",
                    "node_b_label",
                    "node_b_sentence",
                    "label",
                ]
            )
            for i, j in selected_indices:
                id_a, id_b = node_ids[i], node_ids[j]
                sent_a = (
                    source_sentence_lookup.get(id_a, "")
                    if isinstance(source_sentence_lookup, dict)
                    else source_sentence_lookup(id_a)
                )
                sent_b = (
                    source_sentence_lookup.get(id_b, "")
                    if isinstance(source_sentence_lookup, dict)
                    else source_sentence_lookup(id_b)
                )
                writer.writerow([id_a, labels[i], sent_a, id_b, labels[j], sent_b, ""])
        else:
            writer.writerow(["node_a_id", "node_a_label", "node_b_id", "node_b_label", "label"])
            for i, j in selected_indices:
                writer.writerow([node_ids[i], labels[i], node_ids[j], labels[j], ""])
    return out_path


def evaluate_labelled_pairs_csv(
    csv_path: str | Path,
    scorer: PairScorer,
    threshold: float,
) -> BinaryMetrics:
    """Evaluate a scorer on a hand-labelled CSV file (requires explicit 0/1 labels)."""
    path = Path(csv_path)
    pairs: list[LabeledPair] = []
    with path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader, start=1):
            raw_label = (row.get("label") or "").strip()
            if raw_label not in {"0", "1"}:
                raise ValueError(
                    f"Row {idx} in {path} has missing or invalid manual label {raw_label!r}; "
                    "expected '0' or '1'."
                )
            term_a = (row.get("term_a") or row.get("node_a_label") or row.get("word1") or "").strip()
            term_b = (row.get("term_b") or row.get("node_b_label") or row.get("word2") or "").strip()
            if not term_a or not term_b:
                raise ValueError(f"Row {idx} in {path} is missing term columns")
            label = int(raw_label)
            pairs.append(
                LabeledPair(
                    term_a=_WHITESPACE_RE.sub(" ", term_a.replace("_", " ").strip()),
                    term_b=_WHITESPACE_RE.sub(" ", term_b.replace("_", " ").strip()),
                    label=label,
                    relation_type="manual_pos" if label == 1 else "manual_neg",
                )
            )

    scores = scorer.score_pairs([(p.term_a, p.term_b) for p in pairs])
    return compute_binary_metrics(pairs, scores, threshold)
