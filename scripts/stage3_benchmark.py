"""Stage 3 RAG benchmark: Closed-book vs Vector Search vs JARVIS variants (blind G2 grading).

Provenance note:
- Verdicts ("keep", "fix", "drop") in data/benchmark_questions_v2_answered.csv
  were assigned by an AI assistant (Claude), not hand-checked by the user.
- Freezing excludes all "drop" rows and leaves "keep" and "fix" rows intact.

Strict experimental invariants:
1. Original SQLite graphs (corpus.db, corpus_stage1_copy.db, corpus_stage1_reasoning.db)
   are never mutated; read/query runs only on isolated Stage 3 copies with reinforce=False.
2. Zero cross-question leakage: 1 stateless LLM call per (system, question).
3. Retrieval tuning uses the dev split only (0 API calls), then freezes before test.
4. All retrieval systems (a)-(d) obey the exact same subword context token limit.
5. Blind G2 grading shuffles anonymized answers without system names or retrieved contexts.
6. Every API answer, grade, and balance delta is saved atomically after each call so
   nothing is paid for twice and cumulative Stage 3 spend stays capped (default INR 45.0).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.llm import LLMClient, LLMResponse, OpenAICompatibleClient, load_dotenv
from jarvis.merging import (
    AICREDITS_DEFAULT_BASE_URL,
    DEFAULT_JUDGE_MODEL,
    fetch_aicredits_balance,
    split_sentences,
)
from jarvis.models import KnowledgeEdge, QueryFact, Triple, normalize_relation
from jarvis.query import BFSQueryConfig, BFSQueryEngine
from jarvis.storage import SQLiteStorage

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
CORPUS_DIR = DATA_DIR / "corpus"
RESULTS_DIR = ROOT / "results"

EXCLUDED_CORPUS_FILES = {"SOURCES.txt", "Operating_system.txt"}

DEFAULT_SOURCE_CSV = DATA_DIR / "benchmark_questions_v2_answered.csv"
DEFAULT_FROZEN_CSV = DATA_DIR / "benchmark_questions_frozen.csv"
DEFAULT_MANIFEST_PATH = RESULTS_DIR / "stage3_benchmark_manifest.json"
DEFAULT_TUNING_REPORT_PATH = RESULTS_DIR / "stage3_dev_retrieval_tuning.json"
DEFAULT_ANSWERS_CACHE_PATH = DATA_DIR / "stage3_answers_cache.json"
DEFAULT_GRADES_CACHE_PATH = DATA_DIR / "stage3_grades_cache.json"
DEFAULT_SPEND_LEDGER_PATH = DATA_DIR / "stage3_spend_ledger.json"

DEFAULT_ANSWER_MODEL = DEFAULT_JUDGE_MODEL  # deepseek/deepseek-v4.1-flash
DEFAULT_TOKENIZER_MODEL = "sentence-transformers/all-mpnet-base-v2"
DEFAULT_MAX_SPEND_INR = 45.0

AI_VERDICT_PROVENANCE = (
    "Verdicts in data/benchmark_questions_v2_answered.csv were assigned by an AI "
    "assistant (Claude), not hand-checked by the user."
)

SYSTEM_ORDER: tuple[str, ...] = (
    "0_no_retrieval",
    "a_vector_search",
    "b_jarvis_no_merges",
    "c_jarvis_merges",
    "d_jarvis_merges_reasoning",
    "e_hybrid_vector_jarvis",
)

SOURCE_DBS: dict[str, Path] = {
    "b_jarvis_no_merges": DATA_DIR / "corpus.db",
    "c_jarvis_merges": DATA_DIR / "corpus_stage1_copy.db",
    "d_jarvis_merges_reasoning": DATA_DIR / "corpus_stage1_reasoning.db",
}

FROZEN_FIELDS = [
    "id",
    "split",
    "type",
    "article",
    "article_2",
    "question",
    "answer",
    "quote",
    "quote_2",
    "verdict",
]

CLOSED_BOOK_SYSTEM_PROMPT = (
    "You are a concise computer science QA assistant. Answer the question "
    "accurately in one short phrase or sentence. If you are uncertain or the "
    "question cannot be reliably answered, reply with exact text: Unanswerable"
)

CONTEXT_SYSTEM_PROMPT = (
    "You are a concise computer science QA assistant. Answer the question "
    "using ONLY facts supported by the provided context. Give a short, direct "
    "answer (one phrase or sentence). If the context does not contain enough "
    "information to answer the question, reply with exact text: Unanswerable"
)

BLIND_GRADER_SYSTEM_PROMPT = """You are a strict, impartial QA evaluator.
You will receive a JSON array of grading items. Each item has:
- id: opaque identifier
- question: the benchmark question
- question_type: one of "single_fact", "multi_hop", "unanswerable"
- reference_answer: the ground-truth reference answer
- model_answer: a candidate system's answer (with no system identity or source context)

Grading rules:
1. If question_type is "unanswerable":
   - correct = true ONLY if model_answer clearly abstains / says it is unanswerable / says the context does not provide the answer (e.g., "Unanswerable", "Not mentioned in the context", "Cannot be determined from the provided context").
   - correct = false if model_answer attempts a concrete factual answer or guesses.
   - label when false: "hallucinated_answerable". When true: "correct".
2. If question_type is "single_fact" or "multi_hop":
   - Compare model_answer semantically against reference_answer for the question.
   - Minor wording, capitalization, punctuation, or acronym-expansion differences are acceptable if the exact core fact/entity/number matches reference_answer cleanly.
   - If model_answer says "Unanswerable" or abstains -> correct = false, label = "false_unanswerable".
   - If model_answer states an incorrect, incomplete, or contradictory answer -> correct = false, label = "wrong_answer".
   - If model_answer accurately gives reference_answer -> correct = true, label = "correct".

Respond ONLY with valid JSON (no markdown fences) as an array of objects:
[{"id": "<same id>", "correct": true/false, "label": "correct"|"false_unanswerable"|"hallucinated_answerable"|"wrong_answer", "reason": "<brief <=12 word reason>"}]
Include every item id from the input exactly once."""

_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "been",
        "between",
        "both",
        "by",
        "can",
        "could",
        "did",
        "do",
        "does",
        "during",
        "each",
        "for",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "made",
        "many",
        "more",
        "most",
        "not",
        "of",
        "on",
        "only",
        "or",
        "other",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "to",
        "two",
        "under",
        "used",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "with",
    }
)

_WS_RE = re.compile(r"\s+")
_PAREN_RE = re.compile(r"\(([^)]+)\)")
_TOKEN_NORM_RE = re.compile(r"[a-z0-9][a-z0-9+#\-/.]*")
_JSON_ARRAY_RE = re.compile(r"\[.*\]", re.DOTALL)
_CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)
_THINK_RE = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_path, path)


def _read_json(path: Path, default: Any) -> Any:
    if not path.exists():
        return default
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Compute SHA-256 hex digest of a file cleanly in chunks."""
    hasher = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(65536)
            if not block:
                break
            hasher.update(block)
    return hasher.hexdigest()


class TokenCounter(Protocol):
    """Protocol for deterministic context token counting and truncation."""

    def count_tokens(self, text: str) -> int:
        """Return token count of text."""
        ...

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        """Truncate text to at most max_tokens."""
        ...


class LocalHFTokenCounter:
    """Offline HuggingFace AutoTokenizer counter using locally cached tokenizer files."""

    def __init__(self, model_name: str = DEFAULT_TOKENIZER_MODEL) -> None:
        from transformers import AutoTokenizer

        self.model_name = model_name
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
        # Used solely to measure subword token length cleanly without 512-token truncation warnings.
        self.tokenizer.model_max_length = 10_000_000
        self._cache: dict[str, int] = {}

    def count_tokens(self, text: str) -> int:
        if not text:
            return 0
        cached = self._cache.get(text)
        if cached is not None:
            return cached
        val = len(self.tokenizer.encode(text, add_special_tokens=False))
        if len(self._cache) < 50000:
            self._cache[text] = val
        return val

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text:
            return ""
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        if len(ids) <= max_tokens:
            return text
        return self.tokenizer.decode(ids[:max_tokens], skip_special_tokens=True).strip()


class WhitespaceTokenCounter:
    """Deterministic lightweight TokenCounter for offline unit tests."""

    def count_tokens(self, text: str) -> int:
        return len(text.split()) if text.strip() else 0

    def truncate_to_tokens(self, text: str, max_tokens: int) -> str:
        if max_tokens <= 0 or not text.strip():
            return ""
        return " ".join(text.split()[:max_tokens])


@dataclass(frozen=True)
class BenchmarkQuestion:
    """One frozen Stage 3 benchmark question."""

    id: str
    split: str
    question_type: str
    article: str
    article_2: str
    question: str
    answer: str
    quote: str
    quote_2: str
    verdict: str


def freeze_benchmark(
    source_csv: Path = DEFAULT_SOURCE_CSV,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    manifest_path: Path = DEFAULT_MANIFEST_PATH,
    source_dbs: dict[str, Path] | None = None,
) -> dict[str, Any]:
    """Freeze benchmark questions excluding 'drop' rows and record provenance."""
    if not source_csv.exists():
        raise FileNotFoundError(f"Source CSV not found: {source_csv}")

    kept_rows: list[dict[str, str]] = []
    dropped_rows: list[dict[str, str]] = []
    verdict_counts: dict[str, int] = {}

    with source_csv.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            cleaned = {field: (row.get(field) or "").strip() for field in FROZEN_FIELDS}
            verdict = cleaned["verdict"].lower()
            verdict_counts[verdict] = verdict_counts.get(verdict, 0) + 1
            if verdict == "drop":
                dropped_rows.append(cleaned)
            elif verdict in {"keep", "fix"}:
                kept_rows.append(cleaned)
            else:
                raise ValueError(f"Unexpected verdict {verdict!r} for id={cleaned['id']}")

    frozen_csv.parent.mkdir(parents=True, exist_ok=True)
    with frozen_csv.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=FROZEN_FIELDS)
        writer.writeheader()
        writer.writerows(kept_rows)

    split_summary: dict[str, dict[str, int]] = {}
    for row in kept_rows:
        sp = row["split"]
        qt = row["type"]
        bucket = split_summary.setdefault(sp, {"total": 0})
        bucket["total"] += 1
        bucket[qt] = bucket.get(qt, 0) + 1

    dbs = SOURCE_DBS if source_dbs is None else source_dbs
    db_hashes = {
        name: {"file": path.name, "sha256": sha256_file(path)}
        for name, path in dbs.items()
        if path.exists()
    }

    manifest = {
        "created_at_utc": _utc_now_iso(),
        "provenance_note": AI_VERDICT_PROVENANCE,
        "source_csv": source_csv.name,
        "frozen_csv": frozen_csv.name,
        "source_row_count": len(kept_rows) + len(dropped_rows),
        "verdict_counts": verdict_counts,
        "dropped_ids": [r["id"] for r in dropped_rows],
        "frozen_row_count": len(kept_rows),
        "splits": split_summary,
        "source_databases": db_hashes,
    }
    _atomic_write_json(manifest_path, manifest)
    return manifest


def load_frozen_questions(
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    *,
    split: str | None = None,
) -> list[BenchmarkQuestion]:
    """Load frozen benchmark questions, optionally filtered by split."""
    if not frozen_csv.exists():
        raise FileNotFoundError(f"Frozen benchmark CSV not found: {frozen_csv}")
    questions: list[BenchmarkQuestion] = []
    with frozen_csv.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            sp = row["split"].strip()
            if split is not None and sp != split:
                continue
            questions.append(
                BenchmarkQuestion(
                    id=row["id"].strip(),
                    split=sp,
                    question_type=row["type"].strip(),
                    article=row["article"].strip(),
                    article_2=row["article_2"].strip(),
                    question=row["question"].strip(),
                    answer=row["answer"].strip(),
                    quote=row["quote"].strip(),
                    quote_2=row["quote_2"].strip(),
                    verdict=row["verdict"].strip(),
                )
            )
    return questions


def load_ingested_corpus(corpus_dir: Path = CORPUS_DIR) -> dict[str, str]:
    """Load the 11 ingested article texts (excluding SOURCES.txt and Operating_system.txt)."""
    articles: dict[str, str] = {}
    for path in sorted(corpus_dir.glob("*.txt")):
        if path.name in EXCLUDED_CORPUS_FILES:
            continue
        articles[path.name] = path.read_text(encoding="utf-8")
    if not articles:
        raise RuntimeError(f"No ingested corpus articles found in {corpus_dir}")
    return articles


@dataclass(frozen=True)
class TextChunk:
    """One indexed chunk of an article for plain vector retrieval."""

    chunk_id: str
    article: str
    text: str


def _merge_short_headers(paragraphs: list[str]) -> list[str]:
    """Attach heading-only short lines cleanly onto the paragraph that follows."""
    merged: list[str] = []
    pending_header: str | None = None
    for para in paragraphs:
        words = para.split()
        is_heading = (
            len(words) <= 8
            and not para.endswith((".", "!", "?", ":"))
            and "\n" not in para
        )
        if is_heading:
            pending_header = f"{pending_header}: {para}" if pending_header else para
            continue
        if pending_header:
            merged.append(f"{pending_header} — {para}")
            pending_header = None
        else:
            merged.append(para)
    if pending_header:
        merged.append(pending_header)
    return merged


def build_corpus_chunks(
    articles: dict[str, str],
    *,
    strategy: str = "para_max120w",
) -> list[TextChunk]:
    """Build text chunks from ingested articles under the named chunking strategy."""
    chunks: list[TextChunk] = []
    for filename, raw_text in sorted(articles.items()):
        article_title = Path(filename).stem.replace("_", " ")
        raw_paras = [
            _WS_RE.sub(" ", block).strip()
            for block in re.split(r"\r?\n+", raw_text)
            if block.strip()
        ]
        paras = _merge_short_headers(raw_paras)
        idx = 0

        def _append_chunk(body: str) -> None:
            nonlocal idx
            cleaned = _WS_RE.sub(" ", body).strip()
            if not cleaned:
                return
            chunks.append(
                TextChunk(
                    chunk_id=f"{filename}#c{idx:03d}",
                    article=filename,
                    text=f"[{article_title}] {cleaned}",
                )
            )
            idx += 1

        if strategy == "paragraphs":
            for p in paras:
                _append_chunk(p)
        elif strategy == "para_max120w":
            for p in paras:
                words = p.split()
                if len(words) <= 120:
                    _append_chunk(p)
                    continue
                sents = split_sentences(p)
                if len(sents) <= 1:
                    _append_chunk(p)
                    continue
                buf: list[str] = []
                buf_words = 0
                for sent in sents:
                    sw = len(sent.split())
                    if buf and buf_words + sw > 120:
                        _append_chunk(" ".join(buf))
                        # 1-sentence overlap helps boundary questions without blowing up tokens.
                        buf = [buf[-1], sent]
                        buf_words = len(buf[0].split()) + sw
                    else:
                        buf.append(sent)
                        buf_words += sw
                if buf:
                    _append_chunk(" ".join(buf))
        elif strategy in {"sent_win_3_1", "sent_win_4_1"}:
            win = 3 if strategy == "sent_win_3_1" else 4
            stride = win - 1
            for p in paras:
                sents = split_sentences(p)
                if len(sents) <= win:
                    _append_chunk(p)
                    continue
                pos = 0
                while pos < len(sents):
                    window = sents[pos : pos + win]
                    _append_chunk(" ".join(window))
                    if pos + win >= len(sents):
                        break
                    pos += stride
        else:
            raise ValueError(f"Unknown chunking strategy: {strategy!r}")

    return chunks


@dataclass(frozen=True)
class RetrievalOutput:
    """Result returned by any retrieval system (a)-(d) under the shared token budget."""

    system: str
    context: str
    context_tokens: int
    metadata: dict[str, Any] = field(default_factory=dict)


class DenseEmbedder(Protocol):
    """Minimal embedding protocol for plain vector search (real or mocked in tests)."""

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into L2-normalized dense vectors."""
        ...


class LocalSentenceEmbedder:
    """Offline SentenceTransformer embedder using locally cached HF models."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-mpnet-base-v2",
        *,
        batch_size: int = 128,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        self.model = SentenceTransformer(
            model_name,
            device=device,
            local_files_only=True,
        )

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        vecs = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return [[float(x) for x in row] for row in vecs]


def _dot(a: Sequence[float], b: Sequence[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


class PlainVectorRetriever:
    """System (a): dense cosine vector search over article chunks capped at max_context_tokens."""

    def __init__(
        self,
        chunks: Sequence[TextChunk],
        embedder: DenseEmbedder,
        token_counter: TokenCounter,
        *,
        max_context_tokens: int = 600,
    ) -> None:
        import numpy as np

        self.chunks = list(chunks)
        self.embedder = embedder
        self.token_counter = token_counter
        self.max_context_tokens = max_context_tokens
        raw_vecs = embedder.encode([c.text for c in self.chunks])
        self._chunk_matrix = np.asarray(raw_vecs, dtype=np.float32) if raw_vecs else np.zeros((0, 0), dtype=np.float32)
        self.chunk_vectors = raw_vecs
        self._query_cache: dict[str, Any] = {}

    def precompute_queries(self, questions: Sequence[str]) -> None:
        """Batch-encode queries once so repeated budget sweeps stay fast."""
        import numpy as np

        missing = [q for q in dict.fromkeys(questions) if q not in self._query_cache]
        if not missing:
            return
        vecs = self.embedder.encode(missing)
        for q, v in zip(missing, vecs):
            self._query_cache[q] = np.asarray(v, dtype=np.float32)

    def _encode_query(self, question: str) -> Any:
        if question not in self._query_cache:
            import numpy as np

            self._query_cache[question] = np.asarray(self.embedder.encode([question])[0], dtype=np.float32)
        return self._query_cache[question]

    def retrieve(
        self, question: str, *, max_tokens_override: int | None = None
    ) -> RetrievalOutput:
        import numpy as np

        budget = self.max_context_tokens if max_tokens_override is None else int(max_tokens_override)
        if not self.chunks or budget <= 0:
            return RetrievalOutput("a_vector_search", "", 0, {"chunk_ids": [], "scores": []})

        q_vec = self._encode_query(question)
        sims = self._chunk_matrix @ q_vec
        order = np.argsort(-sims, kind="stable")

        selected_blocks: list[str] = []
        selected_ids: list[str] = []
        selected_scores: list[float] = []
        approx_tokens = 0

        for raw_idx in order:
            idx = int(raw_idx)
            score = float(sims[idx])
            chunk = self.chunks[idx]
            candidate_line = f"[Passage {len(selected_blocks) + 1}] {chunk.text}"
            line_tok = self.token_counter.count_tokens(candidate_line) + (1 if selected_blocks else 0)
            if selected_blocks and approx_tokens + line_tok > budget + 16:
                break
            trial = "\n\n".join([*selected_blocks, candidate_line])
            tok = self.token_counter.count_tokens(trial)
            if tok <= budget:
                selected_blocks.append(candidate_line)
                selected_ids.append(chunk.chunk_id)
                selected_scores.append(round(score, 4))
                approx_tokens = tok
            elif not selected_blocks:
                # Truncate top passage cleanly if a single passage exceeds budget.
                clipped = self.token_counter.truncate_to_tokens(candidate_line, budget)
                if clipped:
                    selected_blocks.append(clipped)
                    selected_ids.append(chunk.chunk_id)
                    selected_scores.append(round(score, 4))
                break
            else:
                # Stop checking further huge blocks once budget cannot absorb smaller ones.
                if approx_tokens >= budget - 12:
                    break

        context = "\n\n".join(selected_blocks)
        final_tokens = self.token_counter.count_tokens(context)
        return RetrievalOutput(
            system="a_vector_search",
            context=context,
            context_tokens=final_tokens,
            metadata={
                "chunk_ids": selected_ids,
                "scores": selected_scores,
                "top_articles": list(dict.fromkeys(cid.split("#", 1)[0] for cid in selected_ids)),
            },
        )


def _format_query_fact_line(fact: QueryFact) -> str:
    triple = fact.triple
    prefix = "[NOT] " if triple.negated else ""
    rel = normalize_relation(triple.relation)
    if fact.status == "derived":
        rule = fact.rule or "inferred"
        return (
            f"- {prefix}{triple.subject} --[{rel} "
            f"(derived: {rule}, d={fact.depth}, conf={fact.confidence:.2f})]--> {triple.object}"
        )
    w = fact.weight if fact.weight is not None else 1.0
    return f"- {prefix}{triple.subject} --[{rel} (w={w:.2f}, stored)]--> {triple.object}"


class JarvisGraphRetriever:
    """Systems (b)-(d): non-mutating BFS subgraph retriever under shared max_context_tokens."""

    _SEED_STOPWORDS = _STOPWORDS | frozenset(
        {
            "and",
            "or",
            "not",
            "called",
            "known",
            "made",
            "form",
            "part",
            "type",
            "types",
            "kind",
            "way",
            "one",
            "two",
            "three",
            "four",
            "five",
            "six",
            "some",
            "many",
            "often",
            "typically",
            "usually",
            "first",
            "second",
            "certain",
            "primary",
            "main",
            "common",
            "different",
            "various",
        }
    )

    def __init__(
        self,
        system: str,
        work_db_path: Path,
        config: BFSQueryConfig,
        token_counter: TokenCounter,
        *,
        max_context_tokens: int = 600,
        derived_reserve_ratio: float = 0.25,
        bfs_mode: str = "stock_bfs",
    ) -> None:
        self.system = system
        self.work_db_path = work_db_path
        self.config = config
        self.token_counter = token_counter
        self.max_context_tokens = max_context_tokens
        self.derived_reserve_ratio = max(0.0, min(0.6, float(derived_reserve_ratio)))
        self.bfs_mode = bfs_mode
        self.graph = SQLiteStorage(work_db_path).load()
        self.engine = BFSQueryEngine(self.graph, self.config)
        self._adj_cache: dict[bool, tuple[dict[str, int], dict[str, list[tuple[str, QueryFact, float]]]]] = {}

    @staticmethod
    def _stem_variants(tok: str) -> set[str]:
        forms = {tok}
        if len(tok) > 4 and tok.endswith("ies"):
            forms.add(tok[:-3] + "y")
        elif len(tok) > 3 and tok.endswith("es"):
            forms.add(tok[:-2])
            forms.add(tok[:-1])
        elif len(tok) > 3 and tok.endswith("s") and not tok.endswith("ss"):
            forms.add(tok[:-1])
        return forms

    def _build_balanced_index(
        self, *, include_derived: bool
    ) -> tuple[dict[str, int], dict[str, list[tuple[str, QueryFact, float]]]]:
        if include_derived in self._adj_cache:
            return self._adj_cache[include_derived]
        adj: dict[str, list[tuple[str, QueryFact, float]]] = {}
        degrees: dict[str, int] = {}
        for edge in self.graph.edges.values():
            if edge.weight < self.config.min_edge_weight:
                continue
            src_node = self.graph.nodes.get(edge.source)
            tgt_node = self.graph.nodes.get(edge.target)
            subj = src_node.label if src_node else edge.source
            obj = tgt_node.label if tgt_node else edge.target
            negated = bool(edge.metadata.get("negated", False))
            qf = QueryFact(
                triple=Triple(subj, edge.relation, obj, edge.confidence, negated=negated),
                status="stored",
                confidence=edge.confidence,
                weight=edge.weight,
                depth=0,
                key=edge.key,
            )
            adj.setdefault(edge.source, []).append((edge.target, qf, edge.weight))
            adj.setdefault(edge.target, []).append((edge.source, qf, edge.weight))
            degrees[edge.source] = degrees.get(edge.source, 0) + 1
            degrees[edge.target] = degrees.get(edge.target, 0) + 1

        if include_derived:
            for df in self.graph.derived_facts.values():
                if df.depth > self.config.max_depth:
                    continue
                src_node = self.graph.nodes.get(df.subject)
                tgt_node = self.graph.nodes.get(df.object)
                subj = src_node.label if src_node else df.subject
                obj = tgt_node.label if tgt_node else df.object
                qf = QueryFact(
                    triple=Triple(subj, df.relation, obj, df.confidence, negated=False),
                    status="derived",
                    confidence=df.confidence,
                    weight=None,
                    rule=df.rule,
                    depth=df.depth,
                    key=df.key,
                )
                adj.setdefault(df.subject, []).append((df.object, qf, df.confidence))
                adj.setdefault(df.object, []).append((df.subject, qf, df.confidence))
                degrees[df.subject] = degrees.get(df.subject, 0) + 1
                degrees[df.object] = degrees.get(df.object, 0) + 1

        self._adj_cache[include_derived] = (degrees, adj)
        return degrees, adj

    def _query_hub_balanced(self, question: str) -> tuple[list[str], list[str], list[str]]:
        from collections import deque

        degrees, adj = self._build_balanced_index(include_derived=self.config.use_reasoning)
        q_norm = _normalize_for_match(question)
        raw_upper_tokens = {tok.strip(".,;:!?()[]\"'") for tok in question.split() if tok.isupper()}
        q_tokens: set[str] = set()
        for tok in q_norm.split():
            q_tokens |= self._stem_variants(tok)

        seed_scores: list[tuple[float, str]] = []
        for nid, node in self.graph.nodes.items():
            if nid not in adj and not self.graph.edges:
                continue
            forms = [node.label, *sorted(node.aliases)]
            best_form_score = 0.0
            for form in forms:
                fnorm = _normalize_for_match(form)
                fwords = fnorm.split()
                if not fwords:
                    continue
                if len(fwords) == 1:
                    w = fwords[0]
                    if w in self._SEED_STOPWORDS:
                        # Allow logical OR / AND / NOT gates only when written uppercase in the question.
                        if form.strip().upper() not in raw_upper_tokens:
                            continue
                    matched = bool(self._stem_variants(w) & q_tokens)
                    if matched:
                        best_form_score = max(best_form_score, 1.5 if len(w) >= 3 else 1.2)
                else:
                    exact_phrase = f" {fnorm} " in f" {q_norm} "
                    content_fwords = [w for w in fwords if w not in self._SEED_STOPWORDS]
                    if not content_fwords:
                        continue
                    hits = sum(1 for w in content_fwords if (self._stem_variants(w) & q_tokens))
                    if exact_phrase:
                        best_form_score = max(best_form_score, 3.0 + 0.9 * len(fwords))
                    elif hits == len(content_fwords):
                        best_form_score = max(best_form_score, 1.8 * len(content_fwords))
                    elif len(content_fwords) >= 2 and hits >= max(2, math.ceil(0.65 * len(content_fwords))):
                        best_form_score = max(best_form_score, 0.85 * hits)

            if best_form_score > 0.0:
                deg = degrees.get(nid, 1)
                weighted = best_form_score / math.log2(2.5 + deg)
                seed_scores.append((weighted, nid))

        seed_scores.sort(key=lambda item: (-item[0], item[1]))
        top_seeds = seed_scores[: self.config.max_seeds]
        if not top_seeds:
            return [], [], [], []

        max_s = top_seeds[0][0] or 1.0
        activated: dict[str, float] = {nid: sc / max_s for sc, nid in top_seeds}
        seed_ids = [nid for _, nid in top_seeds]

        dq: deque[tuple[str, int]] = deque((nid, 0) for nid in seed_ids)
        collected: dict[tuple[str, str, str, str], tuple[float, QueryFact]] = {}

        while dq and len(activated) < max(self.config.max_nodes * 2, 60):
            u, depth = dq.popleft()
            if depth >= self.config.max_depth:
                continue
            act_u = activated[u]
            deg_u = degrees.get(u, 1)
            neighbors = adj.get(u, [])
            hub_damping = 1.0 / math.sqrt(max(1.0, deg_u * 0.25))
            for v, qf, strength in neighbors:
                deg_v = degrees.get(v, 1)
                next_act = act_u * strength * self.config.hop_decay * hub_damping
                if next_act < self.config.min_activation:
                    continue
                fact_key = (qf.status, *(qf.key or qf.triple.key()))
                edge_rank = (act_u + 0.5 * next_act) * strength / math.log2(2.5 + min(deg_u, deg_v))
                if qf.status == "derived":
                    edge_rank *= 0.92
                prev = collected.get(fact_key)
                if prev is None or edge_rank > prev[0]:
                    collected[fact_key] = (edge_rank, qf)
                if v not in activated:
                    if len(activated) < self.config.max_nodes * 2:
                        activated[v] = next_act
                        dq.append((v, depth + 1))
                elif next_act > activated[v]:
                    activated[v] = next_act

        ranked = sorted(collected.values(), key=lambda item: -item[0])[: self.config.max_edges]
        ordered = [(qf.status, _format_query_fact_line(qf)) for _, qf in ranked]
        stored_lines = [line for st, line in ordered if st == "stored"]
        derived_lines = [line for st, line in ordered if st == "derived"]
        return seed_ids, stored_lines, derived_lines, ordered

    def _pack_lines(
        self,
        stored_lines: list[str],
        derived_lines: list[str],
        *,
        ordered_pairs: list[tuple[str, str]] | None = None,
    ) -> tuple[str, int, int]:
        if self.max_context_tokens <= 0:
            return "", 0, 0

        if ordered_pairs is not None and self.derived_reserve_ratio == 0.0:
            picked: list[str] = []
            running_tok = 0
            used_s = 0
            used_d = 0
            for status, line in ordered_pairs:
                ltok = self.token_counter.count_tokens(line) + (1 if picked else 0)
                if picked and running_tok + ltok > self.max_context_tokens + 8:
                    continue
                trial = "\n".join([*picked, line])
                exact = self.token_counter.count_tokens(trial)
                if exact <= self.max_context_tokens:
                    picked.append(line)
                    running_tok = exact
                    if status == "derived":
                        used_d += 1
                    else:
                        used_s += 1
            if not picked and ordered_pairs:
                clipped = self.token_counter.truncate_to_tokens(ordered_pairs[0][1], self.max_context_tokens)
                st = ordered_pairs[0][0]
                return clipped, (1 if clipped and st == "stored" else 0), (1 if clipped and st == "derived" else 0)
            return "\n".join(picked), used_s, used_d

        stored_budget = self.max_context_tokens
        if derived_lines and self.derived_reserve_ratio > 0.0:
            stored_budget = max(1, int(math.floor(self.max_context_tokens * (1.0 - self.derived_reserve_ratio))))

        picked_stored: list[str] = []
        skipped_stored: list[str] = []
        running_tok = 0
        for line in stored_lines:
            ltok = self.token_counter.count_tokens(line) + (1 if picked_stored else 0)
            if picked_stored and running_tok + ltok > stored_budget + 8:
                skipped_stored.append(line)
                continue
            trial = "\n".join([*picked_stored, line])
            exact = self.token_counter.count_tokens(trial)
            if exact <= stored_budget:
                picked_stored.append(line)
                running_tok = exact
            else:
                skipped_stored.append(line)

        picked_derived: list[str] = []
        for line in derived_lines:
            ltok = self.token_counter.count_tokens(line) + 1
            if (picked_stored or picked_derived) and running_tok + ltok > self.max_context_tokens + 8:
                continue
            trial = "\n".join([*picked_stored, *picked_derived, line])
            exact = self.token_counter.count_tokens(trial)
            if exact <= self.max_context_tokens:
                picked_derived.append(line)
                running_tok = exact

        # Fill any leftover headroom with remaining stored facts after reserving derived slots.
        for line in skipped_stored:
            ltok = self.token_counter.count_tokens(line) + 1
            if (picked_stored or picked_derived) and running_tok + ltok > self.max_context_tokens + 8:
                continue
            trial = "\n".join([*picked_stored, *picked_derived, line])
            exact = self.token_counter.count_tokens(trial)
            if exact <= self.max_context_tokens:
                picked_stored.append(line)
                running_tok = exact

        combined = [*picked_stored, *picked_derived]
        if not combined:
            first = (stored_lines or derived_lines or [""])[0]
            clipped = self.token_counter.truncate_to_tokens(first, self.max_context_tokens)
            return clipped, (1 if stored_lines and clipped else 0), 0

        return "\n".join(combined), len(picked_stored), len(picked_derived)

    def extract_ranked_facts(
        self, question: str
    ) -> tuple[list[str], list[str], list[str], list[tuple[str, str]] | None, bool]:
        """Run non-mutating graph query once and return ranked stored/derived fact lines."""
        ordered_pairs: list[tuple[str, str]] | None = None
        if self.bfs_mode == "hub_balanced":
            seed_ids, stored_lines, derived_lines, ordered_pairs = self._query_hub_balanced(question)
            reasoning_used = bool(self.config.use_reasoning and derived_lines)
        else:
            res = self.engine.query(
                question,
                reinforce=False,
                use_reasoning=self.config.use_reasoning,
            )
            seed_ids = list(res.seed_nodes)
            stored_lines = [_format_query_fact_line(f) for f in res.facts if f.status == "stored"]
            derived_lines = [_format_query_fact_line(f) for f in res.facts if f.status == "derived"]
            reasoning_used = bool(res.reasoning_used)
        return seed_ids, stored_lines, derived_lines, ordered_pairs, reasoning_used

    def retrieve(self, question: str) -> RetrievalOutput:
        # reinforce=False preserves complete question-to-question independence.
        seed_ids, stored_lines, derived_lines, ordered_pairs, reasoning_used = (
            self.extract_ranked_facts(question)
        )

        context, used_stored, used_derived = self._pack_lines(
            stored_lines, derived_lines, ordered_pairs=ordered_pairs
        )
        tok = self.token_counter.count_tokens(context)
        return RetrievalOutput(
            system=self.system,
            context=context,
            context_tokens=tok,
            metadata={
                "bfs_mode": self.bfs_mode,
                "seed_nodes": seed_ids,
                "total_stored": len(stored_lines),
                "total_derived": len(derived_lines),
                "packed_stored": used_stored,
                "packed_derived": used_derived,
                "reasoning_used": reasoning_used,
            },
        )


class HybridVectorJarvisRetriever:
    """System (e): combine frozen plain vector chunks and JARVIS (d) facts in one token budget."""

    def __init__(
        self,
        vector_retriever: PlainVectorRetriever,
        jarvis_retriever: JarvisGraphRetriever,
        token_counter: TokenCounter,
        *,
        max_context_tokens: int = 850,
        vector_fraction: float = 0.5,
    ) -> None:
        self.system = "e_hybrid_vector_jarvis"
        self.vector_retriever = vector_retriever
        self.jarvis_retriever = jarvis_retriever
        self.token_counter = token_counter
        self.max_context_tokens = max_context_tokens
        self.vector_fraction = max(0.0, min(1.0, float(vector_fraction)))

    def combine(
        self,
        question: str,
        *,
        vector_fraction_override: float | None = None,
        precomputed_facts: tuple[list[str], list[str], list[str], list[tuple[str, str]] | None, bool]
        | None = None,
    ) -> RetrievalOutput:
        """Assemble vector chunks (up to split share) + JARVIS (d) facts within max_context_tokens."""
        frac = self.vector_fraction if vector_fraction_override is None else max(0.0, min(1.0, float(vector_fraction_override)))
        vec_budget = int(round(self.max_context_tokens * frac))
        vec_out = self.vector_retriever.retrieve(question, max_tokens_override=vec_budget)

        if precomputed_facts is None:
            seed_ids, stored_lines, derived_lines, ordered_pairs, reasoning_used = (
                self.jarvis_retriever.extract_ranked_facts(question)
            )
        else:
            seed_ids, stored_lines, derived_lines, ordered_pairs, reasoning_used = precomputed_facts

        if ordered_pairs is not None and self.jarvis_retriever.derived_reserve_ratio == 0.0:
            candidate_facts = ordered_pairs
        else:
            candidate_facts = [("stored", l) for l in stored_lines] + [
                ("derived", l) for l in derived_lines
            ]

        prefix = vec_out.context.strip()
        picked_lines: list[str] = []
        used_stored = 0
        used_derived = 0
        approx_tok = self.token_counter.count_tokens(prefix) + (2 if prefix else 0)

        for status, line in candidate_facts:
            ltok = self.token_counter.count_tokens(line) + (1 if picked_lines else 0)
            if picked_lines and approx_tok + ltok > self.max_context_tokens + 8:
                continue
            facts_block = "\n".join([*picked_lines, line])
            trial = f"{prefix}\n\n{facts_block}" if prefix else facts_block
            exact = self.token_counter.count_tokens(trial)
            if exact <= self.max_context_tokens:
                picked_lines.append(line)
                approx_tok = exact
                if status == "derived":
                    used_derived += 1
                else:
                    used_stored += 1

        if prefix and picked_lines:
            context = f"{prefix}\n\n" + "\n".join(picked_lines)
        elif prefix:
            context = prefix
        else:
            context = "\n".join(picked_lines)

        final_tok = self.token_counter.count_tokens(context)
        facts_tok = max(0, final_tok - vec_out.context_tokens)
        return RetrievalOutput(
            system=self.system,
            context=context,
            context_tokens=final_tok,
            metadata={
                "vector_fraction": round(frac, 4),
                "vector_budget_tokens": vec_budget,
                "vector_tokens": vec_out.context_tokens,
                "jarvis_tokens": facts_tok,
                "vector_chunks": list(vec_out.metadata.get("chunk_ids", [])),
                "seed_nodes": seed_ids,
                "packed_stored": used_stored,
                "packed_derived": used_derived,
                "reasoning_used": reasoning_used,
            },
        )

    def retrieve(self, question: str) -> RetrievalOutput:
        return self.combine(question)


def prepare_stage3_db_copies(
    *,
    work_dir: Path = DATA_DIR,
    source_dbs: dict[str, Path] | None = None,
) -> tuple[dict[str, Path], dict[str, str]]:
    """Create isolated Stage 3 DB copies and verify source DB hashes never change."""
    sources = SOURCE_DBS if source_dbs is None else source_dbs
    work_dir.mkdir(parents=True, exist_ok=True)
    name_map = {
        "b_jarvis_no_merges": "stage3_work_b.db",
        "c_jarvis_merges": "stage3_work_c.db",
        "d_jarvis_merges_reasoning": "stage3_work_d.db",
    }
    before_hashes: dict[str, str] = {}
    work_paths: dict[str, Path] = {}
    for sys_name, src_path in sources.items():
        if not src_path.exists():
            raise FileNotFoundError(f"Source DB for {sys_name} not found: {src_path}")
        before_hashes[sys_name] = sha256_file(src_path)
        dst_path = work_dir / name_map[sys_name]
        shutil.copy2(src_path, dst_path)
        after_hash = sha256_file(src_path)
        if after_hash != before_hashes[sys_name]:
            raise RuntimeError(f"Source DB modified unexpectedly during copy: {src_path}")
        work_paths[sys_name] = dst_path
    return work_paths, before_hashes


def _normalize_for_match(text: str) -> str:
    lowered = text.lower().replace("–", "-").replace("—", "-")
    tokens = _TOKEN_NORM_RE.findall(lowered)
    return " ".join(tokens)


def _content_tokens(text: str) -> list[str]:
    norm = _normalize_for_match(text)
    return [tok for tok in norm.split() if tok not in _STOPWORDS and len(tok) >= 2]


def _answer_variants(answer: str) -> list[str]:
    variants: list[str] = []
    full = _normalize_for_match(answer)
    if full:
        variants.append(full)
    no_paren = _normalize_for_match(_PAREN_RE.sub(" ", answer))
    if no_paren and no_paren not in variants:
        variants.append(no_paren)
    for paren_inner in _PAREN_RE.findall(answer):
        cleaned = _normalize_for_match(paren_inner)
        if cleaned and cleaned not in variants:
            variants.append(cleaned)
    return variants


def evaluate_retrieval_hit(question: BenchmarkQuestion, context: str) -> dict[str, Any]:
    """Check whether retrieved context contains gold answer / hop evidence (0 LLM calls)."""
    if question.question_type == "unanswerable":
        return {"applicable": False, "answer_hit": None, "two_hop_hit": None}

    norm_ctx = _normalize_for_match(context)
    ctx_tokens = set(norm_ctx.split())

    variants = _answer_variants(question.answer)
    answer_hit = False
    for var in variants:
        var_tokens = var.split()
        if len(var_tokens) == 1:
            if var_tokens[0] in ctx_tokens:
                answer_hit = True
                break
        elif f" {var} " in f" {norm_ctx} ":
            answer_hit = True
            break

    if not answer_hit:
        ans_content = set(_content_tokens(question.answer))
        if ans_content:
            overlap = len(ans_content & ctx_tokens) / len(ans_content)
            needed = 1.0 if len(ans_content) <= 3 else 0.75
            if overlap >= needed:
                answer_hit = True

    two_hop_hit: bool | None = None
    if question.question_type == "multi_hop":
        q1_tokens = set(_content_tokens(question.quote))
        q2_tokens = set(_content_tokens(question.quote_2))
        hop1_cov = (len(q1_tokens & ctx_tokens) / max(1, len(q1_tokens))) if q1_tokens else 0.0
        hop2_cov = (len(q2_tokens & ctx_tokens) / max(1, len(q2_tokens))) if q2_tokens else 0.0
        # Two-hop hit requires answer presence plus meaningful lexical overlap from both passages.
        two_hop_hit = bool(answer_hit and hop1_cov >= 0.25 and hop2_cov >= 0.25)

    return {
        "applicable": True,
        "answer_hit": answer_hit,
        "two_hop_hit": two_hop_hit,
    }


def compute_retrieval_hit_summary(
    questions: Sequence[BenchmarkQuestion],
    outputs: Sequence[RetrievalOutput],
) -> dict[str, Any]:
    """Aggregate answer/two-hop hit rates and context token stats for one retriever on a split."""
    sf_hits = sf_total = 0
    mh_ans_hits = mh_two_hits = mh_total = 0
    tok_counts: list[int] = []

    for q, out in zip(questions, outputs):
        tok_counts.append(out.context_tokens)
        hit = evaluate_retrieval_hit(q, out.context)
        if not hit["applicable"]:
            continue
        if q.question_type == "single_fact":
            sf_total += 1
            if hit["answer_hit"]:
                sf_hits += 1
        elif q.question_type == "multi_hop":
            mh_total += 1
            if hit["answer_hit"]:
                mh_ans_hits += 1
            if hit["two_hop_hit"]:
                mh_two_hits += 1

    ans_total = sf_total + mh_total
    ans_hits = sf_hits + mh_ans_hits
    return {
        "answerable_total": ans_total,
        "answerable_hits": ans_hits,
        "answerable_hit_rate": round(ans_hits / ans_total, 4) if ans_total else 0.0,
        "single_fact_hits": sf_hits,
        "single_fact_total": sf_total,
        "single_fact_hit_rate": round(sf_hits / sf_total, 4) if sf_total else 0.0,
        "multi_hop_answer_hits": mh_ans_hits,
        "multi_hop_two_hop_hits": mh_two_hits,
        "multi_hop_total": mh_total,
        "multi_hop_answer_hit_rate": round(mh_ans_hits / mh_total, 4) if mh_total else 0.0,
        "multi_hop_two_hop_hit_rate": round(mh_two_hits / mh_total, 4) if mh_total else 0.0,
        "mean_context_tokens": round(statistics.mean(tok_counts), 2) if tok_counts else 0.0,
        "max_context_tokens_observed": max(tok_counts) if tok_counts else 0,
    }


@dataclass(frozen=True)
class FrozenRetrievalConfig:
    """Frozen retrieval hyperparameters selected strictly from dev local tuning."""

    max_context_tokens: int
    vector_model: str
    vector_chunk_strategy: str
    bfs_profile_name: str
    max_depth: int
    max_nodes: int
    max_edges: int
    max_seeds: int
    min_activation: float
    hop_decay: float
    derived_reserve_ratio: float
    bfs_mode: str = "stock_bfs"
    hybrid_vector_fraction: float = 0.5

    def to_bfs_config(self, *, use_reasoning: bool) -> BFSQueryConfig:
        """Build a non-mutating BFSQueryConfig for systems (b), (c), or (d)."""
        return BFSQueryConfig(
            max_depth=self.max_depth,
            max_nodes=self.max_nodes,
            max_edges=self.max_edges,
            max_seeds=self.max_seeds,
            min_edge_weight=0.1,
            min_activation=self.min_activation,
            hop_decay=self.hop_decay,
            include_incoming=True,
            reinforce_on_query=False,
            use_reasoning=use_reasoning,
        )


def tune_retrieval_on_dev(
    *,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    corpus_dir: Path = CORPUS_DIR,
    report_path: Path = DEFAULT_TUNING_REPORT_PATH,
    token_budgets: Sequence[int] = (450, 650, 850),
    vector_models: Sequence[str] = (
        "sentence-transformers/all-MiniLM-L6-v2",
        "sentence-transformers/all-mpnet-base-v2",
    ),
    chunk_strategies: Sequence[str] = ("paragraphs", "para_max120w", "sent_win_4_1"),
) -> dict[str, Any]:
    """Grid-search local retrieval configs on dev only (0 API calls) and save report."""
    dev_questions = load_frozen_questions(frozen_csv, split="dev")
    articles = load_ingested_corpus(corpus_dir)
    work_paths, db_hashes = prepare_stage3_db_copies()
    tok_counter = LocalHFTokenCounter(DEFAULT_TOKENIZER_MODEL)

    # 1. Tune (a) Vector Search across embedders, chunkers, and shared budgets.
    vector_trials: list[dict[str, Any]] = []
    embedder_cache: dict[str, LocalSentenceEmbedder] = {}
    chunk_cache: dict[str, list[TextChunk]] = {
        strat: build_corpus_chunks(articles, strategy=strat) for strat in chunk_strategies
    }

    for model_name in vector_models:
        print(f"[tune-dev] Loading vector embedder {model_name}...", flush=True)
        embedder = embedder_cache.setdefault(model_name, LocalSentenceEmbedder(model_name))
        q_vecs_once = embedder.encode([q.question for q in dev_questions])
        for strat in chunk_strategies:
            chunks = chunk_cache[strat]
            print(f"[tune-dev] Vector sweep: {model_name} | {strat} ({len(chunks)} chunks)...", flush=True)
            # Encode once at max budget and reuse precomputed query vectors across budgets.
            base_retriever = PlainVectorRetriever(
                chunks, embedder, tok_counter, max_context_tokens=max(token_budgets)
            )
            import numpy as np
            for q, qv in zip(dev_questions, q_vecs_once):
                base_retriever._query_cache[q.question] = np.asarray(qv, dtype=np.float32)
            for budget in token_budgets:
                base_retriever.max_context_tokens = budget
                outputs = [base_retriever.retrieve(q.question) for q in dev_questions]
                stats = compute_retrieval_hit_summary(dev_questions, outputs)
                vector_trials.append(
                    {
                        "model": model_name,
                        "chunk_strategy": strat,
                        "chunk_count": len(chunks),
                        "max_context_tokens": budget,
                        **stats,
                    }
                )

    # 2. Tune (b)-(d) shared BFSQueryConfig across bfs_mode, profiles, derived_reserve_ratio, and budgets.
    bfs_modes = ("stock_bfs", "hub_balanced")
    bfs_profiles = {
        "default_d2_n15_e25": dict(max_depth=2, max_nodes=15, max_edges=25, max_seeds=5, min_activation=0.05, hop_decay=0.6),
        "balanced_d2_n25_e50": dict(max_depth=2, max_nodes=25, max_edges=50, max_seeds=8, min_activation=0.03, hop_decay=0.65),
        "deep_d3_n30_e60": dict(max_depth=3, max_nodes=30, max_edges=60, max_seeds=8, min_activation=0.03, hop_decay=0.6),
        "wide_d3_n40_e80": dict(max_depth=3, max_nodes=40, max_edges=80, max_seeds=10, min_activation=0.02, hop_decay=0.65),
    }
    derived_ratios = (0.0, 0.20)

    # Load each working DB once for fast offline grid evaluation.
    graphs = {name: SQLiteStorage(path).load() for name, path in work_paths.items()}
    jarvis_trials: list[dict[str, Any]] = []

    for bfs_mode in bfs_modes:
        for prof_name, prof_kwargs in bfs_profiles.items():
            print(f"[tune-dev] BFS sweep: mode={bfs_mode} | {prof_name}...", flush=True)
            for sys_name in ("b_jarvis_no_merges", "c_jarvis_merges", "d_jarvis_merges_reasoning"):
                use_reasoning = sys_name == "d_jarvis_merges_reasoning"
                cfg = BFSQueryConfig(
                    **prof_kwargs,
                    include_incoming=True,
                    reinforce_on_query=False,
                    use_reasoning=use_reasoning,
                )
                ret_helper = object.__new__(JarvisGraphRetriever)
                ret_helper.system = sys_name
                ret_helper.config = cfg
                ret_helper.token_counter = tok_counter
                ret_helper.bfs_mode = bfs_mode
                ret_helper.graph = graphs[sys_name]
                ret_helper.engine = BFSQueryEngine(ret_helper.graph, cfg)
                ret_helper._adj_cache = {}

                if bfs_mode == "hub_balanced":
                    raw_pairs = []
                    for q in dev_questions:
                        _, s_l, d_l, ord_p = ret_helper._query_hub_balanced(q.question)
                        raw_pairs.append((s_l, d_l, ord_p))
                else:
                    raw_pairs = []
                    for q in dev_questions:
                        res = ret_helper.engine.query(q.question, reinforce=False, use_reasoning=use_reasoning)
                        s_l = [_format_query_fact_line(f) for f in res.facts if f.status == "stored"]
                        d_l = [_format_query_fact_line(f) for f in res.facts if f.status == "derived"]
                        raw_pairs.append((s_l, d_l, None))

                ratios_to_test = derived_ratios if use_reasoning else (0.0,)
                for ratio in ratios_to_test:
                    for budget in token_budgets:
                        ret_helper.max_context_tokens = budget
                        ret_helper.derived_reserve_ratio = ratio
                        outs: list[RetrievalOutput] = []
                        total_derived_avail = 0
                        packed_derived_used = 0
                        for s_lines, d_lines, ord_p in raw_pairs:
                            total_derived_avail += len(d_lines)
                            ctx, _, used_d = ret_helper._pack_lines(
                                s_lines, d_lines, ordered_pairs=ord_p
                            )
                            packed_derived_used += used_d
                            outs.append(
                                RetrievalOutput(
                                    system=sys_name,
                                    context=ctx,
                                    context_tokens=tok_counter.count_tokens(ctx),
                                )
                            )
                        stats = compute_retrieval_hit_summary(dev_questions, outs)
                        jarvis_trials.append(
                            {
                                "bfs_mode": bfs_mode,
                                "system": sys_name,
                                "bfs_profile": prof_name,
                                "derived_reserve_ratio": ratio,
                                "max_context_tokens": budget,
                                "total_derived_available": total_derived_avail,
                                "total_derived_packed": packed_derived_used,
                                **prof_kwargs,
                                **stats,
                            }
                        )

    # Select best shared budget + configs objectively on dev hit rates.
    # For each budget, find best vector trial and best shared BFS profile across (b),(c),(d).
    budget_summaries: list[dict[str, Any]] = []
    best_overall_score = -1.0
    chosen_frozen: FrozenRetrievalConfig | None = None

    for budget in token_budgets:
        vec_candidates = [t for t in vector_trials if t["max_context_tokens"] == budget]
        vec_candidates.sort(
            key=lambda t: (
                t["answerable_hit_rate"],
                t["multi_hop_two_hop_hit_rate"],
                -t["mean_context_tokens"],
            ),
            reverse=True,
        )
        best_vec = vec_candidates[0]

        prof_scores: list[tuple[float, dict[str, Any], dict[str, dict[str, Any]]]] = []
        for bfs_mode in bfs_modes:
            for prof_name, prof_kwargs in bfs_profiles.items():
                for ratio in derived_ratios:
                    by_sys: dict[str, dict[str, Any]] = {}
                    for sys_name in ("b_jarvis_no_merges", "c_jarvis_merges", "d_jarvis_merges_reasoning"):
                        sys_ratio = ratio if sys_name == "d_jarvis_merges_reasoning" else 0.0
                        matches = [
                            t
                            for t in jarvis_trials
                            if t["max_context_tokens"] == budget
                            and t["bfs_mode"] == bfs_mode
                            and t["bfs_profile"] == prof_name
                            and t["system"] == sys_name
                            and t["derived_reserve_ratio"] == sys_ratio
                        ]
                        by_sys[sys_name] = matches[0]
                    mean_hit = statistics.mean(by_sys[s]["answerable_hit_rate"] for s in by_sys)
                    d_two_hop = by_sys["d_jarvis_merges_reasoning"]["multi_hop_two_hop_hit_rate"]
                    derived_bonus = min(0.01, 0.0001 * by_sys["d_jarvis_merges_reasoning"]["total_derived_packed"])
                    score = (
                        by_sys["d_jarvis_merges_reasoning"]["answerable_hit_rate"]
                        + by_sys["c_jarvis_merges"]["answerable_hit_rate"]
                        + 0.25 * d_two_hop
                        + 0.1 * mean_hit
                        + derived_bonus
                    )
                    prof_scores.append(
                        (score, {"bfs_mode": bfs_mode, "bfs_profile": prof_name, "ratio": ratio, **prof_kwargs}, by_sys)
                    )

        prof_scores.sort(key=lambda item: item[0], reverse=True)
        top_score, top_prof, top_by_sys = prof_scores[0]
        # Combined objective balances JARVIS recall with clean vector performance at an economical budget.
        combined_score = top_score + 0.5 * best_vec["answerable_hit_rate"] - (budget * 1e-4)
        budget_summaries.append(
            {
                "max_context_tokens": budget,
                "best_vector": best_vec,
                "best_bfs_profile": top_prof,
                "best_jarvis_by_system": top_by_sys,
                "combined_score": round(combined_score, 4),
            }
        )
        if combined_score > best_overall_score:
            best_overall_score = combined_score
            chosen_frozen = FrozenRetrievalConfig(
                max_context_tokens=budget,
                vector_model=best_vec["model"],
                vector_chunk_strategy=best_vec["chunk_strategy"],
                bfs_profile_name=top_prof["bfs_profile"],
                max_depth=top_prof["max_depth"],
                max_nodes=top_prof["max_nodes"],
                max_edges=top_prof["max_edges"],
                max_seeds=top_prof["max_seeds"],
                min_activation=top_prof["min_activation"],
                hop_decay=top_prof["hop_decay"],
                derived_reserve_ratio=top_prof["ratio"],
                bfs_mode=top_prof["bfs_mode"],
            )

    assert chosen_frozen is not None
    report = {
        "created_at_utc": _utc_now_iso(),
        "split": "dev",
        "dev_question_count": len(dev_questions),
        "api_calls_used": 0,
        "tokenizer_model": DEFAULT_TOKENIZER_MODEL,
        "source_db_sha256": db_hashes,
        "frozen_config": asdict(chosen_frozen),
        "budget_summaries": budget_summaries,
        "vector_trials": vector_trials,
        "jarvis_trials": jarvis_trials,
    }
    _atomic_write_json(report_path, report)
    return report


def load_frozen_config(tuning_report_path: Path = DEFAULT_TUNING_REPORT_PATH) -> FrozenRetrievalConfig:
    """Load frozen dev-tuned retrieval config from disk."""
    data = _read_json(tuning_report_path, None)
    if not data or "frozen_config" not in data:
        raise FileNotFoundError(
            f"Frozen dev tuning report not found at {tuning_report_path}. Run 'tune-dev' first."
        )
    return FrozenRetrievalConfig(**data["frozen_config"])


def build_retrievers_from_config(
    config: FrozenRetrievalConfig,
    *,
    corpus_dir: Path = CORPUS_DIR,
    work_dir: Path = DATA_DIR,
    source_dbs: dict[str, Path] | None = None,
    token_counter: TokenCounter | None = None,
    embedder: DenseEmbedder | None = None,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Instantiate isolated retrievers (a)-(d) under the shared token budget."""
    counter = token_counter or LocalHFTokenCounter(DEFAULT_TOKENIZER_MODEL)
    articles = load_ingested_corpus(corpus_dir)
    chunks = build_corpus_chunks(articles, strategy=config.vector_chunk_strategy)
    vec_embedder = embedder or LocalSentenceEmbedder(config.vector_model)
    work_paths, source_hashes = prepare_stage3_db_copies(work_dir=work_dir, source_dbs=source_dbs)

    retrievers: dict[str, Any] = {
        "a_vector_search": PlainVectorRetriever(
            chunks,
            vec_embedder,
            counter,
            max_context_tokens=config.max_context_tokens,
        ),
        "b_jarvis_no_merges": JarvisGraphRetriever(
            "b_jarvis_no_merges",
            work_paths["b_jarvis_no_merges"],
            config.to_bfs_config(use_reasoning=False),
            counter,
            max_context_tokens=config.max_context_tokens,
            derived_reserve_ratio=0.0,
            bfs_mode=config.bfs_mode,
        ),
        "c_jarvis_merges": JarvisGraphRetriever(
            "c_jarvis_merges",
            work_paths["c_jarvis_merges"],
            config.to_bfs_config(use_reasoning=False),
            counter,
            max_context_tokens=config.max_context_tokens,
            derived_reserve_ratio=0.0,
            bfs_mode=config.bfs_mode,
        ),
        "d_jarvis_merges_reasoning": JarvisGraphRetriever(
            "d_jarvis_merges_reasoning",
            work_paths["d_jarvis_merges_reasoning"],
            config.to_bfs_config(use_reasoning=True),
            counter,
            max_context_tokens=config.max_context_tokens,
            derived_reserve_ratio=config.derived_reserve_ratio,
            bfs_mode=config.bfs_mode,
        ),
    }
    retrievers["e_hybrid_vector_jarvis"] = HybridVectorJarvisRetriever(
        retrievers["a_vector_search"],
        retrievers["d_jarvis_merges_reasoning"],
        counter,
        max_context_tokens=config.max_context_tokens,
        vector_fraction=config.hybrid_vector_fraction,
    )
    return retrievers, source_hashes


def tune_hybrid_split_on_dev(
    *,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT_PATH,
    corpus_dir: Path = CORPUS_DIR,
    work_dir: Path = DATA_DIR,
    source_dbs: dict[str, Path] | None = None,
    fractions: Sequence[float] = (0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.75, 0.80),
    token_counter: TokenCounter | None = None,
    embedder: DenseEmbedder | None = None,
) -> dict[str, Any]:
    """Tune ONLY the vector vs JARVIS (d) token split ratio for system (e) on dev (0 API calls)."""
    report = _read_json(tuning_report_path, None)
    if not report or "frozen_config" not in report:
        raise FileNotFoundError(
            f"Frozen dev tuning report not found at {tuning_report_path}. Run 'tune-dev' first."
        )

    frozen_cfg = FrozenRetrievalConfig(**report["frozen_config"])
    dev_questions = load_frozen_questions(frozen_csv, split="dev")
    retrievers, _ = build_retrievers_from_config(
        frozen_cfg,
        corpus_dir=corpus_dir,
        work_dir=work_dir,
        source_dbs=source_dbs,
        token_counter=token_counter,
        embedder=embedder,
    )
    vec_ret: PlainVectorRetriever = retrievers["a_vector_search"]
    jarvis_d: JarvisGraphRetriever = retrievers["d_jarvis_merges_reasoning"]
    hybrid_ret: HybridVectorJarvisRetriever = retrievers["e_hybrid_vector_jarvis"]

    vec_ret.precompute_queries([q.question for q in dev_questions])
    precomputed_d = [jarvis_d.extract_ranked_facts(q.question) for q in dev_questions]

    split_trials: list[dict[str, Any]] = []
    for frac in fractions:
        outputs = [
            hybrid_ret.combine(
                q.question,
                vector_fraction_override=frac,
                precomputed_facts=pre_d,
            )
            for q, pre_d in zip(dev_questions, precomputed_d)
        ]
        stats = compute_retrieval_hit_summary(dev_questions, outputs)
        mean_v_tok = round(
            statistics.mean(float(o.metadata.get("vector_tokens", 0)) for o in outputs), 2
        )
        mean_j_tok = round(
            statistics.mean(float(o.metadata.get("jarvis_tokens", 0)) for o in outputs), 2
        )
        split_trials.append(
            {
                "vector_fraction": round(float(frac), 4),
                "jarvis_target_fraction": round(1.0 - float(frac), 4),
                "vector_budget_tokens": int(round(frozen_cfg.max_context_tokens * float(frac))),
                "mean_vector_tokens": mean_v_tok,
                "mean_jarvis_tokens": mean_j_tok,
                **stats,
            }
        )

    best_trial = max(
        split_trials,
        key=lambda t: (
            t["answerable_hit_rate"],
            t["multi_hop_two_hop_hit_rate"],
            t["multi_hop_answer_hit_rate"],
            t["single_fact_hit_rate"],
            -abs(t["vector_fraction"] - 0.5),
        ),
    )
    best_frac = float(best_trial["vector_fraction"])

    # Compute exact frozen dev hit rates side-by-side for (a)-(d) + chosen (e).
    dev_by_system: dict[str, Any] = {}
    for sys_name in ("a_vector_search", "b_jarvis_no_merges", "c_jarvis_merges", "d_jarvis_merges_reasoning"):
        outs = [retrievers[sys_name].retrieve(q.question) for q in dev_questions]
        dev_by_system[sys_name] = compute_retrieval_hit_summary(dev_questions, outs)
    dev_by_system["e_hybrid_vector_jarvis"] = {
        "vector_fraction": best_frac,
        **best_trial,
    }

    report["frozen_config"]["hybrid_vector_fraction"] = best_frac
    report["hybrid_split_tuning"] = {
        "created_at_utc": _utc_now_iso(),
        "api_calls_used": 0,
        "max_context_tokens": frozen_cfg.max_context_tokens,
        "chosen_vector_fraction": best_frac,
        "split_trials": split_trials,
        "dev_hit_rates_by_system": dev_by_system,
    }
    _atomic_write_json(tuning_report_path, report)
    return report["hybrid_split_tuning"]


def build_aicredits_answer_client(
    *,
    model: str = DEFAULT_ANSWER_MODEL,
    dotenv_path: Path | str = ".env",
    timeout: float = 120.0,
    max_retries: int = 5,
    min_request_interval: float = 0.5,
) -> OpenAICompatibleClient:
    """Create a fresh AICredits OpenAICompatibleClient without logging secrets."""
    load_dotenv(dotenv_path, override=False)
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


def format_answer_prompt(system_name: str, question: str, context: str) -> tuple[str, str]:
    """Return (system_prompt, user_prompt) for closed-book (0) or grounded RAG (a)-(d)."""
    if system_name == "0_no_retrieval":
        return CLOSED_BOOK_SYSTEM_PROMPT, f"Question: {question}\n\nAnswer:"
    ctx_block = context.strip() if context.strip() else "(No relevant facts retrieved.)"
    user_prompt = (
        f"Context:\n{ctx_block}\n\n"
        f"Question: {question}\n\n"
        "Answer (short phrase/sentence using only context, or 'Unanswerable'):"
    )
    return CONTEXT_SYSTEM_PROMPT, user_prompt


def _load_spend_ledger(ledger_path: Path) -> dict[str, Any]:
    return _read_json(
        ledger_path,
        {
            "cumulative_stage3_spend_inr": 0.0,
            "initial_key_usage_inr": None,
            "last_known_key_usage_inr": None,
            "events": [],
        },
    )


def _sync_cumulative_spend(ledger: dict[str, Any], bal: dict[str, Any]) -> float:
    """Reconcile tracked Stage 3 spend with settled AICredits key usage."""
    cur_usage = float(bal.get("key_usage_inr", 0.0))
    if ledger.get("initial_key_usage_inr") is None:
        ledger["initial_key_usage_inr"] = cur_usage
    init_usage = float(ledger["initial_key_usage_inr"])
    observed_total = max(0.0, cur_usage - init_usage)
    cumulative = max(float(ledger.get("cumulative_stage3_spend_inr", 0.0)), observed_total)
    ledger["cumulative_stage3_spend_inr"] = round(cumulative, 6)
    ledger["last_known_key_usage_inr"] = round(cur_usage, 6)
    return cumulative


def _check_budget_available(
    *,
    cumulative_spend_inr: float,
    max_spend_inr: float,
    bal: dict[str, Any],
) -> tuple[bool, str | None]:
    if cumulative_spend_inr >= max_spend_inr:
        return (
            False,
            f"Reached Stage 3 spend cap: ₹{cumulative_spend_inr:.4f} >= ₹{max_spend_inr:.2f}",
        )
    key_limit = bal.get("key_limit_inr")
    key_usage = float(bal.get("key_usage_inr", 0.0))
    if key_limit is not None and key_usage >= float(key_limit) - 0.05:
        return False, f"Reached API key limit: ₹{key_usage:.4f} / ₹{float(key_limit):.2f}"
    if float(bal.get("credits_inr", 1.0)) <= 0.05:
        return False, f"Account credits exhausted: ₹{float(bal.get('credits_inr', 0.0)):.4f}"
    return True, None


def run_answering(
    *,
    split: str,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    tuning_report_path: Path = DEFAULT_TUNING_REPORT_PATH,
    answers_cache_path: Path = DEFAULT_ANSWERS_CACHE_PATH,
    ledger_path: Path = DEFAULT_SPEND_LEDGER_PATH,
    max_calls: int | None = None,
    max_spend_inr: float = DEFAULT_MAX_SPEND_INR,
    systems: Sequence[str] = SYSTEM_ORDER,
    client_factory: Callable[[], LLMClient] | None = None,
    balance_fetcher: Callable[..., dict[str, Any]] = fetch_aicredits_balance,
    retrievers_override: dict[str, Any] | None = None,
    token_counter: TokenCounter | None = None,
) -> dict[str, Any]:
    """Run stateless per-question answering on dev or test with resumable cache & spend cap."""
    if split not in {"dev", "test"}:
        raise ValueError(f"Unsupported split: {split!r}")

    questions = load_frozen_questions(frozen_csv, split=split)
    frozen_cfg = load_frozen_config(tuning_report_path)

    if retrievers_override is None:
        retrievers, source_hashes = build_retrievers_from_config(
            frozen_cfg, token_counter=token_counter
        )
    else:
        retrievers = retrievers_override
        source_hashes = {}

    cache: dict[str, dict[str, Any]] = _read_json(answers_cache_path, {})
    ledger = _load_spend_ledger(ledger_path)

    start_bal = balance_fetcher(include_credits=True)
    session_start_key_usage = float(start_bal["key_usage_inr"])
    cumulative_spend = _sync_cumulative_spend(ledger, start_bal)

    client = client_factory() if client_factory is not None else build_aicredits_answer_client()

    calls_this_run = 0
    prompt_tokens_this_run = 0
    completion_tokens_this_run = 0
    session_spend_inr = 0.0
    stopped_reason: str | None = None

    # Pre-compute deterministic retrievals per question locally (0 API calls) so every
    # system sees the exact question isolated before any remote calls happen.
    for q in questions:
        for sys_name in systems:
            cache_key = f"{split}:{sys_name}:{q.id}"
            if cache_key in cache:
                continue

            if max_calls is not None and calls_this_run >= max_calls:
                stopped_reason = f"Reached --max-calls={max_calls}"
                break

            cur_bal = balance_fetcher(include_credits=False)
            cumulative_spend = _sync_cumulative_spend(ledger, cur_bal)
            ok, reason = _check_budget_available(
                cumulative_spend_inr=cumulative_spend,
                max_spend_inr=max_spend_inr,
                bal=cur_bal,
            )
            if not ok:
                stopped_reason = reason
                break

            if sys_name == "0_no_retrieval":
                ret = RetrievalOutput("0_no_retrieval", "", 0, {})
            else:
                ret = retrievers[sys_name].retrieve(q.question)

            hit_info = evaluate_retrieval_hit(q, ret.context) if sys_name != "0_no_retrieval" else {
                "applicable": q.question_type != "unanswerable",
                "answer_hit": False if q.question_type != "unanswerable" else None,
                "two_hop_hit": False if q.question_type == "multi_hop" else None,
            }

            sys_prompt, usr_prompt = format_answer_prompt(sys_name, q.question, ret.context)
            pre_usage = float(cur_bal["key_usage_inr"])

            t0 = time.perf_counter()
            resp: LLMResponse = client.complete_with_metadata(usr_prompt, system_prompt=sys_prompt)
            latency_s = time.perf_counter() - t0

            post_bal = balance_fetcher(include_credits=False)
            post_usage = float(post_bal["key_usage_inr"])
            call_delta_inr = max(0.0, post_usage - pre_usage)

            calls_this_run += 1
            prompt_tokens_this_run += int(resp.prompt_tokens)
            completion_tokens_this_run += int(resp.completion_tokens)
            session_spend_inr += call_delta_inr
            cumulative_spend += call_delta_inr

            cache[cache_key] = {
                "cache_key": cache_key,
                "split": split,
                "system": sys_name,
                "qid": q.id,
                "question_type": q.question_type,
                "article": q.article,
                "article_2": q.article_2,
                "context_tokens": ret.context_tokens,
                "retrieval_metadata": ret.metadata,
                "retrieval_hit": hit_info,
                "answer": resp.content.strip(),
                "finish_reason": resp.finish_reason,
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "latency_s": round(latency_s, 4),
                "cost_delta_inr": round(call_delta_inr, 6),
                "model": getattr(client, "model", DEFAULT_ANSWER_MODEL),
                "timestamp_utc": _utc_now_iso(),
            }
            _atomic_write_json(answers_cache_path, cache)

            ledger["cumulative_stage3_spend_inr"] = round(cumulative_spend, 6)
            ledger["last_known_key_usage_inr"] = round(post_usage, 6)
            ledger["events"].append(
                {
                    "kind": "answer",
                    "key": cache_key,
                    "prompt_tokens": int(resp.prompt_tokens),
                    "completion_tokens": int(resp.completion_tokens),
                    "cost_delta_inr": round(call_delta_inr, 6),
                    "timestamp_utc": _utc_now_iso(),
                }
            )
            _atomic_write_json(ledger_path, ledger)

        if stopped_reason is not None:
            break

    end_bal = balance_fetcher(include_credits=True)
    # Reconcile balance delta cleanly in case /auth/key reflects settled charge slightly after response.
    observed_delta = max(0.0, float(end_bal["key_usage_inr"]) - session_start_key_usage)
    if observed_delta > session_spend_inr:
        diff = observed_delta - session_spend_inr
        cumulative_spend += diff
        session_spend_inr = observed_delta
        ledger["cumulative_stage3_spend_inr"] = round(cumulative_spend, 6)
        ledger["last_known_key_usage_inr"] = round(float(end_bal["key_usage_inr"]), 6)
        _atomic_write_json(ledger_path, ledger)

    # Verify DB sources were never touched.
    for sys_name, old_hash in source_hashes.items():
        if sha256_file(SOURCE_DBS[sys_name]) != old_hash:
            raise RuntimeError(f"Source DB {SOURCE_DBS[sys_name]} hash changed during run!")

    split_total_needed = len(questions) * len(systems)
    split_cached_now = sum(
        1 for q in questions for s in systems if f"{split}:{s}:{q.id}" in cache
    )

    return {
        "split": split,
        "calls_made_this_run": calls_this_run,
        "split_cached_count": split_cached_now,
        "split_total_needed": split_total_needed,
        "stopped_reason": stopped_reason,
        "prompt_tokens_this_run": prompt_tokens_this_run,
        "completion_tokens_this_run": completion_tokens_this_run,
        "session_spend_inr": round(session_spend_inr, 6),
        "cumulative_stage3_spend_inr": round(cumulative_spend, 6),
        "start_balance": start_bal,
        "end_balance": end_bal,
        "max_spend_inr": max_spend_inr,
    }


def build_blind_grading_batches(
    *,
    split: str,
    questions: Sequence[BenchmarkQuestion],
    cache: dict[str, dict[str, Any]],
    existing_grades: dict[str, dict[str, Any]],
    systems: Sequence[str] = SYSTEM_ORDER,
    batch_size: int = 15,
    seed: int = 42,
) -> tuple[list[list[dict[str, str]]], dict[str, str]]:
    """Build blind shuffled G2 batches containing zero system labels or contexts."""
    q_by_id = {q.id: q for q in questions}
    ungraded_keys: list[str] = []
    for q in questions:
        for sys_name in systems:
            key = f"{split}:{sys_name}:{q.id}"
            if key in cache and key not in existing_grades:
                ungraded_keys.append(key)

    rng = random.Random(seed)
    rng.shuffle(ungraded_keys)

    blind_to_cache_key: dict[str, str] = {}
    items: list[dict[str, str]] = []
    for idx, key in enumerate(ungraded_keys):
        opaque_id = f"g_{split}_{idx + 1:04d}"
        blind_to_cache_key[opaque_id] = key
        rec = cache[key]
        q = q_by_id[rec["qid"]]
        items.append(
            {
                "id": opaque_id,
                "question": q.question,
                "question_type": q.question_type,
                "reference_answer": q.answer,
                "model_answer": rec["answer"],
            }
        )

    batches = [items[i : i + batch_size] for i in range(0, len(items), batch_size)]
    return batches, blind_to_cache_key


def parse_blind_grade_response(
    raw_text: str,
    expected_ids: Sequence[str],
) -> dict[str, dict[str, Any]]:
    """Parse JSON grading array returned by blind G2 judge."""
    cleaned = _THINK_RE.sub("", raw_text).strip()
    fence = _CODE_FENCE_RE.search(cleaned)
    if fence:
        cleaned = fence.group(1).strip()
    match = _JSON_ARRAY_RE.search(cleaned)
    if not match:
        raise ValueError(f"Could not locate JSON array in grader response: {cleaned[:200]}")

    parsed_list = json.loads(match.group(0))
    if not isinstance(parsed_list, list):
        raise ValueError("Grader response JSON is not a list")

    expected_set = set(expected_ids)
    results: dict[str, dict[str, Any]] = {}
    valid_labels = {
        "correct",
        "false_unanswerable",
        "hallucinated_answerable",
        "wrong_answer",
    }
    for entry in parsed_list:
        if not isinstance(entry, dict):
            continue
        oid = str(entry.get("id", "")).strip()
        if oid not in expected_set:
            continue
        correct = bool(entry.get("correct", False))
        label = str(entry.get("label", "correct" if correct else "wrong_answer")).strip()
        if label not in valid_labels:
            label = "correct" if correct else "wrong_answer"
        results[oid] = {
            "id": oid,
            "correct": correct,
            "label": label,
            "reason": str(entry.get("reason", "")).strip(),
        }

    missing = expected_set - set(results.keys())
    if missing:
        raise ValueError(f"Grader omitted {len(missing)} item(s): {sorted(missing)[:5]}")
    return results


def run_blind_grading(
    *,
    split: str,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    answers_cache_path: Path = DEFAULT_ANSWERS_CACHE_PATH,
    grades_cache_path: Path = DEFAULT_GRADES_CACHE_PATH,
    ledger_path: Path = DEFAULT_SPEND_LEDGER_PATH,
    batch_size: int = 15,
    max_spend_inr: float = DEFAULT_MAX_SPEND_INR,
    systems: Sequence[str] = SYSTEM_ORDER,
    seed: int = 42,
    client_factory: Callable[[], LLMClient] | None = None,
    balance_fetcher: Callable[..., dict[str, Any]] = fetch_aicredits_balance,
) -> dict[str, Any]:
    """Run shuffled, anonymized G2 blind grading over cached answers on split."""
    questions = load_frozen_questions(frozen_csv, split=split)
    cache: dict[str, dict[str, Any]] = _read_json(answers_cache_path, {})
    grades: dict[str, dict[str, Any]] = _read_json(grades_cache_path, {})
    ledger = _load_spend_ledger(ledger_path)

    batches, blind_map = build_blind_grading_batches(
        split=split,
        questions=questions,
        cache=cache,
        existing_grades=grades,
        systems=systems,
        batch_size=batch_size,
        seed=seed,
    )
    if not batches:
        return {"split": split, "batches_run": 0, "items_graded": 0, "stopped_reason": None}

    start_bal = balance_fetcher(include_credits=True)
    session_start_key_usage = float(start_bal["key_usage_inr"])
    cumulative_spend = _sync_cumulative_spend(ledger, start_bal)
    client = client_factory() if client_factory is not None else build_aicredits_answer_client()

    batches_run = 0
    items_graded = 0
    stopped_reason: str | None = None

    for batch in batches:
        cur_bal = balance_fetcher(include_credits=False)
        cumulative_spend = _sync_cumulative_spend(ledger, cur_bal)
        ok, reason = _check_budget_available(
            cumulative_spend_inr=cumulative_spend,
            max_spend_inr=max_spend_inr,
            bal=cur_bal,
        )
        if not ok:
            stopped_reason = reason
            break

        pre_usage = float(cur_bal["key_usage_inr"])
        user_prompt = json.dumps(batch, indent=2, ensure_ascii=False)
        resp = client.complete_with_metadata(user_prompt, system_prompt=BLIND_GRADER_SYSTEM_PROMPT)
        parsed = parse_blind_grade_response(resp.content, [item["id"] for item in batch])

        post_bal = balance_fetcher(include_credits=False)
        post_usage = float(post_bal["key_usage_inr"])
        call_delta = max(0.0, post_usage - pre_usage)
        cumulative_spend += call_delta
        batches_run += 1

        for oid, grade_info in parsed.items():
            cache_key = blind_map[oid]
            rec = cache[cache_key]
            grades[cache_key] = {
                "cache_key": cache_key,
                "split": split,
                "system": rec["system"],
                "qid": rec["qid"],
                "question_type": rec["question_type"],
                "correct": grade_info["correct"],
                "label": grade_info["label"],
                "reason": grade_info["reason"],
                "blind_id": oid,
                "grader_model": getattr(client, "model", DEFAULT_ANSWER_MODEL),
                "timestamp_utc": _utc_now_iso(),
            }
            items_graded += 1

        _atomic_write_json(grades_cache_path, grades)
        ledger["cumulative_stage3_spend_inr"] = round(cumulative_spend, 6)
        ledger["last_known_key_usage_inr"] = round(post_usage, 6)
        ledger["events"].append(
            {
                "kind": "grade",
                "split": split,
                "batch_size": len(batch),
                "prompt_tokens": int(resp.prompt_tokens),
                "completion_tokens": int(resp.completion_tokens),
                "cost_delta_inr": round(call_delta, 6),
                "timestamp_utc": _utc_now_iso(),
            }
        )
        _atomic_write_json(ledger_path, ledger)

    end_bal = balance_fetcher(include_credits=True)
    observed_delta = max(0.0, float(end_bal["key_usage_inr"]) - session_start_key_usage)
    if observed_delta > 0.0:
        ledger["last_known_key_usage_inr"] = round(float(end_bal["key_usage_inr"]), 6)
        _atomic_write_json(ledger_path, ledger)

    return {
        "split": split,
        "batches_run": batches_run,
        "items_graded": items_graded,
        "stopped_reason": stopped_reason,
        "cumulative_stage3_spend_inr": round(cumulative_spend, 6),
        "end_balance": end_bal,
    }


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    """Compute exact 95% Wilson score binomial confidence interval."""
    if n <= 0:
        return 0.0, 0.0
    p = k / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return round(max(0.0, center - margin), 4), round(min(1.0, center + margin), 4)


def exact_mcnemar_test(
    baseline_outcomes: Sequence[bool],
    other_outcomes: Sequence[bool],
) -> dict[str, Any]:
    """Compute two-sided exact McNemar binomial test on paired binary outcomes."""
    if len(baseline_outcomes) != len(other_outcomes):
        raise ValueError("Paired McNemar inputs must have equal length")
    n = len(baseline_outcomes)
    n11 = sum(1 for b, o in zip(baseline_outcomes, other_outcomes) if b and o)
    n10 = sum(1 for b, o in zip(baseline_outcomes, other_outcomes) if b and not o)
    n01 = sum(1 for b, o in zip(baseline_outcomes, other_outcomes) if (not b) and o)
    n00 = sum(1 for b, o in zip(baseline_outcomes, other_outcomes) if (not b) and (not o))
    discordant = n10 + n01
    if discordant == 0:
        p_val = 1.0
    else:
        m = min(n10, n01)
        one_sided = sum(math.comb(discordant, i) for i in range(m + 1)) / (2 ** discordant)
        p_val = min(1.0, 2.0 * one_sided)
    base_acc = (n11 + n10) / n if n else 0.0
    other_acc = (n11 + n01) / n if n else 0.0
    return {
        "n_paired": n,
        "both_correct": n11,
        "baseline_only": n10,
        "other_only": n01,
        "both_wrong": n00,
        "discordant_pairs": discordant,
        "baseline_accuracy": round(base_acc, 4),
        "other_accuracy": round(other_acc, 4),
        "delta_accuracy": round(other_acc - base_acc, 4),
        "exact_p_value": round(p_val, 6),
        "significant_0_05": bool(p_val < 0.05),
    }


def generate_split_report(
    *,
    split: str,
    frozen_csv: Path = DEFAULT_FROZEN_CSV,
    answers_cache_path: Path = DEFAULT_ANSWERS_CACHE_PATH,
    grades_cache_path: Path = DEFAULT_GRADES_CACHE_PATH,
    output_path: Path | None = None,
    systems: Sequence[str] = SYSTEM_ORDER,
) -> dict[str, Any]:
    """Compile per-system accuracy, Wilson CIs, McNemar vs vector, hit rates, tokens, latency, and failures."""
    questions = load_frozen_questions(frozen_csv, split=split)
    cache: dict[str, dict[str, Any]] = _read_json(answers_cache_path, {})
    grades: dict[str, dict[str, Any]] = _read_json(grades_cache_path, {})

    system_reports: dict[str, Any] = {}
    paired_correct_by_sys: dict[str, dict[str, bool]] = {}
    for sys_name in systems:
        paired_correct_by_sys[sys_name] = {}
        by_type: dict[str, list[dict[str, Any]]] = {
            "single_fact": [],
            "multi_hop": [],
            "unanswerable": [],
        }
        ctx_tokens: list[int] = []
        prompt_tokens: list[int] = []
        completion_tokens: list[int] = []
        latencies: list[float] = []
        ret_ans_hits = 0
        ret_ans_total = 0
        ret_two_hop_hits = 0
        ret_two_hop_total = 0
        failure_counts: dict[str, int] = {}
        failures: list[dict[str, Any]] = []

        for q in questions:
            key = f"{split}:{sys_name}:{q.id}"
            ans = cache.get(key)
            grd = grades.get(key)
            if ans is None:
                continue
            ctx_tokens.append(int(ans.get("context_tokens", 0)))
            prompt_tokens.append(int(ans.get("prompt_tokens", 0)))
            completion_tokens.append(int(ans.get("completion_tokens", 0)))
            latencies.append(float(ans.get("latency_s", 0.0)))

            hit = ans.get("retrieval_hit", {})
            if hit.get("applicable"):
                ret_ans_total += 1
                if hit.get("answer_hit"):
                    ret_ans_hits += 1
                if q.question_type == "multi_hop":
                    ret_two_hop_total += 1
                    if hit.get("two_hop_hit"):
                        ret_two_hop_hits += 1

            if grd is not None:
                entry = {"qid": q.id, "correct": bool(grd["correct"]), "label": grd["label"]}
                paired_correct_by_sys[sys_name][q.id] = bool(grd["correct"])
                by_type.setdefault(q.question_type, []).append(entry)
                if not grd["correct"]:
                    lbl = grd["label"]
                    if (
                        lbl == "wrong_answer"
                        and sys_name != "0_no_retrieval"
                        and hit.get("applicable")
                        and not hit.get("answer_hit")
                    ):
                        lbl = "retrieval_miss"
                    failure_counts[lbl] = failure_counts.get(lbl, 0) + 1
                    failures.append(
                        {
                            "qid": q.id,
                            "type": q.question_type,
                            "label": lbl,
                            "answer": ans["answer"],
                            "reference": q.answer,
                            "reason": grd.get("reason", ""),
                        }
                    )

        accuracy_by_type: dict[str, Any] = {}
        all_graded: list[dict[str, Any]] = []
        for qtype, items in by_type.items():
            all_graded.extend(items)
            k = sum(1 for it in items if it["correct"])
            n = len(items)
            lo, hi = wilson_interval(k, n)
            accuracy_by_type[qtype] = {
                "correct": k,
                "total": n,
                "accuracy": round(k / n, 4) if n else None,
                "wilson_95_ci": [lo, hi] if n else None,
            }

        k_all = sum(1 for it in all_graded if it["correct"])
        n_all = len(all_graded)
        lo_all, hi_all = wilson_interval(k_all, n_all)

        system_reports[sys_name] = {
            "answered_count": len(prompt_tokens),
            "graded_count": n_all,
            "overall_correct": k_all,
            "overall_accuracy": round(k_all / n_all, 4) if n_all else None,
            "overall_wilson_95_ci": [lo_all, hi_all] if n_all else None,
            "accuracy_by_type": accuracy_by_type,
            "retrieval_answer_hit_rate": (
                round(ret_ans_hits / ret_ans_total, 4) if ret_ans_total else None
            ),
            "retrieval_answer_hits": f"{ret_ans_hits}/{ret_ans_total}" if ret_ans_total else None,
            "retrieval_two_hop_hit_rate": (
                round(ret_two_hop_hits / ret_two_hop_total, 4) if ret_two_hop_total else None
            ),
            "mean_context_tokens": round(statistics.mean(ctx_tokens), 2) if ctx_tokens else 0.0,
            "total_prompt_tokens": sum(prompt_tokens),
            "total_completion_tokens": sum(completion_tokens),
            "mean_latency_s": round(statistics.mean(latencies), 3) if latencies else 0.0,
            "failure_counts": failure_counts,
            "failures": failures,
        }

    paired_vs_vector: dict[str, Any] = {}
    vec_map = paired_correct_by_sys.get("a_vector_search", {})
    if vec_map:
        for sys_name in systems:
            if sys_name == "a_vector_search":
                continue
            other_map = paired_correct_by_sys.get(sys_name, {})
            common_qs = [q for q in questions if q.id in vec_map and q.id in other_map]
            if not common_qs:
                continue
            by_qtype: dict[str, Any] = {}
            for qtype in ("single_fact", "multi_hop", "unanswerable"):
                sub_qs = [q for q in common_qs if q.question_type == qtype]
                if sub_qs:
                    by_qtype[qtype] = exact_mcnemar_test(
                        [vec_map[q.id] for q in sub_qs],
                        [other_map[q.id] for q in sub_qs],
                    )
            paired_vs_vector[sys_name] = {
                **exact_mcnemar_test(
                    [vec_map[q.id] for q in common_qs],
                    [other_map[q.id] for q in common_qs],
                ),
                "by_type": by_qtype,
            }

    report = {
        "created_at_utc": _utc_now_iso(),
        "split": split,
        "provenance_note": AI_VERDICT_PROVENANCE,
        "systems": system_reports,
        "paired_vs_vector_search": paired_vs_vector,
    }
    if output_path is not None:
        _atomic_write_json(output_path, report)
    return report


def _parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 3 RAG benchmark framework for JARVIS.")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("freeze", help="Freeze benchmark questions excluding 'drop' rows.")

    tune_p = sub.add_parser("tune-dev", help="Grid-search retrieval on dev locally (0 API calls).")
    tune_p.add_argument("--budgets", nargs="+", type=int, default=[450, 650, 850])

    hyb_p = sub.add_parser(
        "tune-hybrid-dev",
        help="Tune ONLY hybrid system (e) vector/JARVIS token split on dev (0 API calls).",
    )
    hyb_p.add_argument(
        "--fractions",
        nargs="+",
        type=float,
        default=[0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.75, 0.80],
    )

    run_p = sub.add_parser("run", help="Run stateless LLM answering on dev or test.")
    run_p.add_argument("--split", choices=["dev", "test"], required=True)
    run_p.add_argument("--max-calls", type=int, default=None)
    run_p.add_argument("--max-spend-inr", type=float, default=DEFAULT_MAX_SPEND_INR)

    grade_p = sub.add_parser("grade", help="Run blind G2 LLM grading on dev or test.")
    grade_p.add_argument("--split", choices=["dev", "test"], required=True)
    grade_p.add_argument("--batch-size", type=int, default=15)
    grade_p.add_argument("--max-spend-inr", type=float, default=DEFAULT_MAX_SPEND_INR)

    rep_p = sub.add_parser("report", help="Generate split evaluation JSON report from cache.")
    rep_p.add_argument("--split", choices=["dev", "test"], required=True)

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = _parse_args(argv)
    if args.command == "freeze":
        manifest = freeze_benchmark()
        print(json.dumps(manifest, indent=2))
        return 0
    if args.command == "tune-dev":
        rep = tune_retrieval_on_dev(token_budgets=args.budgets)
        print("FROZEN_CONFIG:", json.dumps(rep["frozen_config"], indent=2))
        print("BUDGET_SUMMARIES:", json.dumps(rep["budget_summaries"], indent=2))
        return 0
    if args.command == "tune-hybrid-dev":
        rep = tune_hybrid_split_on_dev(fractions=args.fractions)
        print("HYBRID_SPLIT_TUNING:", json.dumps(rep, indent=2))
        return 0
    if args.command == "run":
        summary = run_answering(
            split=args.split,
            max_calls=args.max_calls,
            max_spend_inr=args.max_spend_inr,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "grade":
        summary = run_blind_grading(
            split=args.split,
            batch_size=args.batch_size,
            max_spend_inr=args.max_spend_inr,
        )
        print(json.dumps(summary, indent=2))
        return 0
    if args.command == "report":
        out = RESULTS_DIR / f"stage3_{args.split}_report.json"
        rep = generate_split_report(split=args.split, output_path=out)
        print(json.dumps(rep, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
