"""Batched, strict-LLM, quota-aware, resumable corpus ingestion into SQLite."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Callable

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.engine import Jarvis
from jarvis.extractor import format_chunk_batch_prompt
from jarvis.llm import (
    LLMDailyQuotaError,
    LLMError,
    LLMOutputTruncatedError,
    OpenAICompatibleClient,
    auto_detect_llm_client,
    load_dotenv,
)
from jarvis.merging import export_mixed_unlabelled_pairs
from jarvis.models import Triple

DEFAULT_CORPUS_DIR = Path("data/corpus")
DEFAULT_DB_PATH = Path("data/corpus.db")
DEFAULT_STATE_PATH = Path("data/corpus_ingest_state.json")
DEFAULT_PAIRS_CSV = Path("data/pairs_to_label.csv")

DEFAULT_SUBCHUNK_CHARS = 5000
DEFAULT_SUBCHUNK_PARAGRAPHS = 8
DEFAULT_MAX_BATCH_CHARS = 50000
DEFAULT_TIMEOUT = 600.0
DEFAULT_MAX_RETRIES = 3
DEFAULT_DAILY_QUOTA = 20
DEFAULT_MIN_REQUEST_INTERVAL = 15.0

DATA_STRUCTURE_TRIAL_BASELINE = {
    "article": "Data_structure.txt",
    "words": 1246,
    "chunks": 3,
    "unique_edges": 177,
    "unique_edges_per_1000_words": round(177 / 1.246, 2),
}


@dataclass(frozen=True)
class ChunkItem:
    """A single paragraph chunk belonging to one corpus article."""

    article: str
    chunk_index: int
    prompt_chunk_id: str
    canonical_id: str
    state_id: str
    text: str
    chars: int
    words: int


def _pacific_quota_date(now_utc: datetime | None = None) -> str:
    """Return US Pacific (America/Los_Angeles) YYYY-MM-DD without requiring tzdata."""
    utc_dt = now_utc or datetime.now(timezone.utc)
    if utc_dt.tzinfo is None:
        utc_dt = utc_dt.replace(tzinfo=timezone.utc)
    else:
        utc_dt = utc_dt.astimezone(timezone.utc)

    year = utc_dt.year
    # Second Sunday of March at 02:00 PST (10:00 UTC)
    mar1 = datetime(year, 3, 1, tzinfo=timezone.utc)
    first_sun_mar = 1 + ((6 - mar1.weekday()) % 7)
    dst_start_utc = datetime(year, 3, first_sun_mar + 7, 10, 0, tzinfo=timezone.utc)

    # First Sunday of November at 02:00 PDT (09:00 UTC)
    nov1 = datetime(year, 11, 1, tzinfo=timezone.utc)
    first_sun_nov = 1 + ((6 - nov1.weekday()) % 7)
    dst_end_utc = datetime(year, 11, first_sun_nov, 9, 0, tzinfo=timezone.utc)

    offset_hours = -7 if dst_start_utc <= utc_dt < dst_end_utc else -8
    pacific_dt = utc_dt.astimezone(timezone(timedelta(hours=offset_hours)))
    return pacific_dt.strftime("%Y-%m-%d")


def chunk_paragraphs(
    text: str,
    *,
    max_chars: int = DEFAULT_SUBCHUNK_CHARS,
    max_paragraphs: int = DEFAULT_SUBCHUNK_PARAGRAPHS,
) -> list[str]:
    """Group consecutive paragraphs into chunks bounded by max_chars and max_paragraphs."""
    paragraphs = [p.strip() for p in re.split(r"\n+", text) if p.strip()]
    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for para in paragraphs:
        added_len = len(para) + (2 if current else 0)
        if current and (len(current) >= max_paragraphs or current_len + added_len > max_chars):
            chunks.append("\n\n".join(current))
            current = [para]
            current_len = len(para)
        else:
            current.append(para)
            current_len += added_len

    if current:
        chunks.append("\n\n".join(current))
    return chunks


def list_corpus_files(corpus_dir: Path = DEFAULT_CORPUS_DIR) -> list[Path]:
    """Return sorted corpus .txt files excluding SOURCES.txt."""
    return sorted(
        p for p in corpus_dir.glob("*.txt") if p.name.upper() != "SOURCES.TXT"
    )


def _chunk_id(filename: str, idx: int, chunk_text: str) -> str:
    digest = hashlib.sha256(chunk_text.encode("utf-8")).hexdigest()[:12]
    return f"{filename}::chunk_{idx}::{digest}"


def build_article_chunks(
    file_path: Path,
    *,
    max_chars: int = DEFAULT_SUBCHUNK_CHARS,
    max_paragraphs: int = DEFAULT_SUBCHUNK_PARAGRAPHS,
) -> list[ChunkItem]:
    """Build deterministic ChunkItem objects for one article."""
    raw_chunks = chunk_paragraphs(
        file_path.read_text(encoding="utf-8"),
        max_chars=max_chars,
        max_paragraphs=max_paragraphs,
    )
    items: list[ChunkItem] = []
    for idx, chunk_text in enumerate(raw_chunks):
        prompt_cid = f"chunk_{idx}"
        items.append(
            ChunkItem(
                article=file_path.name,
                chunk_index=idx,
                prompt_chunk_id=prompt_cid,
                canonical_id=f"{file_path.name}::{prompt_cid}",
                state_id=_chunk_id(file_path.name, idx, chunk_text),
                text=chunk_text,
                chars=len(chunk_text),
                words=len(chunk_text.split()),
            )
        )
    return items


def batch_article_chunks(
    chunks: list[ChunkItem],
    *,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    completed_set: set[str] | None = None,
    prompt_mode: str = "flat",
) -> list[list[ChunkItem]]:
    """Group unfinished chunks within a single article into prompt batches <= max_batch_chars."""
    if not chunks:
        return []
    article_name = chunks[0].article
    for c in chunks:
        if c.article != article_name:
            raise ValueError("Cannot batch chunks from different articles together")

    done = completed_set or set()
    pending = [c for c in chunks if c.state_id not in done]
    if not pending:
        return []

    batches: list[list[ChunkItem]] = []
    current: list[ChunkItem] = []

    for item in pending:
        if current:
            candidate = [*current, item]
            prompt_len = len(
                format_chunk_batch_prompt(
                    [(c.prompt_chunk_id, c.text) for c in candidate],
                    article_name=article_name,
                    prompt_mode=prompt_mode,
                )
            )
            if prompt_len > max_batch_chars:
                batches.append(current)
                current = [item]
                continue
        current.append(item)

    if current:
        batches.append(current)
    return batches


def build_corpus_plan(
    files: list[Path],
    *,
    max_chars: int = DEFAULT_SUBCHUNK_CHARS,
    max_paragraphs: int = DEFAULT_SUBCHUNK_PARAGRAPHS,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    completed_set: set[str] | None = None,
    prompt_mode: str = "flat",
) -> dict[str, Any]:
    """Compute exact per-article and per-batch request plan without making any LLM calls."""
    planned_batches: list[dict[str, Any]] = []
    by_article: dict[str, Any] = {}

    for file_path in files:
        all_chunks = build_article_chunks(
            file_path, max_chars=max_chars, max_paragraphs=max_paragraphs
        )
        batches = batch_article_chunks(
            all_chunks,
            max_batch_chars=max_batch_chars,
            completed_set=completed_set,
            prompt_mode=prompt_mode,
        )
        article_batches: list[dict[str, Any]] = []
        for b_idx, batch in enumerate(batches):
            prompt_chars = len(
                format_chunk_batch_prompt(
                    [(c.prompt_chunk_id, c.text) for c in batch],
                    article_name=file_path.name,
                    prompt_mode=prompt_mode,
                )
            )
            entry = {
                "article": file_path.name,
                "batch_index": b_idx,
                "chunk_count": len(batch),
                "chunk_ids": [c.prompt_chunk_id for c in batch],
                "text_chars": sum(c.chars for c in batch),
                "prompt_chars": prompt_chars,
                "words": sum(c.words for c in batch),
            }
            article_batches.append(entry)
            planned_batches.append(entry)

        by_article[file_path.name] = {
            "total_subchunks": len(all_chunks),
            "planned_requests": len(article_batches),
            "total_words": sum(c.words for c in all_chunks),
            "total_chars": sum(c.chars for c in all_chunks),
            "batches": article_batches,
        }

    return {
        "max_batch_chars": max_batch_chars,
        "subchunk_max_chars": max_chars,
        "subchunk_max_paragraphs": max_paragraphs,
        "total_articles": len(files),
        "total_subchunks": sum(v["total_subchunks"] for v in by_article.values()),
        "total_planned_requests": len(planned_batches),
        "articles": by_article,
        "batches": planned_batches,
    }


def _load_state(state_path: Path) -> dict[str, Any]:
    today_pt = _pacific_quota_date()
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
    else:
        state = {}

    state.setdefault("completed_chunks", [])
    state.setdefault("total_http_attempts", int(state.get("total_llm_calls", 0)))
    state.setdefault("total_llm_calls", 0)
    state.setdefault("total_retries", 0)
    state.setdefault("total_fallbacks", 0)
    state.setdefault("total_truncation_splits", 0)
    state.setdefault("total_prompt_tokens", 0)
    state.setdefault("total_completion_tokens", 0)
    state.setdefault("total_elapsed_sec", 0.0)
    state.setdefault("last_http_request_ts", None)
    state.setdefault("active_model", None)
    state.setdefault("batch_history", [])
    state.setdefault("truncation_events", [])
    state.setdefault("sample_triples", {})

    if state.get("quota_date_pt") != today_pt:
        state["quota_date_pt"] = today_pt
        state["http_attempts_today"] = 0
        state["http_attempts_today_by_model"] = {}
    else:
        state.setdefault("http_attempts_today", 0)
        by_model = state.setdefault("http_attempts_today_by_model", {})
        if state["http_attempts_today"] > 0 and not by_model:
            prev_model = (
                state.get("active_model")
                or os.environ.get("JARVIS_LLM_MODEL")
                or "gemini-4-hydrogen"
            )
            by_model[str(prev_model)] = int(state["http_attempts_today"])
    return state


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def _triple_to_dict(t: Triple) -> dict[str, Any]:
    return {
        "chunk_id": t.chunk_id or t.source_text,
        "subject": t.subject,
        "relation": t.relation,
        "object": t.object,
        "confidence": t.confidence,
        "negated": t.negated,
    }


_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bvs)(?<!\bal)(?<!\bfig)(?<!\beq)(?<!\bU\.S)(?<!\b[A-Z])(?<!\d)[.!?]+(?:\s+|$)"
)
_STOPWORDS = frozenset(
    {
        "a",
        "an",
        "the",
        "is",
        "are",
        "was",
        "were",
        "be",
        "of",
        "in",
        "on",
        "at",
        "to",
        "for",
        "by",
        "with",
        "as",
        "and",
        "or",
        "from",
        "into",
        "that",
        "this",
        "has",
        "have",
        "had",
    }
)


def split_chunk_sentences(text: str) -> list[str]:
    """Split chunk text into readable sentences/lines without tearing common abbreviations."""
    sentences: list[str] = []
    for para in re.split(r"\n+", text):
        cleaned_para = para.strip()
        if not cleaned_para:
            continue
        start = 0
        for match in _SENTENCE_BREAK_RE.finditer(cleaned_para):
            end = match.end()
            piece = cleaned_para[start:end].strip()
            if piece:
                sentences.append(piece)
            start = end
        tail = cleaned_para[start:].strip()
        if tail:
            sentences.append(tail)
    return sentences


def find_best_source_sentence(triple: Triple, sentences: list[str]) -> str:
    """Return the highest-overlap verbatim sentence in the chunk for an extracted triple."""
    if not sentences:
        return ""

    subj = triple.subject.lower().strip()
    obj = triple.object.lower().strip()
    rel_words = [w for w in triple.relation.lower().replace("_", " ").split() if w not in _STOPWORDS]
    query_tokens = {
        w
        for text_part in (subj, obj, " ".join(rel_words))
        for w in re.findall(r"[a-z0-9]+", text_part)
        if w not in _STOPWORDS
    }

    best_sentence = ""
    best_score = -1.0
    for idx, sent in enumerate(sentences):
        lower = sent.lower()
        subj_hit = bool(subj and subj in lower)
        obj_hit = bool(obj and obj in lower)
        sent_tokens = set(re.findall(r"[a-z0-9]+", lower))
        overlap = len(query_tokens & sent_tokens)
        score = (4.0 if subj_hit else 0.0) + (4.0 if obj_hit else 0.0) + (3.0 if (subj_hit and obj_hit) else 0.0)
        if query_tokens:
            score += 3.0 * (overlap / len(query_tokens))
        else:
            score += overlap
        # Slight tie-breaker preferring fuller factual sentences over bare 1-word headings
        if score > best_score or (score == best_score and len(sent) > len(best_sentence)):
            best_score = score
            best_sentence = sent
    return best_sentence if best_score > 0.0 else ""


def sample_random_triples_with_source_sentences(
    triples: list[Triple],
    chunks_by_canonical_id: dict[str, ChunkItem],
    *,
    count: int = 20,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Sample random triples and match each to the best source sentence from its chunk."""
    if not triples:
        return []
    rng = random.Random(seed)
    chosen = rng.sample(triples, min(count, len(triples)))
    sentences_cache: dict[str, list[str]] = {}
    results: list[dict[str, Any]] = []
    for t in chosen:
        cid = t.chunk_id or t.source_text
        if cid not in sentences_cache:
            chunk = chunks_by_canonical_id.get(cid)
            sentences_cache[cid] = split_chunk_sentences(chunk.text) if chunk else []
        src_sent = find_best_source_sentence(t, sentences_cache[cid])
        item = _triple_to_dict(t)
        item["source_sentence"] = src_sent
        results.append(item)
    return results


def _split_chunk_by_paragraphs(chunk: ChunkItem) -> list[ChunkItem] | None:
    """Split a single chunk in half by paragraphs when even a 1-chunk request truncates."""
    paragraphs = [p.strip() for p in re.split(r"\n+", chunk.text) if p.strip()]
    if len(paragraphs) <= 1:
        return None
    mid = len(paragraphs) // 2
    halves = ["\n\n".join(paragraphs[:mid]), "\n\n".join(paragraphs[mid:])]
    split_items: list[ChunkItem] = []
    for suffix, part_text in zip(("a", "b"), halves):
        part_cid = f"{chunk.prompt_chunk_id}_{suffix}"
        split_items.append(
            ChunkItem(
                article=chunk.article,
                chunk_index=chunk.chunk_index,
                prompt_chunk_id=part_cid,
                canonical_id=chunk.canonical_id,  # map back to parent canonical chunk ID
                state_id=f"{chunk.state_id}::{suffix}",
                text=part_text,
                chars=len(part_text),
                words=len(part_text.split()),
            )
        )
    return split_items


def select_first_large_batch(
    files: list[Path],
    *,
    article_name: str = "Central_processing_unit.txt",
    max_chars: int = DEFAULT_SUBCHUNK_CHARS,
    max_paragraphs: int = DEFAULT_SUBCHUNK_PARAGRAPHS,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    completed_set: set[str] | None = None,
    prompt_mode: str = "flat",
) -> list[ChunkItem]:
    """Select one ~50k-char large article batch (defaults to Central_processing_unit.txt batch 0)."""
    target_files = [f for f in files if f.name == article_name] or files
    for f in target_files:
        chunks = build_article_chunks(f, max_chars=max_chars, max_paragraphs=max_paragraphs)
        batches = batch_article_chunks(
            chunks,
            max_batch_chars=max_batch_chars,
            completed_set=completed_set,
            prompt_mode=prompt_mode,
        )
        if batches:
            return batches[0]
    return []


def ingest_batches(
    batches: list[list[ChunkItem]],
    *,
    all_files: list[Path] | None = None,
    db_path: Path = DEFAULT_DB_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    quota_state_path: Path | None = None,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    model: str | None = None,
    prompt_mode: str = "flat",
    timeout: float = DEFAULT_TIMEOUT,
    max_retries: int = DEFAULT_MAX_RETRIES,
    max_chars: int = DEFAULT_SUBCHUNK_CHARS,
    max_paragraphs: int = DEFAULT_SUBCHUNK_PARAGRAPHS,
    max_batch_chars: int = DEFAULT_MAX_BATCH_CHARS,
    daily_quota_limit: int = DEFAULT_DAILY_QUOTA,
    max_http_calls: int | None = None,
    allow_truncation_split: bool = True,
    retry_503_wait_sec: float = 0.0,
    min_request_interval: float = DEFAULT_MIN_REQUEST_INTERVAL,
    inter_batch_sleep: float = 0.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    """Strictly ingest pre-grouped single-article batches with truncation splitting and quota tracking."""
    files_for_plan = all_files if all_files is not None else list_corpus_files(corpus_dir)
    full_plan = build_corpus_plan(
        files_for_plan,
        max_chars=max_chars,
        max_paragraphs=max_paragraphs,
        max_batch_chars=max_batch_chars,
        completed_set=None,
        prompt_mode=prompt_mode,
    )

    load_dotenv(".env", override=False)
    state = _load_state(state_path)
    completed_set = set(state.get("completed_chunks", []))

    q_state_path = quota_state_path if quota_state_path is not None else state_path
    q_state = _load_state(q_state_path) if q_state_path != state_path else state

    target_model = (
        model
        or state.get("active_model")
        or q_state.get("active_model")
        or os.environ.get("JARVIS_LLM_MODEL")
        or "gpt-4o-mini"
    ).strip()

    q_by_model = q_state.setdefault("http_attempts_today_by_model", {})
    used_today_model = int(q_by_model.get(target_model, 0))
    remaining_today = max(0, daily_quota_limit - used_today_model)
    effective_call_cap = (
        min(remaining_today, max_http_calls) if max_http_calls is not None else remaining_today
    )

    def _on_http_attempt() -> None:
        now_ts = time.time()
        state["http_attempts_today"] = int(state.get("http_attempts_today", 0)) + 1
        cur_by_model = state.setdefault("http_attempts_today_by_model", {})
        cur_by_model[target_model] = int(cur_by_model.get(target_model, 0)) + 1
        state["total_http_attempts"] = int(state.get("total_http_attempts", 0)) + 1
        state["last_http_request_ts"] = now_ts
        _save_state(state_path, state)
        if q_state is not state:
            q_state["http_attempts_today"] = int(q_state.get("http_attempts_today", 0)) + 1
            q_cur_by_model = q_state.setdefault("http_attempts_today_by_model", {})
            q_cur_by_model[target_model] = int(q_cur_by_model.get(target_model, 0)) + 1
            q_state["total_http_attempts"] = int(q_state.get("total_http_attempts", 0)) + 1
            q_state["last_http_request_ts"] = now_ts
            _save_state(q_state_path, q_state)

    retry_statuses = frozenset({429, 500, 502, 504}) if retry_503_wait_sec > 0.0 else None
    client = auto_detect_llm_client(
        dotenv_path=".env",
        timeout=timeout,
        max_retries=max_retries,
        retry_statuses=retry_statuses,
        max_total_calls=effective_call_cap,
        on_http_attempt=_on_http_attempt,
        model=target_model,
        min_request_interval=min_request_interval,
        initial_last_request_ts=q_state.get("last_http_request_ts"),
    )
    if client is None:
        raise RuntimeError(
            "No LLM configured in environment or .env. Stopping without regex fallback."
        )

    jarvis = Jarvis(
        llm_client=client,
        db_path=db_path,
        save_batch_size=None,  # explicit flush after each finished batch
        auto_merge=False,
        strict_llm=True,
    )

    attempts_before = getattr(client, "call_count", 0)
    retries_before = getattr(client, "retry_count", 0)
    pt_before = getattr(client, "total_prompt_tokens", 0)
    ct_before = getattr(client, "total_completion_tokens", 0)
    run_start = time.perf_counter()

    # If auto_detect_llm_client returned a mocked non-OpenAICompatibleClient (in tests),
    # still track call_count delta in finally, otherwise on_http_attempt tracks each call live.
    live_hook_active = isinstance(client, OpenAICompatibleClient)

    extracted_all: list[Triple] = []
    finish_reasons_seen: list[str | None] = []
    batches_completed_now = 0
    chunks_processed_now = 0
    splits_this_run = 0

    def _check_daily_quota() -> None:
        cur_model_today = int(
            q_state.get("http_attempts_today_by_model", {}).get(target_model, 0)
        )
        if cur_model_today >= daily_quota_limit:
            raise LLMDailyQuotaError(
                f"Daily quota limit reached for {target_model} ({cur_model_today}/{daily_quota_limit} HTTP attempts today)"
            )

    def _is_http_503(exc: BaseException) -> bool:
        cur: BaseException | None = exc
        while cur is not None:
            if isinstance(cur, LLMError) and getattr(cur, "status_code", None) == 503:
                return True
            if "LLM HTTP 503" in str(cur):
                return True
            cur = cur.__cause__ or cur.__context__
        return False

    def _run_batch_recursive(
        batch: list[ChunkItem],
        *,
        mark_state_ids: bool = True,
    ) -> list[Triple]:
        nonlocal batches_completed_now, chunks_processed_now, splits_this_run
        if not batch:
            return []
        article = batch[0].article
        if any(c.article != article for c in batch):
            raise ValueError("Refusing to mix chunks from different articles in one request")

        _check_daily_quota()

        while True:
            try:
                res = jarvis.extractor.extract_batch_with_metadata(
                    [(c.prompt_chunk_id, c.text) for c in batch],
                    article_name=article,
                    strict=True,
                    prompt_mode=prompt_mode,
                )
                break
            except LLMOutputTruncatedError as exc:
                state.setdefault("truncation_events", []).append(
                    {
                        "article": article,
                        "chunk_ids": [c.prompt_chunk_id for c in batch],
                        "text_chars": sum(c.chars for c in batch),
                        "finish_reason": exc.finish_reason,
                    }
                )
                if not allow_truncation_split:
                    _save_state(state_path, state)
                    raise

                splits_this_run += 1
                state["total_truncation_splits"] = int(state.get("total_truncation_splits", 0)) + 1
                _save_state(state_path, state)

                if len(batch) > 1:
                    mid = len(batch) // 2
                    left_triples = _run_batch_recursive(batch[:mid], mark_state_ids=mark_state_ids)
                    right_triples = _run_batch_recursive(batch[mid:], mark_state_ids=mark_state_ids)
                    return [*left_triples, *right_triples]

                sub_pieces = _split_chunk_by_paragraphs(batch[0])
                if sub_pieces is None:
                    raise
                t_a = _run_batch_recursive([sub_pieces[0]], mark_state_ids=False)
                t_b = _run_batch_recursive([sub_pieces[1]], mark_state_ids=False)
                if mark_state_ids:
                    completed_set.add(batch[0].state_id)
                    chunks_processed_now += 1
                    state["completed_chunks"] = sorted(completed_set)
                    _save_state(state_path, state)
                return [*t_a, *t_b]
            except Exception as exc:
                if retry_503_wait_sec > 0.0 and _is_http_503(exc):
                    batches_left = max(
                        1,
                        sum(1 for b in batches if any(c.state_id not in completed_set for c in b)),
                    )
                    cur_model_today = int(
                        q_state.get("http_attempts_today_by_model", {}).get(target_model, 0)
                    )
                    requests_left = max(0, daily_quota_limit - cur_model_today)
                    state.setdefault("service_unavailable_events", []).append(
                        {
                            "article": article,
                            "chunk_ids": [c.prompt_chunk_id for c in batch],
                            "requests_left_today": requests_left,
                            "batches_left": batches_left,
                        }
                    )
                    _save_state(state_path, state)
                    if requests_left <= 0 or requests_left < batches_left - 2:
                        raise LLMDailyQuotaError(
                            f"Stopping on HTTP 503: requests left today for {target_model} "
                            f"({requests_left}) is fewer than batches_left - 2 "
                            f"({batches_left - 2}; {batches_left} batches left)."
                        ) from exc
                    sleep_fn(retry_503_wait_sec)
                    _check_daily_quota()
                    continue
                raise

        if res.used_fallback:
            raise RuntimeError(
                f"Unexpected regex fallback on {article}; strict mode requires LLM extraction."
            )

        canonical_map = {c.prompt_chunk_id: c.canonical_id for c in batch}
        mapped_triples: list[Triple] = []
        for t in res.triples:
            canonical_cid = canonical_map.get(t.chunk_id or "", f"{article}::{t.chunk_id}")
            mapped_triples.append(
                Triple(
                    subject=t.subject,
                    relation=t.relation,
                    object=t.object,
                    confidence=t.confidence,
                    source_text=canonical_cid,
                    negated=t.negated,
                    chunk_id=canonical_cid,
                ).normalized()
            )

        jarvis.ingest_triples(mapped_triples)
        jarvis.flush(incremental=True)

        if mark_state_ids:
            for c in batch:
                completed_set.add(c.state_id)
            chunks_processed_now += len(batch)
            state["completed_chunks"] = sorted(completed_set)

        state["active_model"] = target_model
        finish_reasons_seen.append(res.finish_reason)
        batches_completed_now += 1
        extracted_all.extend(mapped_triples)

        file_samples = state.setdefault("sample_triples", {}).setdefault(article, [])
        for t in mapped_triples:
            if len(file_samples) < 30:
                file_samples.append(_triple_to_dict(t))

        state.setdefault("batch_history", []).append(
            {
                "model": target_model,
                "article": article,
                "chunk_ids": [c.prompt_chunk_id for c in batch],
                "text_chars": sum(c.chars for c in batch),
                "words": sum(c.words for c in batch),
                "raw_triples": len(mapped_triples),
                "dropped_unattributed": res.dropped_unattributed,
                "finish_reason": res.finish_reason,
                "http_attempts_today_model": state.get("http_attempts_today_by_model", {}).get(target_model, 0),
                "http_attempts_today_total": state.get("http_attempts_today", 0),
            }
        )
        _save_state(state_path, state)

        if inter_batch_sleep > 0:
            time.sleep(inter_batch_sleep)

        return mapped_triples

    try:
        for batch in batches:
            pending_in_batch = [c for c in batch if c.state_id not in completed_set]
            if not pending_in_batch:
                continue
            _run_batch_recursive(pending_in_batch, mark_state_ids=True)
    finally:
        run_elapsed = time.perf_counter() - run_start
        attempts_delta = getattr(client, "call_count", 0) - attempts_before
        retries_delta = getattr(client, "retry_count", 0) - retries_before
        pt_delta = getattr(client, "total_prompt_tokens", 0) - pt_before
        ct_delta = getattr(client, "total_completion_tokens", 0) - ct_before

        if not live_hook_active and attempts_delta > 0:
            now_ts = time.time()
            state["http_attempts_today"] = int(state.get("http_attempts_today", 0)) + attempts_delta
            cur_by_model = state.setdefault("http_attempts_today_by_model", {})
            cur_by_model[target_model] = int(cur_by_model.get(target_model, 0)) + attempts_delta
            state["total_http_attempts"] = int(state.get("total_http_attempts", 0)) + attempts_delta
            state["last_http_request_ts"] = now_ts
            if q_state is not state:
                q_state["http_attempts_today"] = int(q_state.get("http_attempts_today", 0)) + attempts_delta
                q_cur_by_model = q_state.setdefault("http_attempts_today_by_model", {})
                q_cur_by_model[target_model] = int(q_cur_by_model.get(target_model, 0)) + attempts_delta
                q_state["total_http_attempts"] = int(q_state.get("total_http_attempts", 0)) + attempts_delta
                q_state["last_http_request_ts"] = now_ts
                _save_state(q_state_path, q_state)

        state["total_llm_calls"] = int(state.get("total_llm_calls", 0)) + jarvis.extractor.llm_calls
        state["total_retries"] = int(state.get("total_retries", 0)) + retries_delta
        state["total_fallbacks"] = (
            int(state.get("total_fallbacks", 0)) + jarvis.extractor.fallback_count
        )
        state["total_prompt_tokens"] = int(state.get("total_prompt_tokens", 0)) + pt_delta
        state["total_completion_tokens"] = int(state.get("total_completion_tokens", 0)) + ct_delta
        state["total_elapsed_sec"] = round(
            float(state.get("total_elapsed_sec", 0.0)) + run_elapsed, 2
        )
        _save_state(state_path, state)
        stats_after = jarvis.stats()
        extractor_stats = jarvis.extraction_stats()
        jarvis.close()

    total_words_processed = sum(c.words for b in batches for c in b)
    total_chars_processed = sum(c.chars for b in batches for c in b)
    raw_per_1000 = (
        round((len(extracted_all) / total_words_processed) * 1000.0, 2)
        if total_words_processed > 0
        else 0.0
    )
    edges_per_1000 = (
        round((stats_after["edge_count"] / total_words_processed) * 1000.0, 2)
        if total_words_processed > 0
        else 0.0
    )

    per_chunk_counts: dict[str, int] = {}
    chunks_by_canonical_id: dict[str, ChunkItem] = {}
    for b in batches:
        for c in b:
            per_chunk_counts[c.canonical_id] = 0
            chunks_by_canonical_id[c.canonical_id] = c
    for t in extracted_all:
        cid = t.chunk_id or t.source_text
        per_chunk_counts[cid] = per_chunk_counts.get(cid, 0) + 1

    remaining_plan = build_corpus_plan(
        files_for_plan,
        max_chars=max_chars,
        max_paragraphs=max_paragraphs,
        max_batch_chars=max_batch_chars,
        completed_set=completed_set,
        prompt_mode=prompt_mode,
    )

    model_name = client.model if isinstance(client, OpenAICompatibleClient) else "custom"
    base_url = client.base_url if isinstance(client, OpenAICompatibleClient) else ""

    return {
        "model": model_name,
        "prompt_mode": prompt_mode,
        "db_path": str(db_path),
        "state_path": str(state_path),
        "base_url": base_url,
        "timeout_sec": timeout,
        "max_retries": max_retries,
        "min_request_interval_sec": min_request_interval,
        "daily_quota_limit": daily_quota_limit,
        "planned_requests_full_corpus": full_plan["total_planned_requests"],
        "remaining_planned_requests": remaining_plan["total_planned_requests"],
        "planned_requests_by_article": {
            name: info["planned_requests"] for name, info in full_plan["articles"].items()
        },
        "batches_requested": len(batches),
        "batches_completed_this_run": batches_completed_now,
        "chunks_processed_this_run": chunks_processed_now,
        "truncation_splits_this_run": splits_this_run,
        "finish_reasons": finish_reasons_seen,
        "http_attempts_this_run": attempts_delta,
        "http_attempts_today": q_state["http_attempts_today"],
        "http_attempts_today_by_model": q_state.get("http_attempts_today_by_model", {}),
        "total_http_attempts": q_state["total_http_attempts"],
        "retries_this_run": retries_delta,
        "fallback_count_this_run": extractor_stats["fallback_count"],
        "prompt_tokens_this_run": pt_delta,
        "completion_tokens_this_run": ct_delta,
        "elapsed_sec_this_run": round(run_elapsed, 2),
        "batch_text_chars": total_chars_processed,
        "batch_words": total_words_processed,
        "raw_triples_extracted": len(extracted_all),
        "raw_triples_per_1000_words": raw_per_1000,
        "graph_edges_after": stats_after["edge_count"],
        "graph_edges_per_1000_words": edges_per_1000,
        "baseline_edges_per_1000_words_delta": round(edges_per_1000 - 44.62, 2),
        "data_structure_trial_baseline": DATA_STRUCTURE_TRIAL_BASELINE,
        "triples_per_chunk": per_chunk_counts,
        "total_completed_chunks": len(completed_set),
        "total_corpus_subchunks": full_plan["total_subchunks"],
        "graph_stats": stats_after,
        "last_20_triples": [_triple_to_dict(t) for t in extracted_all[-20:]],
        "random_20_triples_with_sentences": sample_random_triples_with_source_sentences(
            extracted_all, chunks_by_canonical_id, count=20, seed=42
        ),
    }


def build_node_source_sentence_lookup(
    graph: Any,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    *,
    max_chars: int = DEFAULT_SUBCHUNK_CHARS,
    max_paragraphs: int = DEFAULT_SUBCHUNK_PARAGRAPHS,
) -> dict[str, str]:
    """Find the best verbatim source sentence for every node from its incident edge chunks."""
    chunks_by_cid: dict[str, ChunkItem] = {}
    if corpus_dir.exists():
        for file_path in list_corpus_files(corpus_dir):
            for item in build_article_chunks(
                file_path, max_chars=max_chars, max_paragraphs=max_paragraphs
            ):
                chunks_by_cid[item.canonical_id] = item

    sentences_cache: dict[str, list[str]] = {}
    node_sources: dict[str, list[str]] = {nid: [] for nid in graph.nodes}
    seen_per_node: dict[str, set[str]] = {nid: set() for nid in graph.nodes}

    for edge in graph.edges.values():
        for src in edge.source_texts:
            if not src:
                continue
            for end_id in (edge.source, edge.target):
                if end_id in seen_per_node and src not in seen_per_node[end_id]:
                    seen_per_node[end_id].add(src)
                    node_sources[end_id].append(src)

    lookup: dict[str, str] = {}
    for nid, node in graph.nodes.items():
        terms = [t.strip().lower() for t in [node.label, *sorted(node.aliases)] if t.strip()]
        term_patterns = [
            re.compile(rf"(?<!\w){re.escape(term)}(?!\w)", re.IGNORECASE)
            for term in terms
        ]
        term_tokens = {
            tok
            for term in terms
            for tok in re.findall(r"[a-z0-9]+", term)
            if tok not in _STOPWORDS
        }

        candidate_sentences: list[str] = []
        for src in node_sources.get(nid, []):
            if src in chunks_by_cid:
                if src not in sentences_cache:
                    sentences_cache[src] = split_chunk_sentences(chunks_by_cid[src].text)
                candidate_sentences.extend(sentences_cache[src])
            else:
                candidate_sentences.extend(split_chunk_sentences(src))

        best_sentence = ""
        best_score = -1.0
        for sent in candidate_sentences:
            lower = sent.lower()
            exact_word = any(pat.search(sent) for pat in term_patterns)
            substr_hit = any(term in lower for term in terms)
            sent_tokens = set(re.findall(r"[a-z0-9]+", lower))
            overlap = (
                len(term_tokens & sent_tokens) / len(term_tokens) if term_tokens else 0.0
            )
            score = (10.0 if exact_word else 0.0) + (6.0 if substr_hit else 0.0) + (3.0 * overlap)
            if len(sent) >= 25:
                score += 0.25
            if score > best_score or (score == best_score and len(sent) > len(best_sentence)):
                best_score = score
                best_sentence = sent

        if not best_sentence and candidate_sentences:
            best_sentence = candidate_sentences[0]
        lookup[nid] = best_sentence
    return lookup


DEFAULT_EXPORT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def export_corpus_pairs(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    output_csv: Path = DEFAULT_PAIRS_CSV,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    model_path: str = DEFAULT_EXPORT_MODEL,
) -> Path:
    """Export 200 unlabelled pairs using off-the-shelf MiniLM, source sentences, and no scores."""
    from jarvis.graph import KnowledgeGraph
    from jarvis.merging import SentenceTransformerScorer

    def _log(msg: str) -> None:
        print(f"[export-pairs] {msg}", flush=True)

    _log(f"Loading graph from {db_path}...")
    graph = KnowledgeGraph.load(db_path)
    _log(f"Loaded {len(graph.nodes)} nodes and {len(graph.edges)} edges. Building source-sentence lookup once...")
    sentence_lookup = build_node_source_sentence_lookup(graph, corpus_dir=corpus_dir)
    _log(f"Built source-sentence lookup for {len(sentence_lookup)} nodes. Loading model {model_path}...")
    scorer = SentenceTransformerScorer(model_path, batch_size=256)
    return export_mixed_unlabelled_pairs(
        graph,
        output_csv,
        high_sim_count=150,
        random_count=50,
        scorer=scorer,
        seed=42,
        source_sentence_lookup=sentence_lookup,
        progress_fn=_log,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", action="store_true", help="Print batch request plan and exit")
    parser.add_argument(
        "--trial-batch",
        nargs="?",
        const="Central_processing_unit.txt",
        default=None,
        help="Ingest ONE large ~50k article batch (default: Central_processing_unit.txt batch 0)",
    )
    parser.add_argument("--full", action="store_true", help="Ingest all remaining corpus batches")
    parser.add_argument("--export-pairs", action="store_true", help="Export 200 unlabelled pairs")
    parser.add_argument("--reset", action="store_true", help="Delete target db and state before running")
    parser.add_argument("--db-path", type=Path, default=DEFAULT_DB_PATH)
    parser.add_argument("--state-path", type=Path, default=DEFAULT_STATE_PATH)
    parser.add_argument("--quota-state", type=Path, default=None, help="Optional shared quota state file")
    parser.add_argument("--model", type=str, default=None, help="Explicit LLM model override")
    parser.add_argument("--prompt-mode", choices=["flat", "grouped"], default="flat")
    parser.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT)
    parser.add_argument("--max-retries", type=int, default=DEFAULT_MAX_RETRIES)
    parser.add_argument("--min-interval", type=float, default=DEFAULT_MIN_REQUEST_INTERVAL)
    parser.add_argument("--max-batch-chars", type=int, default=DEFAULT_MAX_BATCH_CHARS)
    parser.add_argument("--daily-limit", type=int, default=DEFAULT_DAILY_QUOTA)
    parser.add_argument("--max-http-calls", type=int, default=None)
    parser.add_argument("--no-split", action="store_true", help="Do not split batch automatically on truncation")
    parser.add_argument("--retry-503-wait", type=float, default=0.0, help="Seconds to wait before retrying HTTP 503")
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay between batches")
    args = parser.parse_args()

    if args.reset:
        for p in (args.db_path, args.state_path):
            if p.exists():
                p.unlink()

    files = list_corpus_files(DEFAULT_CORPUS_DIR)

    if args.plan:
        completed = set(_load_state(args.state_path).get("completed_chunks", []))
        plan = build_corpus_plan(
            files,
            max_batch_chars=args.max_batch_chars,
            completed_set=completed if not args.reset else None,
            prompt_mode=args.prompt_mode,
        )
        print(json.dumps(plan, indent=2))
        return

    if args.trial_batch is not None:
        state = _load_state(args.state_path)
        completed = set(state.get("completed_chunks", []))
        batch = select_first_large_batch(
            files,
            article_name=args.trial_batch,
            max_batch_chars=args.max_batch_chars,
            completed_set=completed,
            prompt_mode=args.prompt_mode,
        )
        summary = ingest_batches(
            [batch],
            all_files=files,
            db_path=args.db_path,
            state_path=args.state_path,
            quota_state_path=args.quota_state,
            model=args.model,
            prompt_mode=args.prompt_mode,
            timeout=args.timeout,
            max_retries=args.max_retries,
            max_batch_chars=args.max_batch_chars,
            daily_quota_limit=args.daily_limit,
            max_http_calls=args.max_http_calls,
            allow_truncation_split=not args.no_split,
            retry_503_wait_sec=args.retry_503_wait,
            min_request_interval=args.min_interval,
            inter_batch_sleep=args.sleep,
        )
        print(json.dumps(summary, indent=2))
        return

    if args.full:
        state = _load_state(args.state_path)
        completed = set(state.get("completed_chunks", []))
        all_batches: list[list[ChunkItem]] = []
        for f in files:
            chunks = build_article_chunks(f)
            all_batches.extend(
                batch_article_chunks(
                    chunks,
                    max_batch_chars=args.max_batch_chars,
                    completed_set=completed,
                    prompt_mode=args.prompt_mode,
                )
            )
        summary = ingest_batches(
            all_batches,
            all_files=files,
            db_path=args.db_path,
            state_path=args.state_path,
            quota_state_path=args.quota_state,
            model=args.model,
            prompt_mode=args.prompt_mode,
            timeout=args.timeout,
            max_retries=args.max_retries,
            max_batch_chars=args.max_batch_chars,
            daily_quota_limit=args.daily_limit,
            max_http_calls=args.max_http_calls,
            allow_truncation_split=not args.no_split,
            retry_503_wait_sec=args.retry_503_wait,
            min_request_interval=args.min_interval,
            inter_batch_sleep=args.sleep,
        )
        print(json.dumps(summary, indent=2))
        if args.export_pairs:
            out_csv = export_corpus_pairs(db_path=args.db_path)
            print(f"Exported 200 unlabelled pairs to {out_csv}")
        return

    if args.export_pairs:
        out_csv = export_corpus_pairs(db_path=args.db_path)
        print(f"Exported 200 unlabelled pairs to {out_csv}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
