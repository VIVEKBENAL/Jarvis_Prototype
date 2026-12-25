"""Chunked, strict-LLM, resumable corpus ingestion into SQLite + unlabelled pair export."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

from jarvis.engine import Jarvis
from jarvis.llm import OpenAICompatibleClient, auto_detect_llm_client
from jarvis.merging import export_mixed_unlabelled_pairs

DEFAULT_CORPUS_DIR = Path("data/corpus")
DEFAULT_DB_PATH = Path("data/corpus.db")
DEFAULT_STATE_PATH = Path("data/corpus_ingest_state.json")
DEFAULT_PAIRS_CSV = Path("data/pairs_to_label.csv")


def chunk_paragraphs(
    text: str,
    *,
    max_chars: int = 2400,
    max_paragraphs: int = 4,
) -> list[str]:
    """Group consecutive paragraphs into chunks of a few paragraphs bounded by max_chars."""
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


def _load_state(state_path: Path) -> dict[str, Any]:
    if state_path.exists():
        return json.loads(state_path.read_text(encoding="utf-8"))
    return {
        "completed_chunks": [],
        "total_llm_calls": 0,
        "total_retries": 0,
        "total_fallbacks": 0,
        "total_prompt_tokens": 0,
        "total_completion_tokens": 0,
        "total_elapsed_sec": 0.0,
        "sample_triples": {},
    }


def _save_state(state_path: Path, state: dict[str, Any]) -> None:
    state_path.parent.mkdir(parents=True, exist_ok=True)
    state_path.write_text(json.dumps(state, indent=2), encoding="utf-8")


def ingest_files(
    files: list[Path],
    *,
    corpus_dir: Path = DEFAULT_CORPUS_DIR,
    db_path: Path = DEFAULT_DB_PATH,
    state_path: Path = DEFAULT_STATE_PATH,
    timeout: float = 180.0,
    max_chars: int = 2400,
    max_paragraphs: int = 4,
    inter_chunk_sleep: float = 0.0,
) -> dict[str, Any]:
    """Strictly ingest target corpus files using LLM extraction with chunk-level resume."""
    client = auto_detect_llm_client(dotenv_path=".env", timeout=timeout)
    if client is None:
        raise RuntimeError(
            "No LLM configured in environment or .env. Stopping without regex fallback."
        )

    all_corpus_files = list_corpus_files(corpus_dir)
    all_chunks_by_file = {
        f.name: chunk_paragraphs(
            f.read_text(encoding="utf-8"),
            max_chars=max_chars,
            max_paragraphs=max_paragraphs,
        )
        for f in all_corpus_files
    }
    total_corpus_chunks = sum(len(v) for v in all_chunks_by_file.values())

    state = _load_state(state_path)
    completed_set = set(state.get("completed_chunks", []))

    jarvis = Jarvis(
        llm_client=client,
        db_path=db_path,
        save_batch_size=None,  # explicit flush after each finished chunk
        auto_merge=False,
        strict_llm=True,
    )

    run_calls_before = getattr(client, "call_count", 0)
    run_retries_before = getattr(client, "retry_count", 0)
    run_pt_before = getattr(client, "total_prompt_tokens", 0)
    run_ct_before = getattr(client, "total_completion_tokens", 0)
    run_start = time.perf_counter()

    extracted_for_files: list[dict[str, Any]] = []
    chunks_processed_now = 0

    try:
        for file_path in files:
            chunks = all_chunks_by_file.get(file_path.name)
            if chunks is None:
                chunks = chunk_paragraphs(
                    file_path.read_text(encoding="utf-8"),
                    max_chars=max_chars,
                    max_paragraphs=max_paragraphs,
                )

            file_samples = state.setdefault("sample_triples", {}).setdefault(file_path.name, [])
            for idx, chunk in enumerate(chunks):
                cid = _chunk_id(file_path.name, idx, chunk)
                if cid in completed_set:
                    continue

                res = jarvis.ingest(chunk)
                if res.extraction.used_fallback:
                    raise RuntimeError(
                        f"Unexpected fallback on {cid}; strict mode requires LLM extraction."
                    )

                jarvis.flush(incremental=True)
                completed_set.add(cid)
                chunks_processed_now += 1

                for t in res.extraction.triples:
                    triple_dict = {
                        "subject": t.subject,
                        "relation": t.relation,
                        "object": t.object,
                        "confidence": t.confidence,
                        "negated": t.negated,
                    }
                    extracted_for_files.append(triple_dict)
                    if len(file_samples) < 30:
                        file_samples.append(triple_dict)

                # Update persistent resume state after every finished chunk
                state["completed_chunks"] = list(completed_set)
                _save_state(state_path, state)

                if inter_chunk_sleep > 0:
                    time.sleep(inter_chunk_sleep)
    finally:
        run_elapsed = time.perf_counter() - run_start
        calls_delta = getattr(client, "call_count", 0) - run_calls_before
        retries_delta = getattr(client, "retry_count", 0) - run_retries_before
        pt_delta = getattr(client, "total_prompt_tokens", 0) - run_pt_before
        ct_delta = getattr(client, "total_completion_tokens", 0) - run_ct_before

        state["total_llm_calls"] = int(state.get("total_llm_calls", 0)) + calls_delta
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

    avg_sec_per_chunk = (
        run_elapsed / chunks_processed_now
        if chunks_processed_now > 0
        else (
            state["total_elapsed_sec"] / max(1, len(completed_set))
        )
    )
    avg_pt_per_chunk = (
        state["total_prompt_tokens"] / max(1, len(completed_set))
    )
    avg_ct_per_chunk = (
        state["total_completion_tokens"] / max(1, len(completed_set))
    )

    sample_pool = extracted_for_files or [
        t for f in files for t in state.get("sample_triples", {}).get(f.name, [])
    ]

    model_name = client.model if isinstance(client, OpenAICompatibleClient) else "custom"
    base_url = client.base_url if isinstance(client, OpenAICompatibleClient) else ""

    return {
        "model": model_name,
        "base_url": base_url,
        "timeout_sec": timeout,
        "files_requested": [f.name for f in files],
        "chunks_processed_this_run": chunks_processed_now,
        "total_completed_chunks": len(completed_set),
        "total_corpus_chunks_all_12": total_corpus_chunks,
        "chunks_per_file_all_12": {k: len(v) for k, v in all_chunks_by_file.items()},
        "llm_calls_this_run": extractor_stats["llm_calls"],
        "http_calls_this_run": calls_delta,
        "retries_this_run": retries_delta,
        "fallback_count_this_run": extractor_stats["fallback_count"],
        "cumulative_llm_calls": state["total_llm_calls"],
        "cumulative_fallbacks": state["total_fallbacks"],
        "prompt_tokens_this_run": pt_delta,
        "completion_tokens_this_run": ct_delta,
        "elapsed_sec_this_run": round(run_elapsed, 2),
        "estimated_all_12": {
            "estimated_llm_calls": total_corpus_chunks,
            "estimated_time_sec": round(avg_sec_per_chunk * total_corpus_chunks, 1),
            "estimated_time_min": round((avg_sec_per_chunk * total_corpus_chunks) / 60.0, 2),
            "estimated_prompt_tokens": int(round(avg_pt_per_chunk * total_corpus_chunks)),
            "estimated_completion_tokens": int(round(avg_ct_per_chunk * total_corpus_chunks)),
        },
        "graph_stats": stats_after,
        "sample_20_triples": sample_pool[:20],
    }


def export_corpus_pairs(
    *,
    db_path: Path = DEFAULT_DB_PATH,
    output_csv: Path = DEFAULT_PAIRS_CSV,
    model_path: str = "models/phase2/best_bi_encoder_full",
) -> Path:
    """Export 200 unlabelled pairs (150 high-sim + 50 random, shuffled, no scores)."""
    from jarvis.graph import KnowledgeGraph
    from jarvis.merging import SentenceTransformerScorer

    graph = KnowledgeGraph.load(db_path)
    if not Path(model_path).exists():
        model_path = "sentence-transformers/all-MiniLM-L6-v2"
    scorer = SentenceTransformerScorer(model_path, batch_size=256)
    return export_mixed_unlabelled_pairs(
        graph,
        output_csv,
        high_sim_count=150,
        random_count=50,
        scorer=scorer,
        seed=42,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trial", action="store_true", help="Ingest Data_structure.txt only")
    parser.add_argument("--full", action="store_true", help="Ingest all 12 corpus .txt files")
    parser.add_argument("--export-pairs", action="store_true", help="Export 200 unlabelled pairs")
    parser.add_argument("--timeout", type=float, default=180.0)
    parser.add_argument("--sleep", type=float, default=0.0, help="Optional delay between LLM calls")
    args = parser.parse_args()

    if args.trial:
        target = DEFAULT_CORPUS_DIR / "Data_structure.txt"
        summary = ingest_files([target], timeout=args.timeout, inter_chunk_sleep=args.sleep)
        print(json.dumps(summary, indent=2))
        return

    if args.full:
        files = list_corpus_files(DEFAULT_CORPUS_DIR)
        summary = ingest_files(files, timeout=args.timeout, inter_chunk_sleep=args.sleep)
        print(json.dumps(summary, indent=2))
        if args.export_pairs:
            out_csv = export_corpus_pairs()
            print(f"Exported 200 unlabelled pairs to {out_csv}")
        return

    if args.export_pairs:
        out_csv = export_corpus_pairs()
        print(f"Exported 200 unlabelled pairs to {out_csv}")
        return

    parser.print_help()


if __name__ == "__main__":
    main()
