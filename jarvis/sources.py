"""Shared corpus chunking and source-sentence resolution helpers for JARVIS."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .graph import KnowledgeGraph
    from .models import KnowledgeEdge

_SENTENCE_BREAK_RE = re.compile(
    r"(?<!\be\.g)(?<!\bi\.e)(?<!\betc)(?<!\bvs)(?<!\bal)(?<!\bfig)(?<!\beq)(?<!\bU\.S)(?<!\b[A-Z])(?<!\d)[.!?]+(?:\s+|$)"
)
_CHUNK_SENTENCE_CACHE: dict[tuple[str, int, int], dict[str, list[str]]] = {}


def split_sentences(text: str) -> list[str]:
    """Split chunk or paragraph text into readable sentences without tearing common abbreviations."""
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


def chunk_text_paragraphs(
    text: str,
    *,
    max_chars: int = 5000,
    max_paragraphs: int = 8,
) -> list[str]:
    """Group consecutive non-empty paragraphs into chunks bounded by chars and paragraph count."""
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


def load_corpus_chunk_sentences(
    corpus_dir: str | Path,
    *,
    max_chars: int = 5000,
    max_paragraphs: int = 8,
) -> dict[str, list[str]]:
    """Build or fetch cached mapping from '<article>.txt::chunk_k' to split sentences."""
    cdir = Path(corpus_dir)
    if not cdir.exists():
        return {}
    key = (str(cdir.resolve()), max_chars, max_paragraphs)
    cached = _CHUNK_SENTENCE_CACHE.get(key)
    if cached is not None:
        return cached

    chunk_sents: dict[str, list[str]] = {}
    files = sorted(p for p in cdir.glob("*.txt") if p.name.upper() != "SOURCES.TXT")
    for file_path in files:
        raw_chunks = chunk_text_paragraphs(
            file_path.read_text(encoding="utf-8"),
            max_chars=max_chars,
            max_paragraphs=max_paragraphs,
        )
        for idx, chunk_text in enumerate(raw_chunks):
            cid = f"{file_path.name}::chunk_{idx}"
            chunk_sents[cid] = split_sentences(chunk_text)

    _CHUNK_SENTENCE_CACHE[key] = chunk_sents
    return chunk_sents


def pick_best_chunk_sentence(
    graph: KnowledgeGraph,
    source_id: str,
    target_id: str,
    sentences: list[str],
) -> str:
    """Select the single sentence from a chunk best matching an edge's endpoints."""
    if not sentences:
        return ""
    src_node = graph.nodes.get(source_id)
    obj_node = graph.nodes.get(target_id)
    s_terms = (
        {source_id} | {a.lower() for a in src_node.aliases if a.strip()}
        if src_node is not None
        else {source_id}
    )
    o_terms = (
        {target_id} | {a.lower() for a in obj_node.aliases if a.strip()}
        if obj_node is not None
        else {target_id}
    )

    best_sent = sentences[0]
    best_score = -1
    for sent in sentences:
        low = sent.lower()
        hit_s = any(t and t in low for t in s_terms)
        hit_o = any(t and t in low for t in o_terms)
        score = (2 if hit_s else 0) + (2 if hit_o else 0) + (1 if len(sent) >= 25 else 0)
        if score > best_score:
            best_score = score
            best_sent = sent
    return best_sent


def resolve_edge_sources(
    graph: KnowledgeGraph,
    edge: KnowledgeEdge,
    chunk_sents: dict[str, list[str]] | None,
    *,
    with_chunk_prefix: bool = True,
) -> list[str]:
    """Resolve an edge's source_texts entries against chunk sentences when available."""
    if not edge.source_texts:
        return []
    if not chunk_sents:
        return list(edge.source_texts)

    resolved: list[str] = []
    for entry in edge.source_texts:
        sents = chunk_sents.get(entry)
        if not sents:
            resolved.append(entry)
            continue
        best_sent = pick_best_chunk_sentence(graph, edge.source, edge.target, sents)
        resolved.append(f"{entry} | {best_sent}" if with_chunk_prefix else best_sent)
    return resolved


def resolve_fact_source_sentence(
    graph: KnowledgeGraph,
    fact_key: tuple[str, str, str],
    *,
    is_derived: bool = False,
    chunk_sents: dict[str, list[str]] | None = None,
) -> str:
    """Resolve the best verbatim source sentence for a stored edge or derived fact."""
    if not is_derived:
        edge = graph.edges.get(fact_key)
        if edge is None or not edge.source_texts:
            return ""
        resolved = resolve_edge_sources(graph, edge, chunk_sents, with_chunk_prefix=False)
        for text in resolved:
            cleaned = text.strip()
            if cleaned and "::chunk_" not in cleaned:
                return cleaned
        return resolved[0].strip() if resolved else ""

    visited: set[tuple[str, str, str]] = set()
    collected_sents: list[str] = []
    seen_sents: set[str] = set()

    def _walk(key: tuple[str, str, str]) -> None:
        if key in visited:
            return
        visited.add(key)
        if key in graph.edges:
            sent = resolve_fact_source_sentence(
                graph, key, is_derived=False, chunk_sents=chunk_sents
            )
            if sent and sent not in seen_sents:
                seen_sents.add(sent)
                collected_sents.append(sent)
            return
        df = graph.derived_facts.get(key)
        if df is not None:
            for pkey in df.parent_keys:
                _walk(pkey)

    _walk(fact_key)
    return " ".join(collected_sents[:2])
