"""Cached local semantic embeddings over JARVIS node labels/aliases and facts."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, Sequence

os.environ.setdefault("HF_DEACTIVATE_ASYNC_LOAD", "1")

if TYPE_CHECKING:
    from .graph import KnowledgeGraph


class TextEmbedder(Protocol):
    """Minimal dense embedding protocol usable with local HF models or test fakes."""

    model_name: str

    def encode(self, texts: Sequence[str]) -> list[list[float]]:
        """Encode texts into L2-normalized embedding vectors."""
        ...


_EMBEDDER_CACHE: dict[tuple[str, str | None], Any] = {}


class LocalSentenceEmbedder:
    """Offline SentenceTransformer wrapper cached by (model_name, device)."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        *,
        batch_size: int = 128,
        device: str | None = None,
    ) -> None:
        from sentence_transformers import SentenceTransformer

        self.model_name = model_name
        self.batch_size = batch_size
        cache_key = (model_name, device)
        if cache_key not in _EMBEDDER_CACHE:
            _EMBEDDER_CACHE[cache_key] = SentenceTransformer(
                model_name,
                device=device,
                local_files_only=True,
            )
        self.model = _EMBEDDER_CACHE[cache_key]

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


def format_fact_for_embedding(subject: str, relation: str, obj: str) -> str:
    """Format a graph triple into natural phrase text for semantic fact ranking."""
    rel_words = relation.replace("_", " ").strip()
    return f"{subject} {rel_words} {obj}".strip()


class SemanticGraphIndex:
    """Precomputed dense index over node labels/aliases and graph facts for a KnowledgeGraph."""

    def __init__(
        self,
        graph: KnowledgeGraph,
        embedder: TextEmbedder,
        *,
        cache_dir: str | Path | None = None,
    ) -> None:
        import numpy as np

        self.embedder = embedder
        self.model_name = getattr(embedder, "model_name", "custom")
        self.graph_signature = self._compute_graph_signature(graph)

        # Build deduplicated node surface inventory (label + all aliases).
        surface_strings: list[str] = []
        surface_index: dict[str, int] = {}
        node_to_surfaces: dict[str, list[int]] = {}
        for nid in sorted(graph.nodes):
            node = graph.nodes[nid]
            forms = [node.label, *sorted(node.aliases)]
            idxs: list[int] = []
            for form in forms:
                cleaned = " ".join(form.split()).strip()
                if not cleaned:
                    continue
                sidx = surface_index.get(cleaned)
                if sidx is None:
                    sidx = len(surface_strings)
                    surface_index[cleaned] = sidx
                    surface_strings.append(cleaned)
                idxs.append(sidx)
            if idxs:
                node_to_surfaces[nid] = idxs

        self.surface_strings = surface_strings
        self.node_to_surfaces = node_to_surfaces

        # Build canonical natural phrasing for all stored edges and derived facts.
        fact_keys: list[tuple[str, str, str, str]] = []
        fact_texts: list[str] = []
        for edge in graph.edges.values():
            src_lbl = graph.nodes[edge.source].label if edge.source in graph.nodes else edge.source
            obj_lbl = graph.nodes[edge.target].label if edge.target in graph.nodes else edge.target
            fact_keys.append(("stored", edge.source, edge.relation, edge.target))
            fact_texts.append(format_fact_for_embedding(src_lbl, edge.relation, obj_lbl))

        for df in graph.derived_facts.values():
            src_lbl = graph.nodes[df.subject].label if df.subject in graph.nodes else df.subject
            obj_lbl = graph.nodes[df.object].label if df.object in graph.nodes else df.object
            fact_keys.append(("derived", df.subject, df.relation, df.object))
            fact_texts.append(format_fact_for_embedding(src_lbl, df.relation, obj_lbl))

        self.fact_keys = fact_keys
        self.fact_key_to_idx = {k: i for i, k in enumerate(fact_keys)}
        self.fact_texts = fact_texts

        loaded = self._try_load_disk_cache(cache_dir, np)
        if loaded is not None:
            self.surface_matrix, self.fact_matrix = loaded
        else:
            raw_surf = embedder.encode(surface_strings) if surface_strings else []
            raw_fact = embedder.encode(fact_texts) if fact_texts else []
            self.surface_matrix = (
                np.asarray(raw_surf, dtype=np.float32)
                if raw_surf
                else np.zeros((0, 0), dtype=np.float32)
            )
            self.fact_matrix = (
                np.asarray(raw_fact, dtype=np.float32)
                if raw_fact
                else np.zeros((0, 0), dtype=np.float32)
            )
            self._save_disk_cache(cache_dir, np)

        self._query_vec_cache: dict[str, Any] = {}
        self._adhoc_fact_cache: dict[tuple[str, str, str, str], Any] = {}

    @staticmethod
    def _compute_graph_signature(graph: KnowledgeGraph) -> str:
        h = hashlib.sha256()
        h.update(f"N={len(graph.nodes)}|E={len(graph.edges)}|D={len(graph.derived_facts)}".encode("utf-8"))
        for nid in sorted(graph.nodes):
            node = graph.nodes[nid]
            h.update(f"\n{nid}:{node.label}:{'|'.join(sorted(node.aliases))}".encode("utf-8"))
        for ek in sorted(graph.edges):
            h.update(f"\nE:{ek[0]}|{ek[1]}|{ek[2]}".encode("utf-8"))
        for dk in sorted(graph.derived_facts):
            h.update(f"\nD:{dk[0]}|{dk[1]}|{dk[2]}".encode("utf-8"))
        return h.hexdigest()[:24]

    def _cache_paths(self, cache_dir: str | Path | None) -> tuple[Path, Path] | None:
        if cache_dir is None:
            return None
        safe_model = self.model_name.replace("/", "__").replace(":", "_")
        base = Path(cache_dir) / f"sem_{safe_model}_{self.graph_signature}"
        return base.with_suffix(".npz"), base.with_suffix(".meta.json")

    def _try_load_disk_cache(self, cache_dir: str | Path | None, np: Any) -> tuple[Any, Any] | None:
        paths = self._cache_paths(cache_dir)
        if paths is None:
            return None
        npz_path, meta_path = paths
        if not (npz_path.exists() and meta_path.exists()):
            return None
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if (
            meta.get("graph_signature") != self.graph_signature
            or meta.get("surface_count") != len(self.surface_strings)
            or meta.get("fact_count") != len(self.fact_texts)
        ):
            return None
        with np.load(npz_path) as data:
            return data["surface_matrix"], data["fact_matrix"]

    def _save_disk_cache(self, cache_dir: str | Path | None, np: Any) -> None:
        paths = self._cache_paths(cache_dir)
        if paths is None:
            return
        npz_path, meta_path = paths
        npz_path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(npz_path, surface_matrix=self.surface_matrix, fact_matrix=self.fact_matrix)
        meta_path.write_text(
            json.dumps(
                {
                    "model_name": self.model_name,
                    "graph_signature": self.graph_signature,
                    "surface_count": len(self.surface_strings),
                    "fact_count": len(self.fact_texts),
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    def encode_query(self, query_text: str) -> Any:
        import numpy as np

        cached = self._query_vec_cache.get(query_text)
        if cached is not None:
            return cached
        vec = np.asarray(self.embedder.encode([query_text])[0], dtype=np.float32)
        if len(self._query_vec_cache) < 2048:
            self._query_vec_cache[query_text] = vec
        return vec

    def score_nodes(self, query_text: str) -> dict[str, float]:
        """Return max cosine similarity over (label + aliases) for each node in the graph."""
        if self.surface_matrix.size == 0:
            return {}
        q_vec = self.encode_query(query_text)
        sims = self.surface_matrix @ q_vec
        scores: dict[str, float] = {}
        for nid, s_idxs in self.node_to_surfaces.items():
            best = max(float(sims[idx]) for idx in s_idxs)
            scores[nid] = best
        return scores

    def score_facts(
        self,
        query_text: str,
        items: Sequence[tuple[tuple[str, str, str, str], str]],
    ) -> dict[tuple[str, str, str, str], float]:
        """Return cosine similarity against query_text for each (fact_key, natural_text)."""
        if not items:
            return {}
        import numpy as np

        q_vec = self.encode_query(query_text)
        result: dict[tuple[str, str, str, str], float] = {}

        cached_indices: list[tuple[tuple[str, str, str, str], int]] = []
        missing_items: list[tuple[tuple[str, str, str, str], str]] = []
        for fkey, ftext in items:
            idx = self.fact_key_to_idx.get(fkey)
            if idx is not None and self.fact_matrix.size > 0:
                cached_indices.append((fkey, idx))
            elif fkey in self._adhoc_fact_cache:
                result[fkey] = float(self._adhoc_fact_cache[fkey] @ q_vec)
            else:
                missing_items.append((fkey, ftext))

        if cached_indices:
            idxs = [i for _, i in cached_indices]
            vecs = self.fact_matrix[idxs]
            dots = vecs @ q_vec
            for (fkey, _), val in zip(cached_indices, dots):
                result[fkey] = float(val)

        if missing_items:
            encoded = self.embedder.encode([t for _, t in missing_items])
            for (fkey, _), raw_v in zip(missing_items, encoded):
                v = np.asarray(raw_v, dtype=np.float32)
                self._adhoc_fact_cache[fkey] = v
                result[fkey] = float(v @ q_vec)

        return result
