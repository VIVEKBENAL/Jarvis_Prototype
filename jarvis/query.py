"""Breadth-first sparse subgraph query engine for JARVIS."""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass

from .graph import KnowledgeGraph
from .models import KnowledgeEdge, QueryResult, Triple, normalize_concept

_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "about",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "can",
        "did",
        "do",
        "does",
        "for",
        "from",
        "how",
        "in",
        "is",
        "it",
        "me",
        "of",
        "on",
        "or",
        "tell",
        "that",
        "the",
        "their",
        "they",
        "this",
        "to",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "who",
        "whom",
        "why",
        "with",
    }
)
_TOKEN_RE = re.compile(r"[a-z0-9_]+")


@dataclass
class BFSQueryConfig:
    """Bounds and scoring settings controlling sparse subgraph activation."""

    max_depth: int = 2
    max_nodes: int = 15
    max_edges: int = 25
    max_seeds: int = 5
    min_edge_weight: float = 0.1
    min_activation: float = 0.05
    hop_decay: float = 0.6
    include_incoming: bool = True
    reinforce_on_query: bool = True


class BFSQueryEngine:
    """Activates seed concepts from a query and runs bounded weighted BFS."""

    def __init__(
        self, graph: KnowledgeGraph, config: BFSQueryConfig | None = None
    ) -> None:
        self.graph = graph
        self.config = config or BFSQueryConfig()

    def find_seed_nodes(self, query_text: str) -> list[tuple[str, float]]:
        """Identify and score starting concept nodes mentioned in query_text."""
        norm_query = normalize_concept(query_text)
        if not norm_query or not self.graph.nodes:
            return []

        query_tokens = [
            tok for tok in _TOKEN_RE.findall(norm_query) if tok not in _STOPWORDS
        ]
        query_token_set = set(query_tokens)

        scored: dict[str, float] = {}
        for node_id, node in self.graph.nodes.items():
            candidates = {node_id} | {normalize_concept(a) for a in node.aliases}
            best = 0.0
            for cand in candidates:
                if not cand:
                    continue
                if re.search(rf"(?<![a-z0-9_]){re.escape(cand)}(?![a-z0-9_])", norm_query):
                    # Prefer exact multi-word concept matches over short substrings
                    word_bonus = 0.05 * len(cand.split())
                    best = max(best, min(1.0, 0.9 + word_bonus))
                    continue

                if query_token_set:
                    cand_tokens = {
                        tok for tok in _TOKEN_RE.findall(cand) if tok not in _STOPWORDS
                    }
                    if cand_tokens:
                        overlap = len(query_token_set & cand_tokens)
                        if overlap > 0:
                            score = 0.7 * (overlap / len(cand_tokens))
                            best = max(best, score)

            if best > 0.0:
                scored[node_id] = best

        ranked = sorted(scored.items(), key=lambda item: (-item[1], item[0]))
        return ranked[: self.config.max_seeds]

    def query(
        self,
        query_text: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        reinforce: bool | None = None,
    ) -> QueryResult:
        """Activate seeds and traverse a sparse weighted subgraph via BFS."""
        depth_limit = self.config.max_depth if max_depth is None else max_depth
        node_limit = self.config.max_nodes if max_nodes is None else max_nodes
        edge_limit = self.config.max_edges if max_edges is None else max_edges
        do_reinforce = self.config.reinforce_on_query if reinforce is None else reinforce

        seeds = self.find_seed_nodes(query_text)
        if not seeds:
            return QueryResult(
                query=query_text,
                seed_nodes=[],
                activated_nodes={},
                edges=[],
                triples=[],
                paths=[],
                context="",
            )

        activated: dict[str, float] = {}
        seed_ids: list[str] = []
        queue: deque[tuple[str, int, float, list[tuple[str, str, str]]]] = deque()

        for node_id, score in seeds:
            if len(activated) >= node_limit:
                break
            activated[node_id] = score
            seed_ids.append(node_id)
            queue.append((node_id, 0, score, []))

        collected_edges: dict[tuple[str, str, str], KnowledgeEdge] = {}
        edge_scores: dict[tuple[str, str, str], float] = {}
        paths: list[list[tuple[str, str, str]]] = []
        expanded: set[str] = set()
        max_w = max(self.graph.config.max_weight, 1.0)

        while queue and len(collected_edges) < edge_limit:
            node_id, depth, activation, path = queue.popleft()
            if node_id in expanded:
                continue
            expanded.add(node_id)

            if depth >= depth_limit:
                continue

            incident = self.graph.neighbors(
                node_id,
                include_incoming=self.config.include_incoming,
                min_weight=self.config.min_edge_weight,
            )
            for edge in incident:
                if len(collected_edges) >= edge_limit:
                    break

                neighbor_id = edge.target if edge.source == node_id else edge.source
                norm_weight = min(1.0, edge.weight / max_w)
                # Blend normalized weight with a floor so initial unit-weight edges propagate
                propagation = 0.5 + 0.5 * norm_weight
                next_activation = activation * self.config.hop_decay * propagation

                if next_activation < self.config.min_activation:
                    continue

                is_new_node = neighbor_id not in activated
                if is_new_node and len(activated) >= node_limit:
                    continue

                if is_new_node or next_activation > activated[neighbor_id]:
                    activated[neighbor_id] = next_activation

                edge_score = max(activation, next_activation) * edge.weight
                if edge.key not in collected_edges:
                    collected_edges[edge.key] = edge
                    edge_scores[edge.key] = edge_score
                else:
                    edge_scores[edge.key] = max(edge_scores[edge.key], edge_score)

                next_path = [*path, edge.key]
                if len(next_path) <= depth_limit:
                    paths.append(next_path)

                if neighbor_id not in expanded and depth + 1 <= depth_limit:
                    queue.append((neighbor_id, depth + 1, next_activation, next_path))

        ordered_edges = sorted(
            collected_edges.values(),
            key=lambda e: (-edge_scores[e.key], -e.weight, e.source, e.relation, e.target),
        )

        if do_reinforce and self.graph.config.query_reinforce_delta > 0:
            for edge in ordered_edges:
                self.graph.reinforce_edge(
                    edge.key,
                    delta=self.graph.config.query_reinforce_delta,
                )
            for nid in activated:
                node = self.graph.nodes.get(nid)
                if node is not None:
                    node.access_count += 1

        triples = [self._edge_to_triple(edge) for edge in ordered_edges]
        context = self._format_context(ordered_edges, triples)

        return QueryResult(
            query=query_text,
            seed_nodes=seed_ids,
            activated_nodes=activated,
            edges=ordered_edges,
            triples=triples,
            paths=paths,
            context=context,
        )

    def _edge_to_triple(self, edge: KnowledgeEdge) -> Triple:
        src = self.graph.nodes[edge.source].label if edge.source in self.graph.nodes else edge.source
        tgt = self.graph.nodes[edge.target].label if edge.target in self.graph.nodes else edge.target
        return Triple(
            subject=src,
            relation=edge.relation,
            object=tgt,
            confidence=edge.confidence,
            source_text=edge.source_texts[0] if edge.source_texts else "",
        )

    @staticmethod
    def _format_context(edges: list[KnowledgeEdge], triples: list[Triple]) -> str:
        lines = [
            f"- {t.subject} --[{t.relation} (w={e.weight:.2f})]--> {t.object}"
            for e, t in zip(edges, triples)
        ]
        return "\n".join(lines)
