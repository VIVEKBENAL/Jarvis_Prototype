"""Breadth-first sparse subgraph query engine for JARVIS."""

from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass

from .graph import KnowledgeGraph
from .models import (
    KnowledgeEdge,
    QueryFact,
    QueryResult,
    Triple,
    normalize_concept,
    normalize_relation,
)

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
_HUB_TOKEN_RE = re.compile(r"[a-z0-9][a-z0-9+#\-/.]*")
VALID_BFS_MODES: frozenset[str] = frozenset({"stock_bfs", "hub_balanced", "semantic"})

_HUB_SEED_STOPWORDS: frozenset[str] = frozenset(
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
        "called",
        "can",
        "certain",
        "common",
        "could",
        "did",
        "different",
        "do",
        "does",
        "during",
        "each",
        "first",
        "five",
        "for",
        "form",
        "four",
        "from",
        "had",
        "has",
        "have",
        "in",
        "into",
        "is",
        "it",
        "its",
        "kind",
        "known",
        "made",
        "main",
        "many",
        "more",
        "most",
        "not",
        "of",
        "often",
        "on",
        "one",
        "only",
        "or",
        "other",
        "part",
        "primary",
        "second",
        "six",
        "some",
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
        "three",
        "to",
        "two",
        "type",
        "types",
        "typically",
        "under",
        "used",
        "using",
        "usually",
        "various",
        "was",
        "way",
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


def _normalize_for_hub(text: str) -> str:
    lowered = text.lower().replace("–", "-").replace("—", "-")
    return " ".join(_HUB_TOKEN_RE.findall(lowered))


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
    use_reasoning: bool = True
    bfs_mode: str = "stock_bfs"
    use_semantic_seeds: bool | None = None
    semantic_fact_ranking: bool | None = None
    include_source_sentences: bool | None = None
    semantic_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    semantic_seed_weight: float = 0.50
    semantic_min_seed_sim: float = 0.35
    distance_penalty: float = 0.04
    corpus_dir: str | None = None
    embedding_cache_dir: str | None = None

    def __post_init__(self) -> None:
        if self.bfs_mode not in VALID_BFS_MODES:
            raise ValueError(
                f"Invalid bfs_mode {self.bfs_mode!r}; expected one of {sorted(VALID_BFS_MODES)}"
            )
        default_sem = self.bfs_mode == "semantic"
        if self.use_semantic_seeds is None:
            self.use_semantic_seeds = default_sem
        if self.semantic_fact_ranking is None:
            self.semantic_fact_ranking = default_sem
        if self.include_source_sentences is None:
            self.include_source_sentences = default_sem


class BFSQueryEngine:
    """Activates seed concepts from a query and runs bounded weighted BFS."""

    def __init__(
        self,
        graph: KnowledgeGraph,
        config: BFSQueryConfig | None = None,
        *,
        embedder: object | None = None,
    ) -> None:
        self.graph = graph
        self.config = config or BFSQueryConfig()
        self._embedder = embedder
        self._semantic_indexes: dict[tuple[str, str | None, int, int], object] = {}
        self._balanced_adj_cache: dict[
            tuple[bool, int, float, bool, int, int],
            tuple[dict[str, int], dict[str, list[tuple[str, QueryFact, float]]]],
        ] = {}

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

    def _get_semantic_index(self):
        from .semantic import LocalSentenceEmbedder, SemanticGraphIndex

        emb = self._embedder
        if emb is None:
            emb = LocalSentenceEmbedder(self.config.semantic_model)
            self._embedder = emb
        model_id = getattr(emb, "model_name", self.config.semantic_model)
        key = (
            model_id,
            self.config.embedding_cache_dir,
            len(self.graph.edges),
            len(self.graph.derived_facts),
        )
        cached = self._semantic_indexes.get(key)
        if cached is None:
            cached = SemanticGraphIndex(
                self.graph,
                emb,
                cache_dir=self.config.embedding_cache_dir,
            )
            self._semantic_indexes[key] = cached
        return cached

    def query(
        self,
        query_text: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        reinforce: bool | None = None,
        use_reasoning: bool | None = None,
        bfs_mode: str | None = None,
        use_semantic_seeds: bool | None = None,
        semantic_fact_ranking: bool | None = None,
        include_source_sentences: bool | None = None,
        semantic_seed_weight: float | None = None,
        semantic_min_seed_sim: float | None = None,
        distance_penalty: float | None = None,
    ) -> QueryResult:
        """Activate seeds and traverse a sparse weighted subgraph via BFS."""
        mode = self.config.bfs_mode if bfs_mode is None else bfs_mode
        if mode not in VALID_BFS_MODES:
            raise ValueError(
                f"Invalid bfs_mode {mode!r}; expected one of {sorted(VALID_BFS_MODES)}"
            )
        depth_limit = self.config.max_depth if max_depth is None else max_depth
        node_limit = self.config.max_nodes if max_nodes is None else max_nodes
        edge_limit = self.config.max_edges if max_edges is None else max_edges
        do_reinforce = self.config.reinforce_on_query if reinforce is None else reinforce
        cfg_reasoning_enabled = (
            self.graph.reasoning_config.enabled
            if self.graph.reasoning_config is not None
            else True
        )
        do_reasoning = (
            (self.config.use_reasoning if use_reasoning is None else bool(use_reasoning))
            and cfg_reasoning_enabled
        )

        # If caller switched bfs_mode="semantic" dynamically at query time without
        # configuring individual switches, default any unspecified switches ON.
        mode_default = mode == "semantic" if bfs_mode is not None else None
        do_sem_seeds = (
            (bool(self.config.use_semantic_seeds) if mode_default is None else mode_default)
            if use_semantic_seeds is None
            else bool(use_semantic_seeds)
        )
        do_sem_ranking = (
            (bool(self.config.semantic_fact_ranking) if mode_default is None else mode_default)
            if semantic_fact_ranking is None
            else bool(semantic_fact_ranking)
        )
        do_source_sents = (
            (bool(self.config.include_source_sentences) if mode_default is None else mode_default)
            if include_source_sentences is None
            else bool(include_source_sentences)
        )

        if mode in {"hub_balanced", "semantic"} or do_sem_seeds or do_sem_ranking or do_source_sents:
            return self._query_hub_balanced(
                query_text,
                depth_limit=depth_limit,
                node_limit=node_limit,
                edge_limit=edge_limit,
                do_reinforce=do_reinforce,
                do_reasoning=do_reasoning,
                do_sem_seeds=do_sem_seeds,
                do_sem_ranking=do_sem_ranking,
                do_source_sents=do_source_sents,
                seed_weight=self.config.semantic_seed_weight if semantic_seed_weight is None else semantic_seed_weight,
                min_seed_sim=self.config.semantic_min_seed_sim if semantic_min_seed_sim is None else semantic_min_seed_sim,
                dist_penalty=self.config.distance_penalty if distance_penalty is None else distance_penalty,
            )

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
                derived_facts=[],
                facts=[],
                reasoning_used=do_reasoning,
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
                self.graph.record_node_access(nid)

        stored_facts = [
            QueryFact(
                triple=self._edge_to_triple(edge),
                status="stored",
                confidence=edge.confidence,
                weight=edge.weight,
                rule=None,
                depth=0,
                key=edge.key,
            )
            for edge in ordered_edges
        ]

        matched_derived: list = []
        derived_query_facts: list[QueryFact] = []
        if do_reasoning and self.graph.derived_facts:
            seed_set = set(seed_ids)
            active_set = set(activated)
            candidates = []
            for df in self.graph.derived_facts.values():
                if df.key in self.graph.edges:
                    continue
                if df.subject in active_set or (
                    self.config.include_incoming and df.object in active_set
                ):
                    candidates.append(df)
            candidates.sort(
                key=lambda d: (
                    0 if d.subject in seed_set else (1 if d.object in seed_set else 2),
                    d.depth,
                    -d.confidence,
                    d.subject,
                    d.relation,
                    d.object,
                )
            )
            matched_derived = candidates[:edge_limit]
            for df in matched_derived:
                src_lbl = (
                    self.graph.nodes[df.subject].label
                    if df.subject in self.graph.nodes
                    else df.subject
                )
                obj_lbl = (
                    self.graph.nodes[df.object].label
                    if df.object in self.graph.nodes
                    else df.object
                )
                derived_query_facts.append(
                    QueryFact(
                        triple=df.to_triple(subject_label=src_lbl, object_label=obj_lbl),
                        status="derived",
                        confidence=df.confidence,
                        weight=None,
                        rule=df.rule,
                        depth=df.depth,
                        key=df.key,
                    )
                )

        all_facts = [*stored_facts, *derived_query_facts]
        triples = [fact.triple for fact in all_facts]
        context = self._format_context(all_facts)

        return QueryResult(
            query=query_text,
            seed_nodes=seed_ids,
            activated_nodes=activated,
            edges=ordered_edges,
            triples=triples,
            paths=paths,
            context=context,
            derived_facts=matched_derived,
            facts=all_facts,
            reasoning_used=do_reasoning,
        )

    def _build_balanced_index(
        self, *, include_derived: bool, max_depth: int
    ) -> tuple[dict[str, int], dict[str, list[tuple[str, QueryFact, float]]]]:
        cache_key = (
            include_derived,
            max_depth,
            self.config.min_edge_weight,
            self.config.include_incoming,
            len(self.graph.edges),
            len(self.graph.derived_facts),
        )
        cached = self._balanced_adj_cache.get(cache_key)
        if cached is not None:
            return cached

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
                triple=Triple(
                    subj,
                    edge.relation,
                    obj,
                    edge.confidence,
                    source_text=edge.source_texts[0] if edge.source_texts else "",
                    negated=negated,
                ),
                status="stored",
                confidence=edge.confidence,
                weight=edge.weight,
                depth=0,
                key=edge.key,
            )
            adj.setdefault(edge.source, []).append((edge.target, qf, edge.weight))
            if self.config.include_incoming:
                adj.setdefault(edge.target, []).append((edge.source, qf, edge.weight))
            degrees[edge.source] = degrees.get(edge.source, 0) + 1
            degrees[edge.target] = degrees.get(edge.target, 0) + 1

        if include_derived:
            for df in self.graph.derived_facts.values():
                if df.depth > max_depth:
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
                if self.config.include_incoming:
                    adj.setdefault(df.object, []).append((df.subject, qf, df.confidence))
                degrees[df.subject] = degrees.get(df.subject, 0) + 1
                degrees[df.object] = degrees.get(df.object, 0) + 1

        self._balanced_adj_cache[cache_key] = (degrees, adj)
        return degrees, adj

    def _query_hub_balanced(
        self,
        query_text: str,
        *,
        depth_limit: int,
        node_limit: int,
        edge_limit: int,
        do_reinforce: bool,
        do_reasoning: bool,
        do_sem_seeds: bool = False,
        do_sem_ranking: bool = False,
        do_source_sents: bool = False,
        seed_weight: float = 0.50,
        min_seed_sim: float = 0.35,
        dist_penalty: float = 0.04,
    ) -> QueryResult:
        degrees, adj = self._build_balanced_index(
            include_derived=do_reasoning,
            max_depth=depth_limit,
        )
        q_norm = _normalize_for_hub(query_text)
        raw_upper_tokens = {
            tok.strip(".,;:!?()[]\"'") for tok in query_text.split() if tok.isupper()
        }
        q_tokens: set[str] = set()
        for tok in q_norm.split():
            q_tokens |= _stem_variants(tok)

        lex_map: dict[str, float] = {}
        for nid, node in self.graph.nodes.items():
            if nid not in adj and not self.graph.edges:
                continue
            forms = [node.label, *sorted(node.aliases)]
            best_form_score = 0.0
            for form in forms:
                fnorm = _normalize_for_hub(form)
                fwords = fnorm.split()
                if not fwords:
                    continue
                if len(fwords) == 1:
                    w = fwords[0]
                    if w in _HUB_SEED_STOPWORDS:
                        # Allow logical OR / AND / NOT gates only when written uppercase in the question.
                        if form.strip().upper() not in raw_upper_tokens:
                            continue
                    if _stem_variants(w) & q_tokens:
                        best_form_score = max(best_form_score, 1.5 if len(w) >= 3 else 1.2)
                else:
                    exact_phrase = f" {fnorm} " in f" {q_norm} "
                    content_fwords = [w for w in fwords if w not in _HUB_SEED_STOPWORDS]
                    if not content_fwords:
                        continue
                    hits = sum(1 for w in content_fwords if (_stem_variants(w) & q_tokens))
                    if exact_phrase:
                        best_form_score = max(best_form_score, 3.0 + 0.9 * len(fwords))
                    elif hits == len(content_fwords):
                        best_form_score = max(best_form_score, 1.8 * len(content_fwords))
                    elif len(content_fwords) >= 2 and hits >= max(
                        2, math.ceil(0.65 * len(content_fwords))
                    ):
                        best_form_score = max(best_form_score, 0.85 * hits)

            if best_form_score > 0.0:
                deg = degrees.get(nid, 1)
                lex_map[nid] = best_form_score / math.log2(2.5 + deg)

        sem_idx = self._get_semantic_index() if (do_sem_seeds or do_sem_ranking) else None
        if do_sem_seeds and sem_idx is not None:
            sem_map = sem_idx.score_nodes(query_text)
            max_lex = max(lex_map.values(), default=0.0) or 1.0
            cand_nids = set(lex_map) | {
                nid
                for nid, sim in sem_map.items()
                if sim >= min_seed_sim and (nid in adj or not self.graph.edges)
            }
            seed_scores = []
            w_sem = max(0.0, min(1.0, float(seed_weight)))
            for nid in cand_nids:
                lex_norm = lex_map.get(nid, 0.0) / max_lex
                sem_val = max(0.0, float(sem_map.get(nid, 0.0)))
                combined = (1.0 - w_sem) * lex_norm + w_sem * sem_val
                if combined > 0.0:
                    seed_scores.append((combined, nid))
        else:
            seed_scores = [(sc, nid) for nid, sc in lex_map.items()]

        seed_scores.sort(key=lambda item: (-item[0], item[1]))
        top_seeds = seed_scores[: self.config.max_seeds]
        if not top_seeds:
            return QueryResult(
                query=query_text,
                seed_nodes=[],
                activated_nodes={},
                edges=[],
                triples=[],
                paths=[],
                context="",
                derived_facts=[],
                facts=[],
                reasoning_used=False,
            )

        max_s = top_seeds[0][0] or 1.0
        activated: dict[str, float] = {nid: sc / max_s for sc, nid in top_seeds}
        seed_ids = [nid for _, nid in top_seeds]

        dq: deque[tuple[str, int]] = deque((nid, 0) for nid in seed_ids)
        collected: dict[tuple[str, str, str, str], tuple[float, QueryFact, int]] = {}
        node_budget = max(node_limit * 2, 60)

        while dq and len(activated) < node_budget:
            u, depth = dq.popleft()
            if depth >= depth_limit:
                continue
            act_u = activated[u]
            deg_u = degrees.get(u, 1)
            neighbors = adj.get(u, [])
            hub_damping = 1.0 / math.sqrt(max(1.0, deg_u * 0.25))
            hop_dist = depth + 1
            for v, qf, strength in neighbors:
                deg_v = degrees.get(v, 1)
                next_act = act_u * strength * self.config.hop_decay * hub_damping
                if next_act < self.config.min_activation:
                    continue
                fact_key = (qf.status, *(qf.key or qf.triple.key()))
                edge_rank = (
                    (act_u + 0.5 * next_act)
                    * strength
                    / math.log2(2.5 + min(deg_u, deg_v))
                )
                if qf.status == "derived":
                    edge_rank *= 0.92
                prev = collected.get(fact_key)
                if prev is None:
                    collected[fact_key] = (edge_rank, qf, hop_dist)
                else:
                    best_rank = max(prev[0], edge_rank)
                    best_dist = min(prev[2], hop_dist)
                    collected[fact_key] = (best_rank, qf, best_dist)
                if v not in activated:
                    if len(activated) < node_budget:
                        activated[v] = next_act
                        dq.append((v, depth + 1))
                elif next_act > activated[v]:
                    activated[v] = next_act

        if do_sem_ranking and sem_idx is not None and collected:
            from .semantic import format_fact_for_embedding

            fact_items = [
                (
                    fkey,
                    format_fact_for_embedding(qf.triple.subject, qf.triple.relation, qf.triple.object),
                )
                for fkey, (_, qf, _) in collected.items()
            ]
            fact_sims = sem_idx.score_facts(query_text, fact_items)
            if dist_penalty == 0.0:
                ranked_items = sorted(
                    collected.items(),
                    key=lambda kv: (
                        -fact_sims.get(kv[0], 0.0),
                        kv[1][2],
                        -kv[1][0],
                    ),
                )
            else:
                ranked_items = sorted(
                    collected.items(),
                    key=lambda kv: (
                        -(fact_sims.get(kv[0], 0.0) - dist_penalty * max(0, kv[1][2] - 1)),
                        kv[1][2],
                        -kv[1][0],
                    ),
                )
            ranked_facts = [item[1][1] for item in ranked_items[:edge_limit]]
        else:
            ranked_facts = [
                item[1]
                for item in sorted(collected.values(), key=lambda item: -item[0])[:edge_limit]
            ]

        if do_source_sents and ranked_facts:
            from .sources import load_corpus_chunk_sentences, resolve_fact_source_sentence

            chunk_sents = (
                load_corpus_chunk_sentences(self.config.corpus_dir)
                if self.config.corpus_dir is not None
                else None
            )
            enriched: list[QueryFact] = []
            for qf in ranked_facts:
                resolved_sent = ""
                if qf.key is not None:
                    resolved_sent = resolve_fact_source_sentence(
                        self.graph,
                        qf.key,
                        is_derived=(qf.status == "derived"),
                        chunk_sents=chunk_sents,
                    )
                if not resolved_sent and qf.triple.source_text and "::chunk_" not in qf.triple.source_text:
                    resolved_sent = qf.triple.source_text
                t = qf.triple
                enriched.append(
                    QueryFact(
                        triple=Triple(
                            subject=t.subject,
                            relation=t.relation,
                            object=t.object,
                            confidence=t.confidence,
                            source_text=resolved_sent,
                            negated=t.negated,
                            chunk_id=t.chunk_id,
                        ),
                        status=qf.status,
                        confidence=qf.confidence,
                        weight=qf.weight,
                        rule=qf.rule,
                        depth=qf.depth,
                        key=qf.key,
                    )
                )
            ranked_facts = enriched

        ordered_edges: list[KnowledgeEdge] = []
        matched_derived = []
        for qf in ranked_facts:
            if qf.status == "stored" and qf.key in self.graph.edges:
                ordered_edges.append(self.graph.edges[qf.key])
            elif qf.status == "derived" and qf.key in self.graph.derived_facts:
                matched_derived.append(self.graph.derived_facts[qf.key])

        if do_reinforce and self.graph.config.query_reinforce_delta > 0:
            for edge in ordered_edges:
                self.graph.reinforce_edge(
                    edge.key,
                    delta=self.graph.config.query_reinforce_delta,
                )
            for nid in activated:
                self.graph.record_node_access(nid)
            self._balanced_adj_cache.clear()

        triples = [qf.triple for qf in ranked_facts]
        context = self._format_context(
            ranked_facts, include_source_sentences=do_source_sents
        )
        return QueryResult(
            query=query_text,
            seed_nodes=seed_ids,
            activated_nodes=activated,
            edges=ordered_edges,
            triples=triples,
            paths=[],
            context=context,
            derived_facts=matched_derived,
            facts=ranked_facts,
            reasoning_used=bool(do_reasoning and matched_derived),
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
            negated=bool(edge.metadata.get("negated", False)),
        )

    @staticmethod
    def _format_context(
        facts: list[QueryFact],
        *,
        include_source_sentences: bool = False,
    ) -> str:
        lines: list[str] = []
        seen_sentences: set[str] = set()
        for fact in facts:
            t = fact.triple
            prefix = "[NOT] " if t.negated else ""
            rel = normalize_relation(t.relation)
            if fact.status == "stored":
                w = 0.0 if fact.weight is None else fact.weight
                base = f"- {prefix}{t.subject} --[{rel} (w={w:.2f}, stored)]--> {t.object}"
            else:
                rule = fact.rule or "inferred"
                base = (
                    f"- {prefix}{t.subject} --[{rel} (derived: {rule}, d={fact.depth}, "
                    f"conf={fact.confidence:.2f})]--> {t.object}"
                )
            if include_source_sentences and t.source_text and t.source_text not in seen_sentences:
                seen_sentences.add(t.source_text)
                lines.append(f"{base} | Source: {t.source_text}")
            else:
                lines.append(base)
        return "\n".join(lines)
