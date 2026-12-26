"""High-level JARVIS engine orchestrating ingestion, BFS retrieval, persistence, and LLM answering."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

from .extractor import ExtractionResult, TripleExtractor
from .graph import GraphConfig, KnowledgeGraph
from .llm import CallableLLMClient, LLMClient, auto_detect_llm_client
from .merging import (
    EntityMerger,
    JudgeCostEstimate,
    MergePipelineResult,
    PairScorer,
    build_node_source_sentence_lookup,
    estimate_judge_cost,
)
from .models import (
    ContradictionRecord,
    KnowledgeEdge,
    MergeProposal,
    MergeRecord,
    QueryFact,
    QueryResult,
    Triple,
)
from .query import BFSQueryConfig, BFSQueryEngine
from .reasoning import (
    DerivedFact,
    FactExplanation,
    ReasoningConfig,
    ReasoningEngine,
    ReasoningRunResult,
)
from .storage import SQLiteStorage, SaveStats

_ANSWER_SYSTEM_PROMPT = (
    "You are JARVIS, an assistant grounded in a persistent knowledge graph. "
    "Answer the user's question concisely using the supplied knowledge-graph facts. "
    "If the facts do not cover the question, say so plainly."
)


@dataclass
class IngestResult:
    """Summary of ingesting text into the JARVIS knowledge graph."""

    raw_text: str
    processed_text: str
    extraction: ExtractionResult
    edges: list[KnowledgeEdge] = field(default_factory=list)
    contradictions: list[ContradictionRecord] = field(default_factory=list)


@dataclass
class AnswerResult:
    """Grounded answer produced alongside retrieved sparse subgraph context."""

    question: str
    answer: str
    query_result: QueryResult
    used_llm: bool = False


class Jarvis:
    """Persistent knowledge graph assistant running alongside an LLM."""

    def __init__(
        self,
        llm_client: LLMClient | Callable[..., str] | None = None,
        graph_config: GraphConfig | None = None,
        query_config: BFSQueryConfig | None = None,
        preprocessor: Callable[[str], str] | None = None,
        auto_detect_llm: bool = False,
        db_path: str | Path | None = None,
        save_batch_size: int | None = 10,
        entity_merger: EntityMerger | None = None,
        auto_merge: bool = False,
        strict_llm: bool = False,
        llm_timeout: float | None = None,
        dotenv_path: str | Path | None = ".env",
        reasoning_config: ReasoningConfig | None = None,
        auto_reason: bool = True,
    ) -> None:
        if llm_client is None and auto_detect_llm:
            llm_client = auto_detect_llm_client(
                dotenv_path=dotenv_path, timeout=llm_timeout
            )
        elif llm_client is not None and not isinstance(llm_client, LLMClient):
            llm_client = CallableLLMClient(llm_client)

        self.llm_client: LLMClient | None = llm_client
        self.save_batch_size = save_batch_size
        self.entity_merger = entity_merger
        self.auto_merge = bool(auto_merge)
        self.strict_llm = bool(strict_llm)
        self.storage: SQLiteStorage | None = (
            SQLiteStorage(db_path) if db_path is not None else None
        )
        self._closed = False

        if self.storage is not None:
            is_existing_file = (
                str(db_path) != ":memory:"
                and Path(db_path).exists()
                and Path(db_path).stat().st_size > 0
            )
            if is_existing_file:
                self.graph = self.storage.load()
            else:
                self.graph = KnowledgeGraph(config=graph_config)
        else:
            self.graph = KnowledgeGraph(config=graph_config)

        self.extractor = TripleExtractor(
            llm_client=self.llm_client, strict=self.strict_llm
        )
        self.auto_reason = bool(auto_reason)
        self.reasoning_engine = ReasoningEngine(self.graph, config=reasoning_config)
        self._last_reasoned_seq: int = (
            self.graph._mutation_seq
            if (self.graph.derived_facts or not self.graph.edges)
            else -1
        )
        self.query_engine = BFSQueryEngine(self.graph, config=query_config)
        self.preprocessor = preprocessor

    def __enter__(self) -> Jarvis:
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _maybe_flush(self) -> SaveStats | None:
        if (
            self.storage is not None
            and not self._closed
            and self.save_batch_size is not None
            and self.save_batch_size > 0
            and self.graph.dirty_count >= self.save_batch_size
        ):
            return self.flush()
        return None

    def flush(self, incremental: bool = True) -> SaveStats | None:
        """Persist pending dirty changes to SQLite storage if configured."""
        if self.storage is None or self._closed:
            return None
        # Never pass llm_client credentials/config into storage metadata
        return self.storage.save(self.graph, incremental=incremental)

    def save(self, incremental: bool = True) -> SaveStats | None:
        """Alias for flush()."""
        return self.flush(incremental=incremental)

    def close(self) -> SaveStats | None:
        """Flush any dirty changes and close the underlying SQLite connection."""
        if self.storage is None or self._closed:
            return None
        stats: SaveStats | None = None
        try:
            if self.graph.is_dirty or self.graph._sync_origin is None:
                stats = self.storage.save(self.graph, incremental=True)
        finally:
            self.storage.close()
            self._closed = True
        return stats

    def ingest(self, text: str) -> IngestResult:
        """Optionally preprocess text, extract triples, and update the graph."""
        processed = self.preprocessor(text) if self.preprocessor is not None else text
        extraction = self.extractor.extract_with_metadata(processed)
        edges, contradictions = self.graph.add_triples(extraction.triples)
        if self.auto_merge and self.entity_merger is not None:
            proposals = self.entity_merger.propose_merges(self.graph)
            self.entity_merger.apply_merges(self.graph, proposals)
        self._maybe_flush()
        return IngestResult(
            raw_text=text,
            processed_text=processed,
            extraction=extraction,
            edges=edges,
            contradictions=contradictions,
        )

    def ingest_triples(
        self, triples: list[Triple]
    ) -> tuple[list[KnowledgeEdge], list[ContradictionRecord]]:
        """Insert pre-built Triple objects directly into the knowledge graph."""
        res = self.graph.add_triples(triples)
        if self.auto_merge and self.entity_merger is not None:
            proposals = self.entity_merger.propose_merges(self.graph)
            self.entity_merger.apply_merges(self.graph, proposals)
        self._maybe_flush()
        return res

    def _resolve_merger(
        self,
        *,
        scorer: PairScorer | Callable[[str, str], float] | None = None,
        threshold: float | None = None,
    ) -> EntityMerger:
        if scorer is not None:
            eff_threshold = 0.85 if threshold is None else threshold
            return EntityMerger(scorer, threshold=eff_threshold)
        if self.entity_merger is not None:
            return self.entity_merger
        raise ValueError("Provide an entity_merger on Jarvis or pass a scorer")

    def filter_merge_candidates(
        self,
        *,
        scorer: PairScorer | Callable[[str, str], float] | None = None,
        threshold: float | None = None,
        verifier_threshold: float | None = None,
        candidate_pairs: Iterable[tuple[str, str]] | None = None,
        drop_self_loops: bool = True,
    ) -> tuple[int, int, list[MergeProposal]]:
        """Dry-run local stage-1/stage-2 candidate filter with zero cloud LLM calls."""
        merger = self._resolve_merger(scorer=scorer, threshold=threshold)
        return merger.filter_candidates_with_stats(
            self.graph,
            threshold=threshold,
            verifier_threshold=verifier_threshold,
            candidate_pairs=candidate_pairs,
            drop_self_loops=drop_self_loops,
        )

    def estimate_merge_judge_cost(
        self,
        candidates: Sequence[MergeProposal],
        *,
        total_node_pairs: int = 0,
        stage1_survivors: int | None = None,
        source_sentence_lookup: dict[str, str] | None = None,
        corpus_dir: str | Path | None = None,
        batch_size: int | None = None,
    ) -> JudgeCostEstimate:
        """Compute exact candidate/prompt cost estimate before making any judge API call."""
        lookup = (
            source_sentence_lookup
            if source_sentence_lookup is not None
            else build_node_source_sentence_lookup(self.graph, corpus_dir=corpus_dir)
        )
        eff_batch = (
            self.entity_merger.judge.batch_size
            if batch_size is None and self.entity_merger and self.entity_merger.judge
            else (batch_size or 10)
        )
        return estimate_judge_cost(
            candidates,
            lookup,
            total_node_pairs=total_node_pairs,
            stage1_survivors=stage1_survivors,
            batch_size=eff_batch,
        )

    def propose_merges_detailed(
        self,
        *,
        scorer: PairScorer | Callable[[str, str], float] | None = None,
        threshold: float | None = None,
        verifier_threshold: float | None = None,
        candidate_pairs: Iterable[tuple[str, str]] | None = None,
        drop_self_loops: bool = True,
        source_sentence_lookup: dict[str, str] | None = None,
        corpus_dir: str | Path | None = None,
        use_judge: bool = True,
        judge_cache_path: str | Path | None = None,
        judge_progress_fn: Callable[[str], None] | None = None,
        max_batches: int | None = None,
        max_spend_inr: float | None = None,
        balance_fn: Callable[[], dict[str, Any]] | None = None,
    ) -> MergePipelineResult:
        """Dry-run multi-stage entity merge proposals without modifying the graph."""
        merger = self._resolve_merger(scorer=scorer, threshold=threshold)
        return merger.propose_merges_detailed(
            self.graph,
            threshold=threshold,
            verifier_threshold=verifier_threshold,
            candidate_pairs=candidate_pairs,
            drop_self_loops=drop_self_loops,
            source_sentence_lookup=source_sentence_lookup,
            corpus_dir=corpus_dir,
            use_judge=use_judge,
            judge_cache_path=judge_cache_path,
            judge_progress_fn=judge_progress_fn,
            max_batches=max_batches,
            max_spend_inr=max_spend_inr,
            balance_fn=balance_fn,
        )

    def propose_merges(
        self,
        *,
        scorer: PairScorer | Callable[[str, str], float] | None = None,
        threshold: float | None = None,
        verifier_threshold: float | None = None,
        candidate_pairs: Iterable[tuple[str, str]] | None = None,
        drop_self_loops: bool = True,
        source_sentence_lookup: dict[str, str] | None = None,
        corpus_dir: str | Path | None = None,
        use_judge: bool = True,
        judge_cache_path: str | Path | None = None,
        judge_progress_fn: Callable[[str], None] | None = None,
    ) -> list[MergeProposal]:
        """Dry-run entity merge proposals with similarity scores without modifying the graph."""
        merger = self._resolve_merger(scorer=scorer, threshold=threshold)
        return merger.propose_merges(
            self.graph,
            threshold=threshold,
            verifier_threshold=verifier_threshold,
            candidate_pairs=candidate_pairs,
            drop_self_loops=drop_self_loops,
            source_sentence_lookup=source_sentence_lookup,
            corpus_dir=corpus_dir,
            use_judge=use_judge,
            judge_cache_path=judge_cache_path,
            judge_progress_fn=judge_progress_fn,
        )

    def apply_approved_merges(
        self,
        proposals: Sequence[MergeProposal],
        *,
        drop_self_loops: bool = True,
    ) -> list[MergeRecord]:
        """Apply only caller-approved MergeProposals reversibly via merge_nodes."""
        applied: list[MergeRecord] = []
        for prop in proposals:
            if prop.source_id not in self.graph.nodes or prop.target_id not in self.graph.nodes:
                continue
            if prop.source_id == prop.target_id:
                continue
            reason = (
                f"design_b_judge: {prop.judge_reason}"
                if prop.judge_reason
                else "entity_merger"
            )
            rec = self.graph.merge_nodes(
                prop.source_id,
                prop.target_id,
                score=prop.score,
                reason=reason,
                drop_self_loops=drop_self_loops,
            )
            applied.append(rec)
        if applied:
            self._maybe_flush()
        return applied

    def merge_nodes(
        self,
        source: str,
        target: str,
        *,
        score: float | None = None,
        reason: str = "manual",
        drop_self_loops: bool = True,
    ) -> MergeRecord:
        """Merge source node into target node with full reversibility."""
        rec = self.graph.merge_nodes(
            source,
            target,
            score=score,
            reason=reason,
            drop_self_loops=drop_self_loops,
        )
        self._maybe_flush()
        return rec

    def unmerge(self, merge_id: str | None = None) -> MergeRecord:
        """Revert a previously logged node merge."""
        rec = self.graph.unmerge(merge_id)
        self._maybe_flush()
        return rec

    def _sync_reasoning(self) -> None:
        if (
            self.auto_reason
            and self.reasoning_engine.config.enabled
            and self._last_reasoned_seq != self.graph._mutation_seq
        ):
            self.reasoning_engine.run()
            self._last_reasoned_seq = self.graph._mutation_seq

    def reason(
        self, config: ReasoningConfig | None = None
    ) -> ReasoningRunResult:
        """Run symbolic forward chaining over stored graph facts."""
        res = self.reasoning_engine.run(config=config)
        self._last_reasoned_seq = self.graph._mutation_seq
        self._maybe_flush()
        return res

    def explain(
        self,
        fact: DerivedFact | KnowledgeEdge | Triple | tuple[str, str, str],
        *,
        corpus_dir: str | Path | None = None,
    ) -> FactExplanation:
        """Return derivation chain down to stored facts and source sentences."""
        self._sync_reasoning()
        return self.reasoning_engine.explain(fact, corpus_dir=corpus_dir)

    def query(
        self,
        question: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        reinforce: bool | None = None,
        use_reasoning: bool | None = None,
        bfs_mode: str | None = None,
        use_semantic_seeds: bool | None = None,
        semantic_fact_ranking: bool | None = None,
        include_source_sentences: bool | None = None,
    ) -> QueryResult:
        """Activate and traverse the sparse subgraph relevant to question."""
        do_reasoning = (
            self.query_engine.config.use_reasoning
            if use_reasoning is None
            else bool(use_reasoning)
        ) and self.reasoning_engine.config.enabled
        if do_reasoning:
            self._sync_reasoning()
        res = self.query_engine.query(
            question,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_edges=max_edges,
            reinforce=reinforce,
            use_reasoning=use_reasoning,
            bfs_mode=bfs_mode,
            use_semantic_seeds=use_semantic_seeds,
            semantic_fact_ranking=semantic_fact_ranking,
            include_source_sentences=include_source_sentences,
        )
        self._maybe_flush()
        return res

    def ask(
        self,
        question: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        use_reasoning: bool | None = None,
        bfs_mode: str | None = None,
        use_semantic_seeds: bool | None = None,
        semantic_fact_ranking: bool | None = None,
        include_source_sentences: bool | None = None,
    ) -> AnswerResult:
        """Retrieve sparse subgraph context and synthesize an answer via LLM or fallback."""
        result = self.query(
            question,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_edges=max_edges,
            use_reasoning=use_reasoning,
            bfs_mode=bfs_mode,
            use_semantic_seeds=use_semantic_seeds,
            semantic_fact_ranking=semantic_fact_ranking,
            include_source_sentences=include_source_sentences,
        )

        if self.llm_client is not None and result.context:
            prompt = (
                f"Knowledge graph facts:\n{result.context}\n\n"
                f"Question: {question}"
            )
            try:
                answer_text = self.llm_client.complete(
                    prompt, system_prompt=_ANSWER_SYSTEM_PROMPT
                ).strip()
                if answer_text:
                    return AnswerResult(
                        question=question,
                        answer=answer_text,
                        query_result=result,
                        used_llm=True,
                    )
            except Exception:  # noqa: BLE001 - fall back to grounded graph summary
                pass

        if not result.triples:
            fallback = "I do not have relevant knowledge graph facts for that question yet."
        else:
            facts = "; ".join(
                f"{t.subject} {t.relation.replace('_', ' ')} {t.object}"
                for t in result.triples
            )
            fallback = f"Based on the knowledge graph: {facts}."

        return AnswerResult(
            question=question,
            answer=fallback,
            query_result=result,
            used_llm=False,
        )

    def decay(
        self,
        steps: float = 1.0,
        rate: float | None = None,
        now: float | datetime | None = None,
    ) -> int:
        """Apply weight decay to all edges."""
        count = self.graph.decay(steps=steps, rate=rate, now=now)
        self._maybe_flush()
        return count

    def decay_elapsed(
        self,
        now: float | datetime | None = None,
        step_seconds: float = 86400.0,
        rate: float | None = None,
    ) -> int:
        """Decay edges based on elapsed UTC seconds since their last update."""
        count = self.graph.decay_elapsed(now=now, step_seconds=step_seconds, rate=rate)
        self._maybe_flush()
        return count

    def prune(
        self, min_weight: float | None = None, prune_orphans: bool = True
    ) -> tuple[int, int]:
        """Prune weak edges and optional orphan nodes."""
        res = self.graph.prune(min_weight=min_weight, prune_orphans=prune_orphans)
        self._maybe_flush()
        return res

    def decay_and_prune(
        self,
        steps: float = 1.0,
        rate: float | None = None,
        min_weight: float | None = None,
        prune_orphans: bool = True,
        now: float | datetime | None = None,
    ) -> tuple[int, int]:
        """Decay edge weights then prune edges below threshold."""
        res = self.graph.decay_and_prune(
            steps=steps,
            rate=rate,
            min_weight=min_weight,
            prune_orphans=prune_orphans,
            now=now,
        )
        self._maybe_flush()
        return res

    def stats(self) -> dict[str, Any]:
        """Return knowledge graph summary statistics."""
        return self.graph.stats()

    def extraction_stats(self) -> dict[str, int]:
        """Return LLM call, success, and fallback counts from the extractor."""
        return self.extractor.stats()
