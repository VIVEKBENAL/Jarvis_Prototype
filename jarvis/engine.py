"""High-level JARVIS engine orchestrating ingestion, BFS retrieval, and LLM answering."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .extractor import ExtractionResult, TripleExtractor
from .graph import GraphConfig, KnowledgeGraph
from .llm import CallableLLMClient, LLMClient, auto_detect_llm_client
from .models import ContradictionRecord, KnowledgeEdge, QueryResult, Triple
from .query import BFSQueryConfig, BFSQueryEngine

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
    """Persistent-style knowledge graph assistant running alongside an LLM."""

    def __init__(
        self,
        llm_client: LLMClient | Callable[..., str] | None = None,
        graph_config: GraphConfig | None = None,
        query_config: BFSQueryConfig | None = None,
        preprocessor: Callable[[str], str] | None = None,
        auto_detect_llm: bool = False,
    ) -> None:
        if llm_client is None and auto_detect_llm:
            llm_client = auto_detect_llm_client()
        elif llm_client is not None and not isinstance(llm_client, LLMClient):
            llm_client = CallableLLMClient(llm_client)

        self.llm_client: LLMClient | None = llm_client
        self.graph = KnowledgeGraph(config=graph_config)
        self.extractor = TripleExtractor(llm_client=self.llm_client)
        self.query_engine = BFSQueryEngine(self.graph, config=query_config)
        self.preprocessor = preprocessor

    def ingest(self, text: str) -> IngestResult:
        """Optionally preprocess text, extract triples, and update the graph."""
        processed = self.preprocessor(text) if self.preprocessor is not None else text
        extraction = self.extractor.extract_with_metadata(processed)
        edges, contradictions = self.graph.add_triples(extraction.triples)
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
        return self.graph.add_triples(triples)

    def query(
        self,
        question: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
        reinforce: bool | None = None,
    ) -> QueryResult:
        """Activate and traverse the sparse subgraph relevant to question."""
        return self.query_engine.query(
            question,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_edges=max_edges,
            reinforce=reinforce,
        )

    def ask(
        self,
        question: str,
        max_depth: int | None = None,
        max_nodes: int | None = None,
        max_edges: int | None = None,
    ) -> AnswerResult:
        """Retrieve sparse subgraph context and synthesize an answer via LLM or fallback."""
        result = self.query(
            question,
            max_depth=max_depth,
            max_nodes=max_nodes,
            max_edges=max_edges,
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

    def decay(self, steps: float = 1.0, rate: float | None = None) -> int:
        """Apply weight decay to all edges."""
        return self.graph.decay(steps=steps, rate=rate)

    def prune(
        self, min_weight: float | None = None, prune_orphans: bool = True
    ) -> tuple[int, int]:
        """Prune weak edges and optional orphan nodes."""
        return self.graph.prune(min_weight=min_weight, prune_orphans=prune_orphans)

    def decay_and_prune(
        self,
        steps: float = 1.0,
        rate: float | None = None,
        min_weight: float | None = None,
        prune_orphans: bool = True,
    ) -> tuple[int, int]:
        """Decay edge weights then prune edges below threshold."""
        return self.graph.decay_and_prune(
            steps=steps,
            rate=rate,
            min_weight=min_weight,
            prune_orphans=prune_orphans,
        )

    def stats(self) -> dict[str, Any]:
        """Return knowledge graph summary statistics."""
        return self.graph.stats()
