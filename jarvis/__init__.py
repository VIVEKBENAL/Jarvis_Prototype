"""JARVIS: weighted typed knowledge graph and sparse BFS query engine."""

from .engine import AnswerResult, IngestResult, Jarvis
from .extractor import ExtractionResult, TripleExtractor
from .graph import GraphConfig, KnowledgeGraph
from .llm import CallableLLMClient, LLMClient, OpenAICompatibleClient, auto_detect_llm_client
from .models import (
    ConceptNode,
    ContradictionRecord,
    KnowledgeEdge,
    QueryResult,
    Triple,
    normalize_concept,
    normalize_relation,
)
from .query import BFSQueryConfig, BFSQueryEngine

__all__ = [
    "AnswerResult",
    "BFSQueryConfig",
    "BFSQueryEngine",
    "CallableLLMClient",
    "ConceptNode",
    "ContradictionRecord",
    "ExtractionResult",
    "GraphConfig",
    "IngestResult",
    "Jarvis",
    "KnowledgeEdge",
    "KnowledgeGraph",
    "LLMClient",
    "OpenAICompatibleClient",
    "QueryResult",
    "Triple",
    "TripleExtractor",
    "auto_detect_llm_client",
    "normalize_concept",
    "normalize_relation",
]
