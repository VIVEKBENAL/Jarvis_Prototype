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
    from_utc_iso,
    normalize_concept,
    normalize_relation,
    to_utc_iso,
    to_utc_timestamp,
    utc_now,
)
from .query import BFSQueryConfig, BFSQueryEngine
from .storage import SCHEMA_VERSION, SQLiteStorage, SaveStats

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
    "SCHEMA_VERSION",
    "SQLiteStorage",
    "SaveStats",
    "Triple",
    "TripleExtractor",
    "auto_detect_llm_client",
    "from_utc_iso",
    "normalize_concept",
    "normalize_relation",
    "to_utc_iso",
    "to_utc_timestamp",
    "utc_now",
]
