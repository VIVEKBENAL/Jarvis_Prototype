# JARVIS

A knowledge graph memory system designed to run alongside an LLM.

## Baseline Architecture

- **Models (`jarvis/models.py`)**: `Triple`, `ConceptNode`, `KnowledgeEdge`, `ContradictionRecord`, `QueryResult`, and concept/relation normalization helpers.
- **Knowledge Graph (`jarvis/graph.py`)**: Typed, weighted directed concept graph with bounded reinforcement, exponential decay/pruning, and contradiction handling (explicit negation, antonym relations, exclusive/functional relations).
- **LLM Client (`jarvis/llm.py`)**: Minimal `LLMClient` protocol with callable wrapper and OpenAI-compatible HTTP client.
- **Extractor (`jarvis/extractor.py`)**: LLM-based triple extraction with automatic deterministic regex fallback.
- **Query Engine (`jarvis/query.py`)**: Seed concept activation and bounded BFS traversal returning a sparse weighted subgraph.
- **Engine Facade (`jarvis/engine.py`)**: `Jarvis` class integrating ingestion, querying, grounded LLM answering, and maintenance.

## Running Tests

```bash
.venv\Scripts\pytest.exe
```
