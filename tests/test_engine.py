"""End-to-end unit tests for the Jarvis engine facade."""

from jarvis.engine import Jarvis
from jarvis.graph import GraphConfig


def test_jarvis_ingest_and_ask_without_llm() -> None:
    jarvis = Jarvis()
    ingest_res = jarvis.ingest(
        "Alice works at Acme Corp. Acme Corp is headquartered in Seattle."
    )

    assert ingest_res.extraction.method == "regex"
    assert len(ingest_res.edges) == 2

    ans = jarvis.ask("Where is Acme Corp headquartered?")
    assert ans.used_llm is False
    assert "Seattle" in ans.answer
    assert len(ans.query_result.edges) >= 1


def test_jarvis_runs_alongside_llm_for_extraction_and_answering() -> None:
    prompts_seen: list[str] = []

    def mock_llm(prompt: str, _system: str = "") -> str:
        prompts_seen.append(prompt)
        if "Extract all factual triples" in prompt:
            return '[{"subject": "Jarvis", "relation": "uses", "object": "Knowledge Graph"}]'
        return "Jarvis uses a Knowledge Graph."

    jarvis = Jarvis(llm_client=mock_llm)
    ingest_res = jarvis.ingest("Jarvis uses a Knowledge Graph.")
    assert ingest_res.extraction.method == "llm"

    ans = jarvis.ask("What does Jarvis use?")
    assert ans.used_llm is True
    assert ans.answer == "Jarvis uses a Knowledge Graph."
    assert len(prompts_seen) == 2
    assert "Knowledge Graph" in prompts_seen[1]


def test_jarvis_preprocessor_hook_and_decay_prune() -> None:
    jarvis = Jarvis(
        graph_config=GraphConfig(initial_weight=1.0, min_weight=0.5, decay_factor=0.4),
        preprocessor=lambda text: text.replace("She", "Alice"),
    )
    res = jarvis.ingest("She lives in Paris.")
    assert res.processed_text == "Alice lives in Paris."
    assert jarvis.graph.get_edge("Alice", "lives_in", "Paris") is not None

    pruned_edges, pruned_nodes = jarvis.decay_and_prune(steps=1)
    assert pruned_edges == 1
    assert pruned_nodes == 2
    assert jarvis.stats()["edge_count"] == 0
