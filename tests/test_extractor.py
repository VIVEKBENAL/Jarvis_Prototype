"""Unit tests for TripleExtractor (LLM mode + regex fallback)."""

from jarvis.extractor import TripleExtractor


def test_regex_fallback_extracts_typed_and_negated_triples() -> None:
    extractor = TripleExtractor(llm_client=None)
    text = (
        "Alice works at Acme Corp. "
        "Paris is the capital of France. "
        "The Eiffel Tower is in Paris. "
        "Bob does not live in Berlin. "
        "Python is a programming language."
    )
    res = extractor.extract_with_metadata(text)

    assert res.method == "regex"
    assert res.used_fallback is True
    keys = {(t.subject, t.relation, t.object, t.negated) for t in res.triples}
    assert ("Alice", "works_at", "Acme Corp", False) in keys
    assert ("Paris", "capital_of", "France", False) in keys
    assert ("Eiffel Tower", "located_in", "Paris", False) in keys
    assert ("Bob", "lives_in", "Berlin", True) in keys
    assert ("Python", "is_a", "programming language", False) in keys


def test_llm_extraction_succeeds_and_parses_json() -> None:
    def fake_llm(_prompt: str, _system: str = "") -> str:
        return (
            "```json\n"
            '[{"subject": "Ada Lovelace", "relation": "wrote", '
            '"object": "first algorithm", "confidence": 0.95}]\n'
            "```"
        )

    extractor = TripleExtractor(llm_client=fake_llm)
    res = extractor.extract_with_metadata("Ada Lovelace wrote the first algorithm.")

    assert res.method == "llm"
    assert res.used_fallback is False
    assert len(res.triples) == 1
    assert res.triples[0].subject == "Ada Lovelace"
    assert res.triples[0].relation == "wrote"
    assert res.triples[0].object == "first algorithm"
    assert res.triples[0].confidence == 0.95


def test_llm_failure_triggers_regex_fallback() -> None:
    def broken_llm(_prompt: str, _system: str = "") -> str:
        raise ConnectionError("LLM endpoint unreachable")

    extractor = TripleExtractor(llm_client=broken_llm)
    res = extractor.extract_with_metadata("Marie Curie was born in Warsaw.")

    assert res.method == "regex"
    assert res.used_fallback is True
    assert "LLM endpoint unreachable" in (res.error or "")
    assert len(res.triples) == 1
    assert res.triples[0].key() == ("marie curie", "born_in", "warsaw")


def test_unparseable_llm_output_triggers_regex_fallback() -> None:
    extractor = TripleExtractor(llm_client=lambda _p: "Sorry, I cannot comply.")
    res = extractor.extract_with_metadata("Alice lives in Seattle.")

    assert res.method == "regex"
    assert res.used_fallback is True
    assert len(res.triples) == 1
    assert res.triples[0].key() == ("alice", "lives_in", "seattle")
