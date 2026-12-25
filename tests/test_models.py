"""Unit tests for core data models and normalization helpers."""

from jarvis.models import Triple, normalize_concept, normalize_relation


def test_normalization_helpers() -> None:
    assert normalize_concept("  Alice   Smith! ") == "alice smith"
    assert normalize_relation("  Works-At / ") == "works_at_/"
    assert normalize_relation("Works  at") == "works_at"
    assert normalize_relation("lives-in") == "lives_in"


def test_triple_normalization_and_key() -> None:
    triple = Triple(
        subject="  Paris. ",
        relation=" Capital-Of ",
        object=" France! ",
        confidence=1.4,
        source_text="  Paris is the capital of France. ",
    )
    norm = triple.normalized()
    assert norm.subject == "Paris"
    assert norm.relation == "capital_of"
    assert norm.object == "France"
    assert norm.confidence == 1.0
    assert norm.source_text == "Paris is the capital of France."
    assert norm.key() == ("paris", "capital_of", "france")
