"""Tests for .env loading, retries, strict LLM mode, chunked resume, and mixed pair export."""

from __future__ import annotations

import csv
import io
import json
import urllib.error
from pathlib import Path

import pytest

from jarvis.extractor import TripleExtractor
from jarvis.graph import KnowledgeGraph
from jarvis.llm import (
    DEFAULT_LLM_TIMEOUT,
    LLMDailyQuotaError,
    LLMRateLimitError,
    OpenAICompatibleClient,
    auto_detect_llm_client,
    load_dotenv,
)
from jarvis.merging import CallablePairScorer, export_mixed_unlabelled_pairs
from scripts import ingest_corpus


def test_load_dotenv_and_auto_detect_redacts_secret(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for var in ("JARVIS_LLM_BASE_URL", "JARVIS_LLM_API_KEY", "OPENAI_API_KEY", "JARVIS_LLM_MODEL", "JARVIS_LLM_TIMEOUT"):
        monkeypatch.delenv(var, raising=False)

    env_file = tmp_path / ".env"
    env_file.write_text(
        "# comment\n"
        "JARVIS_LLM_BASE_URL=https://example.test/v1\n"
        "JARVIS_LLM_API_KEY='super-secret-value-xyz'\n"
        "JARVIS_LLM_MODEL=test-model\n"
        "JARVIS_LLM_TIMEOUT=180\n",
        encoding="utf-8",
    )

    loaded = load_dotenv(env_file)
    assert loaded["JARVIS_LLM_MODEL"] == "test-model"

    client = auto_detect_llm_client(dotenv_path=env_file)
    assert isinstance(client, OpenAICompatibleClient)
    assert client.base_url == "https://example.test/v1"
    assert client.model == "test-model"
    assert client.timeout == pytest.approx(180.0)
    assert DEFAULT_LLM_TIMEOUT == pytest.approx(180.0)
    assert "super-secret-value-xyz" not in repr(client)


def test_openai_client_retries_on_429_rate_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    sleeps: list[float] = []
    attempts = 0

    class _FakeResp:
        def __init__(self, body: str) -> None:
            self._body = body.encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    def fake_urlopen(req: object, timeout: float = 0.0) -> _FakeResp:
        nonlocal attempts
        attempts += 1
        assert timeout == pytest.approx(180.0)
        if attempts == 1:
            raise urllib.error.HTTPError(
                url="https://example.test/v1/chat/completions",
                code=429,
                msg="Too Many Requests",
                hdrs={"Retry-After": "1.5"},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "rate limit"}'),
            )
        return _FakeResp(
            json.dumps(
                {
                    "choices": [{"message": {"content": "[]"}}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 2},
                }
            )
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        base_url="https://example.test/v1",
        api_key="secret-abc",
        model="m",
        timeout=180.0,
        max_retries=2,
        retry_base_delay=0.5,
        sleep_fn=sleeps.append,
    )
    out = client.complete("hi")
    assert out == "[]"
    assert attempts == 2
    assert client.call_count == 2
    assert client.retry_count == 1
    assert client.total_prompt_tokens == 10
    assert client.total_completion_tokens == 2
    assert len(sleeps) == 1 and sleeps[0] >= 1.5


def test_openai_client_raises_rate_limit_when_retries_exhausted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def always_429(req: object, timeout: float = 0.0) -> object:
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"rate limited secret-abc"),
        )

    monkeypatch.setattr(urllib.request, "urlopen", always_429)
    client = OpenAICompatibleClient(
        api_key="secret-abc",
        max_retries=1,
        retry_base_delay=0.1,
        sleep_fn=lambda _s: None,
    )
    with pytest.raises(LLMRateLimitError) as exc_info:
        client.complete("hi")
    assert "secret-abc" not in str(exc_info.value)


def test_openai_client_stops_immediately_on_daily_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls = 0

    def daily_429(req: object, timeout: float = 0.0) -> object:
        nonlocal calls
        calls += 1
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": {"message": "GenerateRequestsPerDayPerProjectPerModel exceeded"}}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", daily_429)
    client = OpenAICompatibleClient(api_key="secret-abc", sleep_fn=lambda _s: None)
    assert client.max_retries == 8
    with pytest.raises(LLMDailyQuotaError, match="Daily quota exhausted"):
        client.complete("hi")
    assert calls == 1  # Must not sleep/retry 8 times on a daily quota exhaustion


def test_extractor_strict_mode_and_fallback_counting() -> None:
    # Non-strict tracks fallback counts
    ext_non_strict = TripleExtractor(llm_client=lambda _p: "unparseable", strict=False)
    res = ext_non_strict.extract_with_metadata("Alice works at Acme.")
    assert res.used_fallback is True
    assert ext_non_strict.stats() == {
        "llm_calls": 1,
        "llm_successes": 0,
        "fallback_count": 1,
    }

    # Valid empty JSON array [] is NOT a fallback
    ext_empty_ok = TripleExtractor(llm_client=lambda _p: "[]", strict=True)
    res_empty = ext_empty_ok.extract_with_metadata("Section title")
    assert res_empty.used_fallback is False
    assert res_empty.triples == []
    assert ext_empty_ok.fallback_count == 0

    # Strict raises when LLM fails or returns unparseable text
    ext_strict_none = TripleExtractor(llm_client=None, strict=True)
    with pytest.raises(RuntimeError, match="no LLMClient is configured"):
        ext_strict_none.extract_with_metadata("Alice works at Acme.")

    ext_strict_bad = TripleExtractor(llm_client=lambda _p: "not json", strict=True)
    with pytest.raises(RuntimeError, match="strict mode"):
        ext_strict_bad.extract_with_metadata("Alice works at Acme.")


def test_chunk_paragraphs_and_resumable_ingest(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    sample_file = corpus_dir / "Article.txt"
    sample_file.write_text(
        "Para one is about arrays.\nPara two is about lists.\n"
        "Para three is about trees.\nPara four is about graphs.\n",
        encoding="utf-8",
    )
    (corpus_dir / "SOURCES.txt").write_text("source info", encoding="utf-8")

    chunks = ingest_corpus.chunk_paragraphs(
        sample_file.read_text(encoding="utf-8"), max_chars=70, max_paragraphs=2
    )
    assert len(chunks) == 2

    calls_seen: list[str] = []

    class _FlakyLLM:
        def __init__(self, fail_on_second: bool) -> None:
            self.fail_on_second = fail_on_second
            self.call_count = 0
            self.retry_count = 0
            self.total_prompt_tokens = 0
            self.total_completion_tokens = 0

        def complete(self, prompt: str, system_prompt: str = "") -> str:
            self.call_count += 1
            calls_seen.append(prompt)
            if self.fail_on_second and len(calls_seen) == 2:
                raise RuntimeError("simulated interruption on chunk 2")
            return '[{"subject": "Array", "relation": "is_a", "object": "Data Structure"}]'

    db_path = tmp_path / "corpus.db"
    state_path = tmp_path / "state.json"

    monkeypatch.setattr(
        ingest_corpus,
        "auto_detect_llm_client",
        lambda **_kw: _FlakyLLM(fail_on_second=True),
    )
    with pytest.raises(RuntimeError, match="simulated interruption on chunk 2"):
        ingest_corpus.ingest_files(
            [sample_file],
            corpus_dir=corpus_dir,
            db_path=db_path,
            state_path=state_path,
            max_chars=70,
            max_paragraphs=2,
        )

    assert len(calls_seen) == 2
    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert len(saved_state["completed_chunks"]) == 1  # chunk 0 persisted before chunk 1 failed

    # Resume with working LLM: must ONLY call chunk 1 (not chunk 0!)
    calls_seen.clear()
    monkeypatch.setattr(
        ingest_corpus,
        "auto_detect_llm_client",
        lambda **_kw: _FlakyLLM(fail_on_second=False),
    )
    summary = ingest_corpus.ingest_files(
        [sample_file],
        corpus_dir=corpus_dir,
        db_path=db_path,
        state_path=state_path,
        max_chars=70,
        max_paragraphs=2,
    )
    assert len(calls_seen) == 1
    assert summary["chunks_processed_this_run"] == 1
    assert summary["total_completed_chunks"] == 2
    assert summary["fallback_count_this_run"] == 0
    assert KnowledgeGraph.load(db_path).get_edge("Array", "is_a", "Data Structure") is not None


def test_export_mixed_unlabelled_pairs_has_no_scores_and_counts(tmp_path: Path) -> None:
    kg = KnowledgeGraph()
    for i in range(25):
        kg.add_node(f"Node_{i:02d}")

    scorer = CallablePairScorer(
        lambda a, b: 0.95 if (a.startswith("Node_0") and b.startswith("Node_0")) else 0.1
    )
    out_csv = tmp_path / "pairs_to_label.csv"
    export_mixed_unlabelled_pairs(
        kg, out_csv, high_sim_count=15, random_count=5, scorer=scorer, seed=42
    )

    with out_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "node_a_id",
            "node_a_label",
            "node_b_id",
            "node_b_label",
            "label",
        ]
        rows = list(reader)
    assert len(rows) == 20
    assert all("score" not in r for r in rows)
    assert all(r["label"] == "" for r in rows)
