"""Tests for .env loading, retries, truncation splitting, quota tracking, batch ingest, and pair export."""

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
    LLMOutputTruncatedError,
    LLMRateLimitError,
    OpenAICompatibleClient,
    auto_detect_llm_client,
    load_dotenv,
)
from jarvis.merging import CallablePairScorer, export_mixed_unlabelled_pairs
from scripts import ingest_corpus


def _fake_http_response(body: dict[str, object]):
    class _FakeResp:
        def __init__(self, payload: bytes) -> None:
            self._payload = payload

        def read(self) -> bytes:
            return self._payload

        def __enter__(self) -> _FakeResp:
            return self

        def __exit__(self, *args: object) -> None:
            return None

    return _FakeResp(json.dumps(body).encode("utf-8"))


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

    def fake_urlopen(req: object, timeout: float = 0.0):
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
        return _fake_http_response(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "[]"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 2},
            }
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
    assert client.last_finish_reason == "stop"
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
    assert calls == 1  # Must not sleep/retry on daily quota exhaustion


def test_openai_client_detects_truncation_finish_reason_and_enforces_http_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    http_attempts = 0
    hook_calls = 0

    def fake_urlopen(req: object, timeout: float = 0.0):
        nonlocal http_attempts
        http_attempts += 1
        if http_attempts == 1:
            return _fake_http_response(
                {
                    "choices": [{"finish_reason": "length", "message": {"content": '[{"subject": "cut'}}],
                    "usage": {"prompt_tokens": 50, "completion_tokens": 100},
                }
            )
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=503,
            msg="Service Unavailable",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b"busy"),
        )

    def nonlocal_inc() -> None:
        nonlocal hook_calls
        hook_calls += 1

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        api_key="secret",
        max_retries=3,
        max_total_calls=2,
        on_http_attempt=nonlocal_inc,
        retry_base_delay=0.01,
        sleep_fn=lambda _s: None,
    )

    with pytest.raises(LLMOutputTruncatedError) as exc_info:
        client.complete_with_metadata("big batch", raise_on_truncated=True)
    assert exc_info.value.finish_reason == "length"
    assert http_attempts == 1  # Truncation must not trigger retry loop on the same unsplit prompt
    assert hook_calls == 1

    # Next call has max_retries=3, but max_total_calls=2 stops before attempt #3!
    with pytest.raises(LLMDailyQuotaError, match="quota reached"):
        client.complete_with_metadata("next call")
    assert http_attempts == 2
    assert hook_calls == 2


def test_openai_client_enforces_min_request_interval(monkeypatch: pytest.MonkeyPatch) -> None:
    now = 1000.0
    sleeps: list[float] = []

    def fake_time() -> float:
        return now

    def fake_sleep(dt: float) -> None:
        nonlocal now
        sleeps.append(dt)
        now += dt

    def fake_urlopen(req: object, timeout: float = 0.0):
        nonlocal now
        now += 2.0  # simulated request duration
        return _fake_http_response(
            {
                "choices": [{"finish_reason": "stop", "message": {"content": "[]"}}],
                "usage": {"prompt_tokens": 5, "completion_tokens": 1},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = OpenAICompatibleClient(
        api_key="secret",
        min_request_interval=15.0,
        sleep_fn=fake_sleep,
        time_fn=fake_time,
    )
    client.complete("call 1")
    client.complete("call 2")
    assert sleeps == [pytest.approx(13.0)]  # 2s duration + 13s sleep = 15s between starts!


def test_extractor_strict_mode_and_fallback_counting() -> None:
    ext_non_strict = TripleExtractor(llm_client=lambda _p: "unparseable", strict=False)
    res = ext_non_strict.extract_with_metadata("Alice works at Acme.")
    assert res.used_fallback is True
    assert ext_non_strict.stats() == {
        "llm_calls": 1,
        "llm_successes": 0,
        "fallback_count": 1,
    }

    ext_empty_ok = TripleExtractor(llm_client=lambda _p: "[]", strict=True)
    res_empty = ext_empty_ok.extract_with_metadata("Section title")
    assert res_empty.used_fallback is False
    assert res_empty.triples == []
    assert ext_empty_ok.fallback_count == 0

    ext_strict_none = TripleExtractor(llm_client=None, strict=True)
    with pytest.raises(RuntimeError, match="no LLMClient is configured"):
        ext_strict_none.extract_with_metadata("Alice works at Acme.")

    ext_strict_bad = TripleExtractor(llm_client=lambda _p: "not json", strict=True)
    with pytest.raises(RuntimeError, match="strict mode"):
        ext_strict_bad.extract_with_metadata("Alice works at Acme.")


def test_batch_extractor_requires_and_preserves_chunk_ids() -> None:
    def good_batch(_prompt: str, _system: str = "") -> str:
        return json.dumps(
            [
                {
                    "chunk_id": "chunk_0",
                    "subject": "array",
                    "relation": "is_a",
                    "object": "data structure",
                    "confidence": 0.95,
                    "negated": False,
                },
                {
                    "chunk_id": "chunk_1",
                    "subject": "linked list",
                    "relation": "uses",
                    "object": "pointer",
                    "confidence": 0.9,
                    "negated": False,
                },
            ]
        )

    ext = TripleExtractor(llm_client=good_batch, strict=True)
    res = ext.extract_batch_with_metadata(
        [("chunk_0", "An array is a data structure."), ("chunk_1", "A linked list uses pointers.")],
        article_name="Data_structure.txt",
    )
    assert res.method == "llm"
    assert res.used_fallback is False
    assert [(t.chunk_id, t.subject, t.source_text) for t in res.triples] == [
        ("chunk_0", "array", "chunk_0"),
        ("chunk_1", "linked list", "chunk_1"),
    ]

    # Reject batch responses that drop chunk_id from all items in strict mode
    ext_missing = TripleExtractor(
        llm_client=lambda _p: '[{"subject": "array", "relation": "is_a", "object": "data structure"}]',
        strict=True,
    )
    with pytest.raises(RuntimeError, match="chunk_id"):
        ext_missing.extract_batch_with_metadata([("chunk_0", "Arrays exist.")])


def test_batch_planning_never_merges_across_articles(tmp_path: Path) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    a1 = corpus_dir / "Article_A.txt"
    a2 = corpus_dir / "Article_B.txt"
    a1.write_text("Small article A paragraph one.\n\nSmall article A paragraph two.\n", encoding="utf-8")
    a2.write_text("Small article B paragraph one.\n", encoding="utf-8")

    plan = ingest_corpus.build_corpus_plan([a1, a2], max_batch_chars=50000)
    assert plan["total_planned_requests"] == 2
    assert len(plan["batches"]) == 2
    assert plan["batches"][0]["article"] == "Article_A.txt"
    assert plan["batches"][1]["article"] == "Article_B.txt"


def test_truncation_splits_batch_saves_subbatches_and_tracks_http_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    article = corpus_dir / "CPU.txt"
    article.write_text(
        "Paragraph zero about ALU.\n\n"
        "Paragraph one about control unit.\n\n"
        "Paragraph two about register.\n\n"
        "Paragraph three about cache.\n",
        encoding="utf-8",
    )

    chunks = ingest_corpus.build_article_chunks(article, max_chars=40, max_paragraphs=1)
    assert len(chunks) == 4
    batches = ingest_corpus.batch_article_chunks(chunks, max_batch_chars=50000)
    assert len(batches) == 1  # all 4 chunks of same article fit in 1 batch

    attempts = 0
    seen_prompts: list[str] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0):
        nonlocal attempts
        attempts += 1
        assert timeout == pytest.approx(600.0)
        body = json.loads(req.data.decode("utf-8"))
        prompt_text = body["messages"][-1]["content"]
        seen_prompts.append(prompt_text)

        # Call 1 (full 4-chunk batch): simulate output token truncation
        if attempts == 1:
            return _fake_http_response(
                {
                    "choices": [{"finish_reason": "length", "message": {"content": "[{"}}],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 50},
                }
            )
        # Call 2 (left half c0, c1): transient 429 retry
        if attempts == 2:
            raise urllib.error.HTTPError(
                url="https://example.test/v1/chat/completions",
                code=429,
                msg="Too Many Requests",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": "rate limit"}'),
            )
        # Call 3 (left half retry succeeds): returns chunk_0 and chunk_1 triples
        if attempts == 3:
            return _fake_http_response(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    [
                                        {"chunk_id": "chunk_0", "subject": "CPU", "relation": "has", "object": "ALU"},
                                        {"chunk_id": "chunk_1", "subject": "CPU", "relation": "has", "object": "control unit"},
                                    ]
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 60, "completion_tokens": 30},
                }
            )
        # Call 4 (right half c2, c3): simulate interruption so resume must run ONLY c2, c3
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=429,
            msg="Too Many Requests",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": {"message": "GenerateRequestsPerDayPerProjectPerModel exceeded"}}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    for var, val in (
        ("JARVIS_LLM_BASE_URL", "https://example.test/v1"),
        ("JARVIS_LLM_API_KEY", "test-key"),
        ("JARVIS_LLM_MODEL", "gemini-4-hydrogen"),
    ):
        monkeypatch.setenv(var, val)

    db_path = tmp_path / "corpus.db"
    state_path = tmp_path / "state.json"

    with pytest.raises(LLMDailyQuotaError):
        ingest_corpus.ingest_batches(
            batches,
            all_files=[article],
            db_path=db_path,
            state_path=state_path,
            corpus_dir=corpus_dir,
            timeout=600.0,
            max_retries=3,
            max_chars=40,
            max_paragraphs=1,
            max_batch_chars=50000,
            daily_quota_limit=20,
            min_request_interval=0.0,
        )

    # All 4 HTTP attempts counted (1 truncated + 1 transient 429 + 1 left-half success + 1 daily quota error)
    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert saved_state["http_attempts_today"] == 4
    assert saved_state["total_truncation_splits"] == 1
    assert len(saved_state["completed_chunks"]) == 2  # c0 and c1 saved before c2..c3 failed!
    assert len(saved_state["batch_history"]) == 1

    # Left half edges already persisted with global chunk_id in source_texts
    kg_mid = KnowledgeGraph.load(db_path)
    alu_edge = kg_mid.get_edge("CPU", "has", "ALU")
    assert alu_edge is not None
    assert alu_edge.source_texts == ["CPU.txt::chunk_0"]

    # Now mock quota reset/next day and resume remaining chunks (only c2, c3)
    resumed_attempts = 0

    def resume_urlopen(req: urllib.request.Request, timeout: float = 0.0):
        nonlocal resumed_attempts
        resumed_attempts += 1
        body = json.loads(req.data.decode("utf-8"))
        prompt_text = body["messages"][-1]["content"]
        assert "chunk_0" not in prompt_text
        assert "chunk_2" in prompt_text and "chunk_3" in prompt_text
        return _fake_http_response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                [
                                    {"chunk_id": "chunk_2", "subject": "CPU", "relation": "has", "object": "register"},
                                    {"chunk_id": "chunk_3", "subject": "CPU", "relation": "has", "object": "cache"},
                                ]
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 55, "completion_tokens": 35},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", resume_urlopen)
    remaining_batches = ingest_corpus.batch_article_chunks(
        chunks, max_batch_chars=50000, completed_set=set(saved_state["completed_chunks"])
    )
    assert len(remaining_batches) == 1
    assert [c.prompt_chunk_id for c in remaining_batches[0]] == ["chunk_2", "chunk_3"]

    summary = ingest_corpus.ingest_batches(
        remaining_batches,
        all_files=[article],
        db_path=db_path,
        state_path=state_path,
        corpus_dir=corpus_dir,
        timeout=600.0,
        max_retries=3,
        max_chars=40,
        max_paragraphs=1,
        max_batch_chars=50000,
        daily_quota_limit=20,
        min_request_interval=0.0,
    )
    assert resumed_attempts == 1
    assert summary["http_attempts_today"] == 5
    assert summary["total_completed_chunks"] == 4
    kg_final = KnowledgeGraph.load(db_path)
    cache_edge = kg_final.get_edge("CPU", "has", "cache")
    assert cache_edge is not None
    assert cache_edge.source_texts == ["CPU.txt::chunk_3"]


def test_grouped_prompt_mode_sentence_matching_and_separate_test_db(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    seen_system: list[str] = []
    seen_prompt: list[str] = []

    def grouped_llm(prompt: str, system: str = "") -> str:
        seen_prompt.append(prompt)
        seen_system.append(system)
        return json.dumps(
            {
                "chunk_0": [
                    {"subject": "CPU", "relation": "executes", "object": "instruction", "confidence": 1.0, "negated": False}
                ],
                "chunk_1": [
                    {"subject": "ALU", "relation": "performs", "object": "arithmetic operation", "confidence": 0.95, "negated": False}
                ],
            }
        )

    ext = TripleExtractor(llm_client=grouped_llm, strict=True)
    res = ext.extract_batch_with_metadata(
        [
            ("chunk_0", "A CPU executes instructions stored in memory. Control signals coordinate components."),
            ("chunk_1", "The ALU performs arithmetic operations cleanly. Registers store temporary values."),
        ],
        article_name="CPU.txt",
        prompt_mode="grouped",
    )
    assert "independently, as if it were the only text" in seen_system[0]
    assert "sentence by sentence" in seen_system[0]
    assert "no facts" in seen_system[0].lower()
    assert "minimum" in seen_system[0].lower()
    assert "grouped by chunk id" in seen_prompt[0].lower()
    assert [(t.chunk_id, t.subject, t.object) for t in res.triples] == [
        ("chunk_0", "CPU", "instruction"),
        ("chunk_1", "ALU", "arithmetic operation"),
    ]

    # Verify source sentence matching & separate test DB + quota state
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    article = corpus_dir / "CPU.txt"
    article.write_text(
        "A CPU executes instructions stored in memory. Control signals coordinate components.\n\n"
        "The ALU performs arithmetic operations cleanly. Registers store temporary values.\n",
        encoding="utf-8",
    )
    chunks = ingest_corpus.build_article_chunks(article, max_chars=90, max_paragraphs=1)
    assert len(chunks) == 2

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0):
        assert timeout == pytest.approx(900.0)
        return _fake_http_response(
            {
                "choices": [
                    {
                        "finish_reason": "stop",
                        "message": {
                            "content": json.dumps(
                                {
                                    "chunk_0": [
                                        {"subject": "CPU", "relation": "executes", "object": "instruction", "confidence": 1.0, "negated": False}
                                    ],
                                    "chunk_1": [
                                        {"subject": "ALU", "relation": "performs", "object": "arithmetic operation", "confidence": 0.95, "negated": False}
                                    ],
                                }
                            )
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 40},
            }
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    for var, val in (
        ("JARVIS_LLM_BASE_URL", "https://example.test/v1"),
        ("JARVIS_LLM_API_KEY", "test-key"),
        ("JARVIS_LLM_MODEL", "gemini-helium"),
    ):
        monkeypatch.setenv(var, val)

    main_state = tmp_path / "corpus_ingest_state.json"
    test_db = tmp_path / "ab_test.db"
    test_state = tmp_path / "ab_test_state.json"
    summary = ingest_corpus.ingest_batches(
        [chunks],
        all_files=[article],
        db_path=test_db,
        state_path=test_state,
        quota_state_path=main_state,
        corpus_dir=corpus_dir,
        model="gemini-helium",
        prompt_mode="grouped",
        timeout=900.0,
        max_retries=0,
        max_http_calls=1,
        allow_truncation_split=False,
        min_request_interval=0.0,
    )
    assert summary["graph_edges_after"] == 2
    assert summary["http_attempts_today_by_model"]["gemini-helium"] == 1
    assert len(summary["random_20_triples_with_sentences"]) == 2
    sent_by_subj = {r["subject"]: r["source_sentence"] for r in summary["random_20_triples_with_sentences"]}
    assert "CPU executes instructions" in sent_by_subj["CPU"]
    assert "ALU performs arithmetic operations" in sent_by_subj["ALU"]
    # Shared quota state tracks HTTP attempt without polluting main completed_chunks!
    main_q = json.loads(main_state.read_text(encoding="utf-8"))
    assert main_q["completed_chunks"] == []
    assert main_q["http_attempts_today_by_model"]["gemini-helium"] == 1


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


def test_retry_503_waits_120s_and_stops_when_requests_left_below_batches_minus_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    batches: list[list[ingest_corpus.ChunkItem]] = []
    files: list[Path] = []
    for idx in range(4):
        f = corpus_dir / f"Art_{idx}.txt"
        f.write_text(f"Topic {idx} relates to memory {idx}.\n", encoding="utf-8")
        files.append(f)
        chunks = ingest_corpus.build_article_chunks(f)
        batches.append(chunks)

    for var, val in (
        ("JARVIS_LLM_BASE_URL", "https://example.test/v1"),
        ("JARVIS_LLM_API_KEY", "test-key"),
        ("JARVIS_LLM_MODEL", "gemini-helium"),
    ):
        monkeypatch.setenv(var, val)

    attempts = 0
    waits: list[float] = []

    def fake_urlopen(req: urllib.request.Request, timeout: float = 0.0):
        nonlocal attempts
        attempts += 1
        # Attempt 1 on batch 0 -> 503 (4 batches left; daily_limit=5 -> 4 left >= 4-2 -> wait 120s & succeed!)
        if attempts == 1:
            raise urllib.error.HTTPError(
                url="https://example.test/v1/chat/completions",
                code=503,
                msg="Unavailable",
                hdrs={},  # type: ignore[arg-type]
                fp=io.BytesIO(b'{"error": {"code": 503, "status": "UNAVAILABLE"}}'),
            )
        # Attempt 2 on batch 0 succeeds (1 batch done, 3 left; 3 requests left)
        if attempts == 2:
            return _fake_http_response(
                {
                    "choices": [
                        {
                            "finish_reason": "stop",
                            "message": {
                                "content": json.dumps(
                                    [{"chunk_id": "chunk_0", "subject": "topic 0", "relation": "relates_to", "object": "memory 0"}]
                                )
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 10},
                }
            )
        # Subsequent 503s exhaust requests_left down below batches_left - 2 (3 left - 2 = 1; 0 left -> stops!)
        raise urllib.error.HTTPError(
            url="https://example.test/v1/chat/completions",
            code=503,
            msg="Unavailable",
            hdrs={},  # type: ignore[arg-type]
            fp=io.BytesIO(b'{"error": {"code": 503, "status": "UNAVAILABLE"}}'),
        )

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    db_path = tmp_path / "corpus.db"
    state_path = tmp_path / "state.json"
    with pytest.raises(LLMDailyQuotaError, match="batches_left - 2"):
        ingest_corpus.ingest_batches(
            batches,
            all_files=files,
            db_path=db_path,
            state_path=state_path,
            corpus_dir=corpus_dir,
            model="gemini-helium",
            daily_quota_limit=4,
            retry_503_wait_sec=120.0,
            min_request_interval=0.0,
            sleep_fn=waits.append,
        )

    assert waits == [120.0, 120.0]  # Batch 0 waited 120s & succeeded; Batch 1 hit 503 -> 1 req left (>=1) waited 120s; next 503 -> 0 left -> stopped!
    saved_state = json.loads(state_path.read_text(encoding="utf-8"))
    assert len(saved_state["completed_chunks"]) == 1


def test_build_node_source_sentence_lookup_and_csv_export(tmp_path: Path) -> None:
    from jarvis.models import Triple

    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    art = corpus_dir / "Memory.txt"
    art.write_text(
        "RAM stores active data temporarily. SSD persists data long term.\n",
        encoding="utf-8",
    )

    kg = KnowledgeGraph()
    kg.add_triple(Triple("RAM", "stores", "active data", source_text="Memory.txt::chunk_0"))
    kg.add_triple(Triple("SSD", "persists", "data", source_text="Memory.txt::chunk_0"))

    lookup = ingest_corpus.build_node_source_sentence_lookup(kg, corpus_dir=corpus_dir)
    assert lookup["ram"] == "RAM stores active data temporarily."
    assert lookup["ssd"] == "SSD persists data long term."

    out_csv = tmp_path / "pairs_to_label.csv"
    scorer = CallablePairScorer(lambda a, b: 0.5)
    export_mixed_unlabelled_pairs(
        kg,
        out_csv,
        high_sim_count=1,
        random_count=1,
        scorer=scorer,
        source_sentence_lookup=lookup,
    )
    with out_csv.open("r", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames == [
            "node_a_id",
            "node_a_label",
            "node_a_sentence",
            "node_b_id",
            "node_b_label",
            "node_b_sentence",
            "label",
        ]
        rows = list(reader)
    assert len(rows) == 2
    assert all("score" not in r for r in rows)
    assert all(r["node_a_sentence"] and r["node_b_sentence"] for r in rows)
    assert ingest_corpus.DEFAULT_EXPORT_MODEL == "sentence-transformers/all-MiniLM-L6-v2"


def test_export_mixed_pairs_large_graph_random_branch_terminates_fast(tmp_path: Path) -> None:
    import numpy as np

    kg = KnowledgeGraph()
    for i in range(700):
        kg.add_node(f"Concept_{i:04d}")

    class _FastVectorScorer:
        def encode_labels(self, labels):
            rng = np.random.default_rng(0)
            vecs = rng.normal(size=(len(labels), 16)).astype(np.float32)
            norms = np.linalg.norm(vecs, axis=1, keepdims=True)
            return vecs / np.maximum(norms, 1e-8)

        def score_pairs(self, pairs):
            return [0.0 for _ in pairs]

    out_csv = tmp_path / "large_pairs.csv"
    export_mixed_unlabelled_pairs(
        kg,
        out_csv,
        high_sim_count=150,
        random_count=50,
        scorer=_FastVectorScorer(),
        seed=42,
    )
    with out_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 200
    assert len({(r["node_a_id"], r["node_b_id"]) for r in rows}) == 200
