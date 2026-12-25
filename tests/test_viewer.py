"""Tests for the read-only 3D graph viewer exporter, localhost server, and safety guards."""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from graph_viewer.export_graph import export, num, strings
from jarvis.graph import KnowledgeGraph
from jarvis.models import Triple
from jarvis.storage import SQLiteStorage
from jarvis.viewer import (
    DEFAULT_HTML_PATH,
    export_and_serve,
    export_graph_json,
    main,
    start_viewer_server,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
REAL_CORPUS_DB = REPO_ROOT / "data" / "corpus.db"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_storage_schema_matches_export_graph_expectations(tmp_path: Path) -> None:
    db_path = tmp_path / "schema_check.db"
    kg = KnowledgeGraph()
    kg.add_triple(Triple("CPU", "is_a", "processor"))
    with SQLiteStorage(db_path) as storage:
        storage.save(kg)

    with sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True) as con:
        node_cols = {row[1] for row in con.execute("PRAGMA table_info(nodes)").fetchall()}
        edge_cols = {row[1] for row in con.execute("PRAGMA table_info(edges)").fetchall()}

    assert {"id", "label", "aliases_json"}.issubset(node_cols)
    assert {"source", "relation", "target", "weight", "confidence", "source_texts_json"}.issubset(
        edge_cols
    )


def test_export_readonly_preserves_db_and_handles_edge_cases(tmp_path: Path) -> None:
    db_path = tmp_path / "sample.db"
    out_path = tmp_path / "nested" / "graph.json"

    kg = KnowledgeGraph()
    kg.add_node("<script>alert('x')</script>", aliases=["<b>xss</b>"])
    kg.add_triple(
        Triple(
            "<script>alert('x')</script>",
            "links_to",
            "node<img src=x>",
            confidence=0.9,
            source_text="Sentence <script>safe</script>.",
        )
    )
    kg.save(db_path)

    # Inject a dangling edge with foreign_keys disabled to verify skipped-edge handling.
    with sqlite3.connect(db_path) as con:
        con.execute("PRAGMA foreign_keys = OFF")
        con.execute(
            """
            INSERT INTO edges (
                source, relation, target, weight, confidence, reinforcement_count,
                created_at, updated_at, last_accessed, source_texts_json,
                contradiction_count, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                "missing_src",
                "related_to",
                "missing_dst",
                1.0,
                0.5,
                1,
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                "2026-01-01T00:00:00+00:00",
                '["dangling"]',
                0,
                "{}",
            ),
        )
        con.commit()

    before_hash = _sha256(db_path)
    os.chmod(db_path, 0o444)
    try:
        nodes_count, links_count, skipped = export(db_path, out_path)
    finally:
        os.chmod(db_path, 0o644)

    assert _sha256(db_path) == before_hash
    assert nodes_count == 2
    assert links_count == 1
    assert skipped == 1

    payload = json.loads(out_path.read_text(encoding="utf-8"))
    assert len(payload["nodes"]) == 2
    assert len(payload["links"]) == 1
    assert payload["links"][0]["sentences"] == ["Sentence <script>safe</script>."]


def test_export_helpers_and_validation(tmp_path: Path) -> None:
    assert strings(None) == []
    assert strings("not-json") == []
    assert strings('["a", 42, null]') == ["a", "42"]
    assert strings('"single"') == ["single"]
    assert num(1.5) == 1.5
    assert num(True) is None
    assert num(float("nan")) is None
    assert num(float("inf")) is None

    db_path = tmp_path / "same.db"
    KnowledgeGraph().save(db_path)
    with pytest.raises(ValueError, match="differ from the database"):
        export(db_path, db_path)
    with pytest.raises(FileNotFoundError):
        export(tmp_path / "missing.db", tmp_path / "out.json")


def test_viewer_html_never_uses_html_injection_and_keeps_entrypoints() -> None:
    html = DEFAULT_HTML_PATH.read_text(encoding="utf-8")
    for unsafe_sink in (".innerHTML", ".outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe_sink not in html
    assert "window.loadGraph=loadGraph" in html
    assert "window.loadGraph(" in html
    assert 'id="file"' in html
    assert "addEventListener('drop'" in html
    assert "fetch('graph.json'" in html
    assert "location.protocol!=='http:'&&location.protocol!=='https:'" in html


def test_localhost_server_binds_loopback_only_and_allowlists_routes(tmp_path: Path) -> None:
    json_path = tmp_path / "graph.json"
    json_path.write_text('{"nodes":[],"links":[]}', encoding="utf-8")

    with pytest.raises(ValueError, match="localhost"):
        start_viewer_server(json_path, host="0.0.0.0")

    server, url = start_viewer_server(json_path, host="127.0.0.1", port=0, quiet=True)
    import threading

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        assert url.startswith("http://127.0.0.1:")
        with urllib.request.urlopen(url, timeout=5) as resp:
            assert resp.status == 200
            assert "text/html" in resp.headers.get("Content-Type", "")
            assert resp.headers.get("Cache-Control") == "no-store"
            assert resp.headers.get("X-Content-Type-Options") == "nosniff"
            assert "Knowledge graph observatory" in resp.read().decode("utf-8")

        with urllib.request.urlopen(url + "graph.json", timeout=5) as resp:
            assert resp.status == 200
            assert "application/json" in resp.headers.get("Content-Type", "")
            assert json.loads(resp.read().decode("utf-8")) == {"nodes": [], "links": []}

        for blocked in (".env", "data/corpus.db", "../pyproject.toml", "does_not_exist"):
            with pytest.raises(urllib.error.HTTPError) as exc_info:
                urllib.request.urlopen(url + blocked, timeout=5)
            assert exc_info.value.code == 404
    finally:
        server.shutdown()
        server.server_close()


def test_cli_export_and_serve_invokes_browser_and_handles_missing_db(tmp_path: Path) -> None:
    db_path = tmp_path / "cli.db"
    out_path = tmp_path / "graph.json"
    kg = KnowledgeGraph()
    kg.add_triple(Triple("Graph", "stores", "Nodes"))
    kg.save(db_path)

    opened_urls: list[str] = []
    summary = export_and_serve(
        db_path=db_path,
        output_path=out_path,
        open_browser=True,
        browser_opener=lambda u: opened_urls.append(u) or True,
        quiet=True,
        serve_seconds=0.05,
    )
    assert summary.nodes == 2
    assert summary.links == 1
    assert out_path.is_file()
    assert len(opened_urls) == 1
    assert opened_urls[0].startswith("http://127.0.0.1:")

    assert main([str(tmp_path / "no_such.db"), "--no-browser"]) == 1


def test_gitignore_ignores_graph_json() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / ".gitignore").read_text(encoding="utf-8").splitlines()
    ]
    assert "graph.json" in lines


@pytest.mark.skipif(not REAL_CORPUS_DB.is_file(), reason="data/corpus.db not present")
def test_real_corpus_db_copy_export_and_localhost_fetch(tmp_path: Path) -> None:
    db_copy = tmp_path / "corpus_copy.db"
    shutil.copy2(REAL_CORPUS_DB, db_copy)
    out_json = tmp_path / "graph.json"

    orig_before = _sha256(REAL_CORPUS_DB)
    copy_before = _sha256(db_copy)

    summary = export_graph_json(db_path=db_copy, output_path=out_json)

    assert _sha256(db_copy) == copy_before
    assert _sha256(REAL_CORPUS_DB) == orig_before

    with sqlite3.connect(db_copy.as_uri() + "?mode=ro", uri=True) as con:
        expected_nodes = con.execute("SELECT count(*) FROM nodes").fetchone()[0]
        expected_edges = con.execute("SELECT count(*) FROM edges").fetchone()[0]

    assert summary.nodes == expected_nodes
    assert summary.links == expected_edges
    assert summary.skipped_edges == 0

    server, url = start_viewer_server(out_json, quiet=True)
    import threading

    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        with urllib.request.urlopen(url + "graph.json", timeout=10) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        node_ids = {n["id"] for n in payload["nodes"]}
        assert len(payload["nodes"]) == expected_nodes
        assert len(payload["links"]) == expected_edges
        assert all(link["source"] in node_ids and link["target"] in node_ids for link in payload["links"])
    finally:
        server.shutdown()
        server.server_close()
