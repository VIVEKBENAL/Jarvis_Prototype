"""SQLite persistence layer for JARVIS knowledge graphs."""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .graph import (
    DEFAULT_ANTONYM_RELATIONS,
    DEFAULT_EXCLUSIVE_RELATIONS,
    GraphConfig,
    KnowledgeGraph,
)
from .models import (
    ConceptNode,
    ContradictionRecord,
    KnowledgeEdge,
    MergeRecord,
    Triple,
    from_utc_iso,
    to_utc_iso,
    utc_now,
)

SCHEMA_VERSION = 2
SUPPORTED_READ_VERSIONS = frozenset({1, SCHEMA_VERSION})

_SECRET_KEY_RE = re.compile(
    r"(api[_-]?key|secret|token|password|passwd|bearer|credential|private[_-]?key|access[_-]?key|(?:^|[_-])auth(?:orization)?(?:$|[_-]))",
    re.IGNORECASE,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS metadata (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
    id TEXT PRIMARY KEY,
    label TEXT NOT NULL,
    aliases_json TEXT NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    access_count INTEGER NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS edges (
    source TEXT NOT NULL,
    relation TEXT NOT NULL,
    target TEXT NOT NULL,
    weight REAL NOT NULL,
    confidence REAL NOT NULL,
    reinforcement_count INTEGER NOT NULL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    last_accessed TEXT NOT NULL,
    source_texts_json TEXT NOT NULL,
    contradiction_count INTEGER NOT NULL,
    metadata_json TEXT NOT NULL,
    PRIMARY KEY (source, relation, target),
    FOREIGN KEY (source) REFERENCES nodes(id) ON DELETE CASCADE,
    FOREIGN KEY (target) REFERENCES nodes(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_edges_source ON edges(source);
CREATE INDEX IF NOT EXISTS idx_edges_target ON edges(target);

CREATE TABLE IF NOT EXISTS contradictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    incoming_json TEXT NOT NULL,
    existing_source TEXT NOT NULL,
    existing_relation TEXT NOT NULL,
    existing_target TEXT NOT NULL,
    reason TEXT NOT NULL,
    resolution TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    merge_id TEXT
);

CREATE TABLE IF NOT EXISTS merges (
    merge_id TEXT PRIMARY KEY,
    seq INTEGER NOT NULL,
    source_id TEXT NOT NULL,
    target_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    score REAL,
    reason TEXT NOT NULL,
    drop_self_loops INTEGER NOT NULL,
    reverted INTEGER NOT NULL,
    reverted_at TEXT,
    payload_json TEXT NOT NULL
);
"""


def sanitize_config_dict(value: Any) -> Any:
    """Recursively strip API keys, tokens, passwords, and other secrets before saving."""
    if isinstance(value, dict):
        cleaned: dict[str, Any] = {}
        for k, v in value.items():
            key_str = str(k)
            if _SECRET_KEY_RE.search(key_str):
                continue
            cleaned[key_str] = sanitize_config_dict(v)
        return cleaned
    if isinstance(value, list):
        return [sanitize_config_dict(item) for item in value]
    if isinstance(value, tuple):
        return [sanitize_config_dict(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted(sanitize_config_dict(item) for item in value)
    return value


def serialize_graph_config(config: GraphConfig, extra: dict[str, Any] | None = None) -> str:
    """Serialize GraphConfig (and optional safe extra settings) with secret stripping."""
    payload: dict[str, Any] = {
        "initial_weight": config.initial_weight,
        "max_weight": config.max_weight,
        "min_weight": config.min_weight,
        "reinforce_delta": config.reinforce_delta,
        "query_reinforce_delta": config.query_reinforce_delta,
        "decay_factor": config.decay_factor,
        "contradiction_penalty": config.contradiction_penalty,
        "contradiction_policy": config.contradiction_policy,
        "exclusive_relations": sorted(config.exclusive_relations),
        "antonym_relations": dict(sorted(config.antonym_relations.items())),
    }
    if extra:
        payload["extra"] = extra
    return json.dumps(sanitize_config_dict(payload), sort_keys=True)


def deserialize_graph_config(raw_json: str | None) -> GraphConfig:
    """Reconstruct GraphConfig from stored JSON, falling back cleanly on missing keys."""
    if not raw_json:
        return GraphConfig()
    data = json.loads(raw_json)
    exclusive = data.get("exclusive_relations")
    antonyms = data.get("antonym_relations")
    return GraphConfig(
        initial_weight=float(data.get("initial_weight", 1.0)),
        max_weight=float(data.get("max_weight", 5.0)),
        min_weight=float(data.get("min_weight", 0.1)),
        reinforce_delta=float(data.get("reinforce_delta", 0.5)),
        query_reinforce_delta=float(data.get("query_reinforce_delta", 0.1)),
        decay_factor=float(data.get("decay_factor", 0.9)),
        contradiction_penalty=float(data.get("contradiction_penalty", 0.5)),
        contradiction_policy=str(data.get("contradiction_policy", "replace_weaker")),
        exclusive_relations=(
            frozenset(exclusive) if exclusive is not None else DEFAULT_EXCLUSIVE_RELATIONS
        ),
        antonym_relations=(
            dict(antonyms) if antonyms is not None else dict(DEFAULT_ANTONYM_RELATIONS)
        ),
    )


@dataclass(frozen=True)
class SaveStats:
    """Telemetry reporting what rows were persisted during a save operation."""

    mode: str
    nodes_upserted: int = 0
    nodes_deleted: int = 0
    edges_upserted: int = 0
    edges_deleted: int = 0
    contradictions_inserted: int = 0
    merges_upserted: int = 0


class SQLiteStorage:
    """Transactional SQLite storage backend with incremental row-level persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self._is_memory = str(db_path) == ":memory:"
        self.db_path = Path(db_path) if not self._is_memory else Path(":memory:")
        self._storage_id = (
            f"memory:{id(self)}" if self._is_memory else str(self.db_path.resolve())
        )
        self._conn: sqlite3.Connection | None = None

    @property
    def storage_id(self) -> str:
        """Canonical identifier distinguishing this database target."""
        return self._storage_id

    def _get_connection(self) -> sqlite3.Connection:
        if self._conn is None:
            if not self._is_memory:
                self.db_path.parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(
                ":memory:" if self._is_memory else str(self.db_path),
                isolation_level=None,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA foreign_keys = ON")
            self._conn = conn
        return self._conn

    def close(self) -> None:
        """Close the underlying SQLite connection if open."""
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> SQLiteStorage:
        self._get_connection()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()

    def _ensure_schema(self, conn: sqlite3.Connection) -> None:
        conn.executescript(_SCHEMA_SQL)
        cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(contradictions)").fetchall()
        }
        if "merge_id" not in cols:
            conn.execute("ALTER TABLE contradictions ADD COLUMN merge_id TEXT")

    def _has_existing_metadata(self, conn: sqlite3.Connection) -> bool:
        row = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='metadata'"
        ).fetchone()
        if row is None:
            return False
        ver = conn.execute(
            "SELECT value FROM metadata WHERE key = 'schema_version'"
        ).fetchone()
        return ver is not None

    def _upsert_metadata(
        self,
        conn: sqlite3.Connection,
        graph: KnowledgeGraph,
        extra_config: dict[str, Any] | None = None,
    ) -> None:
        entries = [
            ("schema_version", str(SCHEMA_VERSION)),
            ("graph_config", serialize_graph_config(graph.config, extra=extra_config)),
            ("updated_at_utc", to_utc_iso(utc_now())),
        ]
        conn.executemany(
            "INSERT INTO metadata (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            entries,
        )

    def _upsert_nodes(self, conn: sqlite3.Connection, nodes: list[ConceptNode]) -> int:
        if not nodes:
            return 0
        rows = [
            (
                node.id,
                node.label,
                json.dumps(sorted(node.aliases)),
                to_utc_iso(node.created_at),
                to_utc_iso(node.updated_at),
                int(node.access_count),
                json.dumps(sanitize_config_dict(node.metadata), sort_keys=True),
            )
            for node in nodes
        ]
        conn.executemany(
            """
            INSERT INTO nodes (
                id, label, aliases_json, created_at, updated_at, access_count, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                label = excluded.label,
                aliases_json = excluded.aliases_json,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at,
                access_count = excluded.access_count,
                metadata_json = excluded.metadata_json
            """,
            rows,
        )
        return len(rows)

    def _upsert_edges(self, conn: sqlite3.Connection, edges: list[KnowledgeEdge]) -> int:
        if not edges:
            return 0
        rows = [
            (
                edge.source,
                edge.relation,
                edge.target,
                float(edge.weight),
                float(edge.confidence),
                int(edge.reinforcement_count),
                to_utc_iso(edge.created_at),
                to_utc_iso(edge.updated_at),
                to_utc_iso(edge.last_accessed),
                json.dumps(edge.source_texts),
                int(edge.contradiction_count),
                json.dumps(sanitize_config_dict(edge.metadata), sort_keys=True),
            )
            for edge in edges
        ]
        conn.executemany(
            """
            INSERT INTO edges (
                source, relation, target, weight, confidence, reinforcement_count,
                created_at, updated_at, last_accessed, source_texts_json,
                contradiction_count, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(source, relation, target) DO UPDATE SET
                weight = excluded.weight,
                confidence = excluded.confidence,
                reinforcement_count = excluded.reinforcement_count,
                created_at = excluded.created_at,
                updated_at = excluded.updated_at,
                last_accessed = excluded.last_accessed,
                source_texts_json = excluded.source_texts_json,
                contradiction_count = excluded.contradiction_count,
                metadata_json = excluded.metadata_json
            """,
            rows,
        )
        return len(rows)

    def _insert_contradictions(
        self, conn: sqlite3.Connection, records: list[ContradictionRecord]
    ) -> int:
        if not records:
            return 0
        rows = [
            (
                json.dumps(
                    {
                        "subject": rec.incoming.subject,
                        "relation": rec.incoming.relation,
                        "object": rec.incoming.object,
                        "confidence": rec.incoming.confidence,
                        "source_text": rec.incoming.source_text,
                        "negated": rec.incoming.negated,
                    },
                    sort_keys=True,
                ),
                rec.existing_edge_key[0],
                rec.existing_edge_key[1],
                rec.existing_edge_key[2],
                rec.reason,
                rec.resolution,
                to_utc_iso(rec.timestamp),
                rec.merge_id,
            )
            for rec in records
        ]
        conn.executemany(
            """
            INSERT INTO contradictions (
                incoming_json, existing_source, existing_relation, existing_target,
                reason, resolution, timestamp, merge_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            rows,
        )
        return len(rows)

    def _upsert_merges(
        self, conn: sqlite3.Connection, indexed_merges: list[tuple[int, MergeRecord]]
    ) -> int:
        if not indexed_merges:
            return 0
        rows = [
            (
                rec.merge_id,
                seq,
                rec.source_id,
                rec.target_id,
                to_utc_iso(rec.timestamp),
                rec.score,
                rec.reason,
                1 if rec.drop_self_loops else 0,
                1 if rec.reverted else 0,
                to_utc_iso(rec.reverted_at) if rec.reverted_at is not None else None,
                json.dumps(
                    sanitize_config_dict(
                        {
                            "source_node_snapshot": rec.source_node_snapshot,
                            "target_node_snapshot": rec.target_node_snapshot,
                            "removed_edges_snapshot": rec.removed_edges_snapshot,
                            "modified_edges_before": rec.modified_edges_before,
                            "created_edge_keys": [list(k) for k in rec.created_edge_keys],
                            "self_loops_dropped": [list(k) for k in rec.self_loops_dropped],
                            "conflicts_detected": rec.conflicts_detected,
                        }
                    ),
                    sort_keys=True,
                ),
            )
            for seq, rec in indexed_merges
        ]
        conn.executemany(
            """
            INSERT INTO merges (
                merge_id, seq, source_id, target_id, timestamp, score, reason,
                drop_self_loops, reverted, reverted_at, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(merge_id) DO UPDATE SET
                seq = excluded.seq,
                reverted = excluded.reverted,
                reverted_at = excluded.reverted_at,
                payload_json = excluded.payload_json
            """,
            rows,
        )
        return len(rows)

    def save(
        self,
        graph: KnowledgeGraph,
        incremental: bool = True,
        extra_config: dict[str, Any] | None = None,
    ) -> SaveStats:
        """Persist graph state atomically, writing only changed rows when incremental."""
        conn = self._get_connection()
        self._ensure_schema(conn)

        can_incremental = (
            incremental
            and graph._sync_origin == self._storage_id
            and self._has_existing_metadata(conn)
        )

        if can_incremental and not graph.is_dirty and extra_config is None:
            return SaveStats(mode="noop")

        conn.execute("BEGIN IMMEDIATE")
        try:
            if not can_incremental:
                conn.execute("DELETE FROM edges")
                conn.execute("DELETE FROM nodes")
                conn.execute("DELETE FROM contradictions")
                conn.execute("DELETE FROM merges")
                nodes_up = self._upsert_nodes(conn, list(graph.nodes.values()))
                edges_up = self._upsert_edges(conn, list(graph.edges.values()))
                contras = self._insert_contradictions(conn, list(graph.contradictions))
                merges_up = self._upsert_merges(
                    conn, list(enumerate(graph.merge_history))
                )
                self._upsert_metadata(conn, graph, extra_config=extra_config)
                stats = SaveStats(
                    mode="full",
                    nodes_upserted=nodes_up,
                    edges_upserted=edges_up,
                    contradictions_inserted=contras,
                    merges_upserted=merges_up,
                )
            else:
                edges_del = 0
                if graph._deleted_edges:
                    edge_keys = list(graph._deleted_edges)
                    conn.executemany(
                        "DELETE FROM edges WHERE source = ? AND relation = ? AND target = ?",
                        edge_keys,
                    )
                    edges_del = len(edge_keys)

                nodes_del = 0
                if graph._deleted_nodes:
                    node_keys = [(nid,) for nid in graph._deleted_nodes]
                    conn.executemany("DELETE FROM nodes WHERE id = ?", node_keys)
                    nodes_del = len(node_keys)

                if graph._deleted_contradiction_merge_ids:
                    conn.executemany(
                        "DELETE FROM contradictions WHERE merge_id = ?",
                        [(mid,) for mid in graph._deleted_contradiction_merge_ids],
                    )

                dirty_nodes = [
                    graph.nodes[nid] for nid in graph._dirty_nodes if nid in graph.nodes
                ]
                dirty_edges = [
                    graph.edges[key] for key in graph._dirty_edges if key in graph.edges
                ]
                new_contras = graph.contradictions[graph._persisted_contradiction_count :]
                dirty_merges = [
                    (seq, rec)
                    for seq, rec in enumerate(graph.merge_history)
                    if rec.merge_id in graph._dirty_merges
                ]

                nodes_up = self._upsert_nodes(conn, dirty_nodes)
                edges_up = self._upsert_edges(conn, dirty_edges)
                contras = self._insert_contradictions(conn, new_contras)
                merges_up = self._upsert_merges(conn, dirty_merges)
                self._upsert_metadata(conn, graph, extra_config=extra_config)
                stats = SaveStats(
                    mode="incremental",
                    nodes_upserted=nodes_up,
                    nodes_deleted=nodes_del,
                    edges_upserted=edges_up,
                    edges_deleted=edges_del,
                    contradictions_inserted=contras,
                    merges_upserted=merges_up,
                )

            conn.execute("COMMIT")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK")
            raise

        graph.mark_clean(sync_origin=self._storage_id)
        return stats

    def load(self) -> KnowledgeGraph:
        """Load a KnowledgeGraph from SQLite, preserving weights, aliases, merges, and UTC times."""
        if not self._is_memory and not self.db_path.exists():
            raise FileNotFoundError(f"SQLite database not found: {self.db_path}")

        conn = self._get_connection()
        if not self._has_existing_metadata(conn):
            raise ValueError(f"Database {self.db_path} does not contain JARVIS schema metadata")

        meta_rows = {
            row["key"]: row["value"]
            for row in conn.execute("SELECT key, value FROM metadata").fetchall()
        }
        version_str = meta_rows.get("schema_version")
        if version_str is None:
            raise ValueError("Missing schema_version in database metadata")
        version = int(version_str)
        if version not in SUPPORTED_READ_VERSIONS:
            raise ValueError(
                f"Unsupported JARVIS schema_version {version}; expected {SCHEMA_VERSION}"
            )

        config = deserialize_graph_config(meta_rows.get("graph_config"))
        graph = KnowledgeGraph(config=config)

        for row in conn.execute("SELECT * FROM nodes").fetchall():
            node = ConceptNode(
                id=row["id"],
                label=row["label"],
                aliases=set(json.loads(row["aliases_json"])),
                created_at=from_utc_iso(row["created_at"]),
                updated_at=from_utc_iso(row["updated_at"]),
                access_count=int(row["access_count"]),
                metadata=json.loads(row["metadata_json"]),
            )
            graph.restore_node(node)

        for row in conn.execute("SELECT * FROM edges").fetchall():
            edge = KnowledgeEdge(
                source=row["source"],
                relation=row["relation"],
                target=row["target"],
                weight=float(row["weight"]),
                confidence=float(row["confidence"]),
                reinforcement_count=int(row["reinforcement_count"]),
                created_at=from_utc_iso(row["created_at"]),
                updated_at=from_utc_iso(row["updated_at"]),
                last_accessed=from_utc_iso(row["last_accessed"]),
                source_texts=json.loads(row["source_texts_json"]),
                contradiction_count=int(row["contradiction_count"]),
                metadata=json.loads(row["metadata_json"]),
            )
            graph.restore_edge(edge)

        contra_cols = {
            row["name"]
            for row in conn.execute("PRAGMA table_info(contradictions)").fetchall()
        }
        has_merge_id = "merge_id" in contra_cols
        for row in conn.execute("SELECT * FROM contradictions ORDER BY id ASC").fetchall():
            inc = json.loads(row["incoming_json"])
            graph.contradictions.append(
                ContradictionRecord(
                    incoming=Triple(
                        subject=inc["subject"],
                        relation=inc["relation"],
                        object=inc["object"],
                        confidence=float(inc.get("confidence", 1.0)),
                        source_text=inc.get("source_text", ""),
                        negated=bool(inc.get("negated", False)),
                    ),
                    existing_edge_key=(
                        row["existing_source"],
                        row["existing_relation"],
                        row["existing_target"],
                    ),
                    reason=row["reason"],
                    resolution=row["resolution"],
                    timestamp=from_utc_iso(row["timestamp"]),
                    merge_id=row["merge_id"] if has_merge_id else None,
                )
            )

        has_merges_table = (
            conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='merges'"
            ).fetchone()
            is not None
        )
        if has_merges_table:
            for row in conn.execute("SELECT * FROM merges ORDER BY seq ASC").fetchall():
                payload = json.loads(row["payload_json"])
                graph.restore_merge(
                    MergeRecord(
                        merge_id=row["merge_id"],
                        source_id=row["source_id"],
                        target_id=row["target_id"],
                        timestamp=from_utc_iso(row["timestamp"]),
                        score=float(row["score"]) if row["score"] is not None else None,
                        reason=row["reason"],
                        drop_self_loops=bool(row["drop_self_loops"]),
                        reverted=bool(row["reverted"]),
                        reverted_at=(
                            from_utc_iso(row["reverted_at"])
                            if row["reverted_at"] is not None
                            else None
                        ),
                        source_node_snapshot=payload.get("source_node_snapshot", {}),
                        target_node_snapshot=payload.get("target_node_snapshot", {}),
                        removed_edges_snapshot=payload.get("removed_edges_snapshot", []),
                        modified_edges_before=payload.get("modified_edges_before", []),
                        created_edge_keys=[
                            tuple(k) for k in payload.get("created_edge_keys", [])
                        ],
                        self_loops_dropped=[
                            tuple(k) for k in payload.get("self_loops_dropped", [])
                        ],
                        conflicts_detected=payload.get("conflicts_detected", []),
                    )
                )

        graph.mark_clean(sync_origin=self._storage_id)
        return graph

    def read_metadata(self) -> dict[str, str]:
        """Return raw metadata key-value pairs stored in the SQLite database."""
        conn = self._get_connection()
        if not self._has_existing_metadata(conn):
            return {}
        return {
            row["key"]: row["value"]
            for row in conn.execute("SELECT key, value FROM metadata").fetchall()
        }
