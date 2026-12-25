#!/usr/bin/env python3
"""Export a knowledge-graph SQLite database (read-only) to graph.json."""

from __future__ import annotations

import argparse
import json
import math
import sqlite3
from pathlib import Path
from typing import Any


def strings(raw: Any) -> list[str]:
    """Decode a *_json column into a list of strings; bad values become []."""
    try:
        v = json.loads(raw) if raw else []
    except (ValueError, TypeError):
        return []
    v = v if isinstance(v, list) else [v]
    return [
        x if isinstance(x, str) else json.dumps(x, ensure_ascii=False)
        for x in v
        if x is not None
    ]


def num(x: Any) -> int | float | None:
    """Return finite numeric values, or None for booleans, NaN, inf, or non-numbers."""
    if isinstance(x, bool):
        return None
    return x if isinstance(x, (int, float)) and math.isfinite(x) else None


def export(db: str | Path, out: str | Path) -> tuple[int, int, int]:
    """Export nodes and edges from SQLite in strict read-only mode to JSON."""
    db_path = Path(db).resolve()
    out_path = Path(out).resolve()
    if db_path == out_path:
        raise ValueError("output must differ from the database")
    if not db_path.is_file():
        raise FileNotFoundError(f"Database file not found: {db_path}")

    con = sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only = ON")
        con.execute("BEGIN")  # one consistent snapshot for both tables
        nodes = [
            {"id": i, "label": l or i, "aliases": strings(a)}
            for i, l, a in con.execute("SELECT id,label,aliases_json FROM nodes")
        ]
        ids = {n["id"] for n in nodes}
        links, skipped = [], 0
        for s, r, t, w, c, st in con.execute(
            "SELECT source,relation,target,weight,confidence,source_texts_json FROM edges"
        ):
            if s not in ids or t not in ids:
                skipped += 1
                continue
            links.append(
                {
                    "source": s,
                    "target": t,
                    "relation": r or "",
                    "weight": num(w),
                    "confidence": num(c),
                    "sentences": strings(st),
                }
            )
    finally:
        con.close()

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"nodes": nodes, "links": links}, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(nodes), len(links), skipped


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("database")
    p.add_argument("-o", "--output", default="graph.json")
    a = p.parse_args()
    n, l, s = export(a.database, a.output)
    print(
        f"{n} nodes, {l} links written to {a.output}; {s} edges with missing endpoints skipped"
    )
