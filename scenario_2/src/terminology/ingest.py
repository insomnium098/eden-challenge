"""Parse terminology.yaml into the ``terminology_map`` table.

The YAML has two sections — ``terms`` (static term -> standard) and ``patterns`` (regex rules
with a capture group). Both normalise to the same row shape; ``is_pattern`` distinguishes them.
``parse_terminology`` is pure (no DB) so it can be unit-tested on the real file.
"""
from __future__ import annotations

from pathlib import Path

import yaml


def parse_terminology(path: str | Path) -> list[dict]:
    """Read terminology.yaml -> ``[{term, standard, category, is_pattern, case_sensitive}, ...]``."""
    with open(path) as f:
        data = yaml.safe_load(f) or {}

    rows: list[dict] = []
    for entry in data.get("terms", []) or []:
        rows.append(
            {
                "term": str(entry["term"]),
                "standard": str(entry["standard"]),
                "category": entry.get("category"),
                "is_pattern": False,
                "case_sensitive": bool(entry.get("case_sensitive", False)),
            }
        )
    for entry in data.get("patterns", []) or []:
        rows.append(
            {
                "term": str(entry["pattern"]),
                "standard": str(entry["standard"]),
                "category": entry.get("category"),
                "is_pattern": True,
                "case_sensitive": bool(entry.get("case_sensitive", False)),
            }
        )
    return rows


def load_into_db(database_url: str, rows: list[dict], schema_sql: str | None = None) -> int:
    """(Re)create the table and bulk-load ``rows``. Idempotent: truncates first."""
    import psycopg

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            if schema_sql:
                cur.execute(schema_sql)
            cur.execute("TRUNCATE terminology_map RESTART IDENTITY")
            cur.executemany(
                "INSERT INTO terminology_map (term, standard, category, is_pattern, case_sensitive) "
                "VALUES (%(term)s, %(standard)s, %(category)s, %(is_pattern)s, %(case_sensitive)s)",
                rows,
            )
        conn.commit()
    return len(rows)
