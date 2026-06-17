"""Read access to the ingested terminology map — the data layer behind the agent tool.

``load_entries`` returns the whole map (it's small, static reference data scanned in one pass),
which ``Standardizer`` compiles into its matching rules.
"""
from __future__ import annotations

import os

import psycopg


def load_entries(database_url: str | None = None) -> list[dict]:
    database_url = database_url or os.environ["DATABASE_URL"]
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            "SELECT term, standard, category, is_pattern, case_sensitive "
            "FROM terminology_map ORDER BY id"
        ).fetchall()
    return [
        {
            "term": term,
            "standard": standard,
            "category": category,
            "is_pattern": is_pattern,
            "case_sensitive": case_sensitive,
        }
        for term, standard, category, is_pattern, case_sensitive in rows
    ]
