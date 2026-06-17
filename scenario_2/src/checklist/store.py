"""Read access to the ingested checklist — the data layer behind the agent tool.

``get_checklist`` is the single query the LangGraph tool wraps: given a consultation id
it returns the checklist items grouped by criticality, or ``available=False`` when the
consultation has no checklist (only 20 of 57 do), so the agent can say so honestly
instead of inventing coverage.
"""
from __future__ import annotations

import os

import psycopg

_TAGS = ("critical", "non_critical", "irrelevant")


def get_checklist(
    consultation_id: str,
    annotator: str = "clinician_1",
    database_url: str | None = None,
) -> dict:
    database_url = database_url or os.environ["DATABASE_URL"]
    with psycopg.connect(database_url) as conn:
        rows = conn.execute(
            "SELECT item_text, tag, section, column_index FROM checklist_items "
            "WHERE consultation_id = %s AND annotator = %s ORDER BY column_index, id",
            (consultation_id, annotator),
        ).fetchall()

    grouped: dict[str, list[dict]] = {t: [] for t in _TAGS}
    for item_text, tag, section, column_index in rows:
        grouped[tag].append({"item": item_text, "section": section, "column": column_index})

    return {
        "consultation_id": consultation_id,
        "annotator": annotator,
        "available": bool(rows),
        "checklist_columns": sorted({r[3] for r in rows}),  # >1 when a sheet has a second checklist
        "counts": {t: len(grouped[t]) for t in _TAGS},
        **grouped,
    }
