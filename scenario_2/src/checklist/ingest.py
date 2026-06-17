"""Parse the PriMock57 ``consultation_checklists`` spreadsheets into Postgres.

Each ``Day N Consultation M - Checklist.xlsx`` has, on its first sheet, a header row
that labels the checklist item column ``CHECKLIST`` with the criticality tag in the
next column (values ``c`` / ``nc`` / ``i``). Later ``Note 1`` / ``Note 2`` columns are
note-scoring data and are ignored.

Parsing rules (kept deliberately small and pure so they can be unit-tested on a real
file without a database):
- Locate **every** column whose header is ``CHECKLIST``; that column is the item, the
  column to its right is the tag. Each pair is ingested and stamped with a 1-based
  ``column_index`` (in practice only ``day1_consultation01`` carries a second checklist
  column; the rest have one, followed by ``Note 1`` / ``Note 2`` scoring columns we skip).
- ``c|nc|i`` -> ``critical|non_critical|irrelevant``.
- A row with item text but a blank/unknown tag is a **section header** (e.g. ``PC/HPC``);
  it sets the running ``section`` for the items beneath it (tracked per checklist column).
- Rows with no item text are skipped.
"""
from __future__ import annotations

from pathlib import Path

import openpyxl

from src import primock_io

TAG_MAP = {"c": "critical", "nc": "non_critical", "i": "irrelevant"}


def _cell(value) -> str:
    return "" if value is None else str(value).strip()


def _find_checklist_column_pairs(header: tuple) -> list[tuple[int, int]]:
    """Return [(item_col, tag_col), ...] 0-based for every ``CHECKLIST`` column."""
    pairs = []
    for i, val in enumerate(header):
        if _cell(val).upper() == "CHECKLIST" and i + 1 < len(header):
            pairs.append((i, i + 1))
    return pairs


def parse_checklist(path: str | Path) -> list[dict]:
    """Parse one xlsx into ``[{section, item_text, tag, raw_tag, column_index}, ...]``.

    Pure (no DB). Parses every ``CHECKLIST`` column-pair; ``column_index`` is 1-based.
    """
    wb = openpyxl.load_workbook(path, read_only=True, data_only=True)
    try:
        ws = wb.worksheets[0]
        rows = list(ws.iter_rows(values_only=True))
    finally:
        wb.close()
    if not rows:
        return []

    out: list[dict] = []
    for col_index, (item_col, tag_col) in enumerate(_find_checklist_column_pairs(rows[0]), start=1):
        section = ""
        for row in rows[1:]:
            item = _cell(row[item_col]) if item_col < len(row) else ""
            if not item:
                continue
            raw_tag = _cell(row[tag_col]) if tag_col < len(row) else ""
            tag = TAG_MAP.get(raw_tag.lower())
            if tag is None:
                # Item text with no recognised tag -> treat as a section header.
                section = item
                continue
            out.append(
                {
                    "section": section,
                    "item_text": item,
                    "tag": tag,
                    "raw_tag": raw_tag,
                    "column_index": col_index,
                }
            )
    return out


def collect_rows(primock_root: str | Path, annotators=("clinician_1", "clinician_2")) -> list[dict]:
    """Parse every checklist file across the given annotator folders into DB-ready rows."""
    rows: list[dict] = []
    for annotator in annotators:
        for cid, path in primock_io.iter_checklist_files(primock_root, annotator):
            for r in parse_checklist(path):
                rows.append({"consultation_id": cid, "annotator": annotator, **r})
    return rows


def load_into_db(database_url: str, rows: list[dict], schema_sql: str | None = None) -> int:
    """(Re)create the table and bulk-load ``rows``. Idempotent: truncates first."""
    import psycopg

    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            if schema_sql:
                cur.execute(schema_sql)
            cur.execute("TRUNCATE checklist_items RESTART IDENTITY")
            cur.executemany(
                "INSERT INTO checklist_items "
                "(consultation_id, annotator, section, item_text, tag, raw_tag, column_index) "
                "VALUES (%(consultation_id)s, %(annotator)s, %(section)s, "
                "%(item_text)s, %(tag)s, %(raw_tag)s, %(column_index)s)",
                rows,
            )
        conn.commit()
    return len(rows)
