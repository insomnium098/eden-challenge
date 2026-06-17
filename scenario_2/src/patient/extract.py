"""Build the mock patient record by LLM-extracting prior context from a consultation note.

This is the *ingestion-time* half of the patient-record tool: for each consultation we read
the PriMock57 ground-truth note (``notes/{cid}.json``) and extract a structured, strictly
grounded record (demographics + pre-existing PMH/DH/allergies). Results are cached to a JSON
file so re-running ingestion is free; only uncached consultations hit the LLM.

Grounding policy (confirmed design decision): extract only what the note states or clearly
implies; leave unknown fields empty. Never fabricate clinical facts — an invented allergy or
condition would be trusted downstream by the agent.
"""
from __future__ import annotations

import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from src import primock_io
from src.llm import make_llm
from src.patient.schema import PatientRecord

SOURCE = "note_extraction"

EXTRACT_SYSTEM = """\
You build a mock PRIOR patient record from a primary-care consultation note. Extract only the \
patient's pre-existing context: demographics (age, sex, occupation, living situation), prior \
conditions (past medical history / PMH), regular medications (drug history / DH) and known \
allergies.

Rules:
- Extract ONLY what the note states or clearly implies. Do NOT invent anything. If a field is \
not stated, leave it empty ('' or []).
- This is PRIOR context: exclude today's new diagnosis/impression and the management plan. For \
example, if the note says "Imp: gastroenteritis", that is today's diagnosis, NOT a prior \
condition; but "PMH: Asthma" IS a prior condition.
- Medications means the patient's regular/current medications (DH), not drugs newly started in \
today's plan.
- Allergies: only list explicitly documented allergies; otherwise []."""

EXTRACT_TEMPLATE = """\
Consultation id: {cid}

Consultation note:
{note_text}

Extract the prior patient record."""


def note_source_text(note: dict) -> str:
    """Join the note fields the extractor reads (pure; no I/O)."""
    parts = []
    pc = (note.get("presenting_complaint") or "").strip()
    body = (note.get("note") or "").strip()
    if pc:
        parts.append(f"Presenting complaint: {pc}")
    if body:
        parts.append(body)
    return "\n\n".join(parts)


def extract_record(structured_llm, cid: str, note: dict) -> dict:
    """One structured-output call -> a DB-ready record dict (consultation_id + source stamped)."""
    human = HumanMessage(content=EXTRACT_TEMPLATE.format(cid=cid, note_text=note_source_text(note)))
    record: PatientRecord = structured_llm.invoke([SystemMessage(content=EXTRACT_SYSTEM), human])
    data = record.model_dump()
    data["consultation_id"] = cid  # never trust the model for the key
    data["source"] = SOURCE
    return data


def _load_cache(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    try:
        items = json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}
    return {r["consultation_id"]: r for r in items if r.get("consultation_id")}


def extract_all(cfg, ids: list[str], refresh: bool = False) -> list[dict]:
    """Extract records for ``ids``, using/refreshing the on-disk cache. Returns them in id order.

    Only consultations missing from the cache (or all of them when ``refresh``) hit the LLM.
    """
    cache_path = Path(cfg.patient_records_cache)
    cache = {} if refresh else _load_cache(cache_path)

    todo = [cid for cid in ids if cid not in cache]
    if todo:
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        structured_llm = make_llm(cfg).with_structured_output(PatientRecord)
        for i, cid in enumerate(todo, 1):
            note = primock_io.load_note(cfg.primock_root, cid)
            print(f"[patient] extracting {cid} ({i}/{len(todo)})...", flush=True)
            cache[cid] = extract_record(structured_llm, cid, note)
            # Persist after each record so a mid-run failure keeps progress (resumable).
            cache_path.write_text(json.dumps(list(cache.values()), indent=2))

    return [cache[cid] for cid in ids if cid in cache]


_COLUMNS = (
    "consultation_id", "age", "sex", "occupation", "living_situation",
    "prior_conditions", "medications", "allergies", "context_notes", "source",
)
_JSON_FIELDS = ("prior_conditions", "medications", "allergies")


def load_into_db(database_url: str, records: list[dict], schema_sql: str | None = None) -> int:
    """(Re)create the table and bulk-load ``records``. Idempotent: truncates first."""
    import psycopg
    from psycopg.types.json import Json

    rows = [
        {**{c: r.get(c) for c in _COLUMNS}, **{f: Json(r.get(f) or []) for f in _JSON_FIELDS}}
        for r in records
    ]
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            if schema_sql:
                cur.execute(schema_sql)
            cur.execute("TRUNCATE patient_records")
            cur.executemany(
                "INSERT INTO patient_records "
                "(consultation_id, age, sex, occupation, living_situation, "
                "prior_conditions, medications, allergies, context_notes, source) "
                "VALUES (%(consultation_id)s, %(age)s, %(sex)s, %(occupation)s, "
                "%(living_situation)s, %(prior_conditions)s, %(medications)s, %(allergies)s, "
                "%(context_notes)s, %(source)s)",
                rows,
            )
        conn.commit()
    return len(rows)
