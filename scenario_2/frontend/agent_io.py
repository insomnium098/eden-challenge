"""Bridge between the Dash UI and scenario_2's agent / Postgres / saved notes.

Everything the frontend needs from scenario_2 is funnelled through here so ``app.py`` stays
pure UI. We import scenario_2's own entry points (no duplicated logic) and invoke the compiled
LangGraph directly so we can surface the *message log* (tool calls + results), which the
convenience ``run_consultation`` wrapper discards.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

import psycopg
from langchain_core.messages import HumanMessage

from src import primock_io
from src.agent.graph import INITIAL_TEMPLATE, build_agent
from src.agent.run import load_transcript
from src.config import load_config
from src.eval import evaluate as eval_evaluate
from src.eval import store as eval_store

# The tables exposed in the Database tab, in order (the three tool-backing tables plus the
# evaluation results written by the eval stage / live runs).
TABLES = ("checklist_items", "patient_records", "terminology_map", "note_evaluations")

# Columns to hide from the table viewer (kept for ordering in SQL, dropped from the output).
HIDDEN_COLUMNS = {"column_index"}

cfg = load_config()

# A ChatAnthropic for the live-run evaluation (judge + fact alignment). Only built when a key is
# present; without it, live evaluations fall back to ROUGE + coverage only.
EVAL_LLM = eval_store.build_llm(cfg) if os.environ.get("ANTHROPIC_API_KEY") else None

# Compile the agent once at import. Guarded: a missing ANTHROPIC_API_KEY (or any build error)
# must not take down the whole UI — the DB and Notes tabs work without the agent.
try:
    AGENT = build_agent(cfg)
    AGENT_ERROR: str | None = None
except Exception as exc:  # noqa: BLE001 - surfaced to the user, not swallowed
    AGENT = None
    AGENT_ERROR = f"{type(exc).__name__}: {exc}"


# --- consultations & transcripts ------------------------------------------- #
def consultation_ids() -> list[str]:
    """All PriMock57 consultation ids (empty list if the dataset isn't mounted)."""
    try:
        return primock_io.consultation_ids(cfg.primock_root)
    except Exception:  # noqa: BLE001
        return []


def transcript_for(cid: str) -> str | None:
    """The configured (ASR or ground-truth) transcript for a consultation, if present."""
    try:
        return load_transcript(cfg, cid)
    except Exception:  # noqa: BLE001
        return None


# --- running the agent (with the message trace) ---------------------------- #
def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


def run_agent_traced(cid: str, transcript: str) -> dict:
    """Invoke the compiled agent and return both the final note and a UI-friendly trace.

    Returns ``{"final": <EnrichedNote dict>, "steps": [ {kind, title, body}, ... ]}``.
    ``kind`` is one of ``agent`` | ``tool_call`` | ``tool_result`` so the UI can colour each
    bubble. Raises ``RuntimeError`` if the agent could not be built (e.g. no API key).
    """
    if AGENT is None:
        raise RuntimeError(AGENT_ERROR or "agent unavailable")

    state = AGENT.invoke(
        {
            "consultation_id": cid,
            "transcript": transcript,
            "messages": [HumanMessage(content=INITIAL_TEMPLATE.format(cid=cid, transcript=transcript))],
            "final": None,
        }
    )

    steps: list[dict] = []
    for msg in state["messages"]:
        kind = getattr(msg, "type", None)
        if kind == "ai":
            text = _text(msg.content).strip()
            if text:
                steps.append({"kind": "agent", "title": "Agent", "body": text})
            for call in getattr(msg, "tool_calls", None) or []:
                args = call.get("args", {})
                steps.append(
                    {
                        "kind": "tool_call",
                        "title": f"→ calls {call.get('name', 'tool')}",
                        "body": json.dumps(args, indent=2) if args else "(no arguments)",
                    }
                )
        elif kind == "tool":
            steps.append(
                {
                    "kind": "tool_result",
                    "title": f"← {getattr(msg, 'name', 'tool')} result",
                    "body": _pretty(_text(msg.content)),
                }
            )

    return {"final": state.get("final"), "steps": steps}


def _pretty(content: str) -> str:
    """Pretty-print a tool result that is (usually) a JSON string; pass through otherwise."""
    try:
        return json.dumps(json.loads(content), indent=2)
    except (json.JSONDecodeError, TypeError):
        return content


# --- saved notes on disk --------------------------------------------------- #
def note_files() -> list[str]:
    """Consultation ids that have a saved note in ``data/agent_notes/``."""
    notes_dir = cfg.notes_dir
    if not notes_dir.exists():
        return []
    return sorted(p.stem for p in notes_dir.glob("*.json"))


def load_note(cid: str) -> dict | None:
    path: Path = cfg.notes_dir / f"{cid}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


# --- Postgres table viewer ------------------------------------------------- #
def query_table(name: str, cid_filter: str | None = None, limit: int = 500) -> dict:
    """Return ``{columns: [...], rows: [[...], ...]}`` for a whitelisted table.

    ``cid_filter`` narrows on ``consultation_id`` (substring, case-insensitive) when the table
    has that column. JSONB / list / dict cells are rendered as compact JSON text.
    """
    if name not in TABLES:
        raise ValueError(f"unknown table: {name}")

    sql = f"SELECT * FROM {name}"  # noqa: S608 - name is whitelisted above
    params: list[Any] = []
    if cid_filter:
        sql += " WHERE consultation_id ILIKE %s"
        params.append(f"%{cid_filter}%")
    if name == "checklist_items":
        sql += " ORDER BY consultation_id, column_index, id"
    elif name == "terminology_map":
        sql += " ORDER BY id"
    else:
        sql += " ORDER BY consultation_id"
    sql += f" LIMIT {int(limit)}"

    with psycopg.connect(cfg.database_url) as conn:
        cur = conn.execute(sql, params)
        columns = [d.name for d in cur.description]
        raw = cur.fetchall()

    keep = [i for i, c in enumerate(columns) if c not in HIDDEN_COLUMNS]
    columns = [columns[i] for i in keep]
    rows = [[_cell(row[i]) for i in keep] for row in raw]
    return {"columns": columns, "rows": rows}


def _cell(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, dict)):
        return json.dumps(value, ensure_ascii=False)
    return str(value)


# --- evaluation vs scenario_1 ---------------------------------------------- #
def load_evaluations() -> list[dict]:
    """All ``note_evaluations`` rows as dicts (empty list on any error / no table)."""
    try:
        return eval_store.get_evaluations(cfg.database_url)
    except Exception:  # noqa: BLE001
        return []


def load_wer() -> dict | None:
    """scenario_1's ASR WER report, written by the eval stage (None if not generated yet).

    Reads ``data/reports/wer_report.json`` (scenario_2's own writable output, shared with the
    eval container) — ``{"summary": {...}, "per_consultation": [...]}``.
    """
    try:
        path = cfg.reports_dir / "wer_report.json"
        if not path.exists():
            return None
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001
        return None


def evaluate_and_store(cid: str, note: dict) -> dict | None:
    """Score one enriched note against scenario_1 and upsert it. Returns the row (or None).

    Guarded so a failure here never breaks a live agent run; uses the LLM judge when a key is
    available, otherwise ROUGE + coverage only.
    """
    try:
        row = eval_evaluate.evaluate_note(cfg, cid, note, llm=EVAL_LLM)
        eval_store.upsert_evaluation(cfg.database_url, row)
        return row
    except Exception:  # noqa: BLE001
        return None
