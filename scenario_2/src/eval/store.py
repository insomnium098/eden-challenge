"""Postgres persistence for note evaluations + the shared LLM builder.

``note_evaluations`` is upsertable (one row per consultation). The table DDL is also kept here
(``CREATE TABLE IF NOT EXISTS`` + ``ALTER … IF [NOT] EXISTS`` migrations) so eval works against
pre-existing Postgres volumes whose initdb predated the table or an earlier column set —
``db/schema.sql`` only runs on a fresh volume.

Scoring model: deterministic terminology counts + ROUGE, plus a pairwise judge that scores both
notes 0-100 on enrichment-aware dimensions and a 0-100 ``*_composite`` headline.
"""
from __future__ import annotations

from typing import Any

import psycopg
from psycopg.types.json import Json

from src.llm import make_llm

# Columns written on upsert, in order. ``evaluated_at`` is set to now() in the statement.
COLUMNS = [
    "consultation_id", "transcript_source", "model",
    "s2_rouge1", "s2_rouge2", "s2_rougel",
    "s1_nonstandard_terms", "s2_nonstandard_terms",
    "s1_cov", "s1_complete", "s1_enrich", "s1_term", "s1_safety", "s1_overall", "s1_composite",
    "s2_cov", "s2_complete", "s2_enrich", "s2_term", "s2_safety", "s2_overall", "s2_composite",
    "pw_winner", "pw_winner_cov", "pw_winner_complete", "pw_winner_enrich",
    "pw_winner_term", "pw_winner_safety", "pw_margin",
    "pairwise_detail", "llm_scored",
    "n_critical", "n_covered", "coverage_pct", "n_gaps", "n_safety_flags", "n_terminology_subs",
]

_CREATE = """
CREATE TABLE IF NOT EXISTS note_evaluations (
    consultation_id         TEXT PRIMARY KEY,
    transcript_source       TEXT,
    model                   TEXT,
    s2_rouge1 REAL, s2_rouge2 REAL, s2_rougel REAL,
    s1_nonstandard_terms INT, s2_nonstandard_terms INT,
    s1_cov REAL, s1_complete REAL, s1_enrich REAL, s1_term REAL, s1_safety REAL,
    s1_overall REAL, s1_composite REAL,
    s2_cov REAL, s2_complete REAL, s2_enrich REAL, s2_term REAL, s2_safety REAL,
    s2_overall REAL, s2_composite REAL,
    pw_winner TEXT, pw_winner_cov TEXT, pw_winner_complete TEXT, pw_winner_enrich TEXT,
    pw_winner_term TEXT, pw_winner_safety TEXT, pw_margin INT,
    pairwise_detail JSONB NOT NULL DEFAULT '{}',
    llm_scored BOOLEAN NOT NULL DEFAULT FALSE,
    n_critical INT, n_covered INT, coverage_pct REAL,
    n_gaps INT, n_safety_flags INT, n_terminology_subs INT,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
"""

# Bring pre-existing volumes (older column sets) up to date: add the new columns, retire the
# old independent-judge / scenario_1-report columns.
_ADD_COLUMNS = [
    "s1_nonstandard_terms INT", "s2_nonstandard_terms INT",
    "s1_cov REAL", "s1_complete REAL", "s1_enrich REAL", "s1_term REAL", "s1_safety REAL",
    "s1_overall REAL", "s1_composite REAL",
    "s2_cov REAL", "s2_complete REAL", "s2_enrich REAL", "s2_term REAL", "s2_safety REAL",
    "s2_overall REAL", "s2_composite REAL",
    "pw_winner TEXT", "pw_winner_cov TEXT", "pw_winner_complete TEXT", "pw_winner_enrich TEXT",
    "pw_winner_term TEXT", "pw_winner_safety TEXT", "pw_margin INT",
    "pairwise_detail JSONB NOT NULL DEFAULT '{}'",
]
_DROP_COLUMNS = [
    "s2_completeness", "s2_correctness", "s2_hallucination_safety", "s2_fact_f1",
    "s2_highlights_recall", "judge_detail",
    "s1_rouge1", "s1_rouge2", "s1_rougel", "s1_completeness", "s1_correctness",
    "s1_hallucination_safety", "s1_fact_f1", "s1_highlights_recall",
]


def _ensure(cur) -> None:
    cur.execute(_CREATE)
    for col in _ADD_COLUMNS:
        cur.execute(f"ALTER TABLE note_evaluations ADD COLUMN IF NOT EXISTS {col}")
    for col in _DROP_COLUMNS:
        cur.execute(f"ALTER TABLE note_evaluations DROP COLUMN IF EXISTS {col}")


def build_llm(cfg):
    """ChatAnthropic for the pairwise-judge call, with headroom so the output isn't truncated."""
    return make_llm(cfg, max_tokens=cfg.llm.get("finalize_max_tokens", 8000))


def upsert_evaluation(database_url: str, row: dict) -> None:
    values: list[Any] = []
    for col in COLUMNS:
        val = row.get(col)
        if col == "pairwise_detail":
            val = Json(val or {})
        values.append(val)

    placeholders = ", ".join(["%s"] * len(COLUMNS))
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in COLUMNS if c != "consultation_id")
    sql = (
        f"INSERT INTO note_evaluations ({', '.join(COLUMNS)}, evaluated_at) "
        f"VALUES ({placeholders}, now()) "
        f"ON CONFLICT (consultation_id) DO UPDATE SET {updates}, evaluated_at = now()"
    )
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            _ensure(cur)
            cur.execute(sql, values)
        conn.commit()


def get_evaluations(database_url: str) -> list[dict]:
    """All evaluation rows as dicts, ordered by consultation id (empty list if none)."""
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            _ensure(cur)
            conn.commit()
            cur.execute("SELECT * FROM note_evaluations ORDER BY consultation_id")
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]


def existing_ids(database_url: str) -> set[str]:
    with psycopg.connect(database_url) as conn:
        with conn.cursor() as cur:
            _ensure(cur)
            conn.commit()
            cur.execute("SELECT consultation_id FROM note_evaluations")
            return {r[0] for r in cur.fetchall()}
