"""Read access to the ingested patient records — the data layer behind the agent tool.

``get_patient_record`` is the single query the LangGraph tool wraps: given a consultation id
it returns the mock prior patient context (demographics, prior conditions, medications,
allergies), or ``available=False`` when no record exists, so the agent can say so honestly
instead of inventing context.
"""
from __future__ import annotations

import os

import psycopg

_EMPTY_DEMOGRAPHICS = {"age": "", "sex": "", "occupation": "", "living_situation": ""}


def get_patient_record(consultation_id: str, database_url: str | None = None) -> dict:
    database_url = database_url or os.environ["DATABASE_URL"]
    with psycopg.connect(database_url) as conn:
        row = conn.execute(
            "SELECT age, sex, occupation, living_situation, prior_conditions, "
            "medications, allergies, context_notes "
            "FROM patient_records WHERE consultation_id = %s",
            (consultation_id,),
        ).fetchone()

    if row is None:
        return {
            "consultation_id": consultation_id,
            "available": False,
            "demographics": dict(_EMPTY_DEMOGRAPHICS),
            "prior_conditions": [],
            "medications": [],
            "allergies": [],
            "context_notes": "",
        }

    age, sex, occupation, living_situation, prior_conditions, medications, allergies, context_notes = row
    return {
        "consultation_id": consultation_id,
        "available": True,
        "demographics": {
            "age": age or "",
            "sex": sex or "",
            "occupation": occupation or "",
            "living_situation": living_situation or "",
        },
        "prior_conditions": prior_conditions or [],
        "medications": medications or [],
        "allergies": allergies or [],
        "context_notes": context_notes or "",
    }
