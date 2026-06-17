"""Callable tools exposed to the agent.

Three Postgres-backed tools — checklist retrieval, patient-record lookup and terminology
standardization. Each is a real LangChain tool: the model decides when to call it and with
which arguments, and LangGraph's ToolNode executes it.
"""
from __future__ import annotations

from functools import lru_cache

from langchain_core.tools import tool

from src.checklist import store as checklist_store
from src.patient import store as patient_store
from src.terminology import store as terminology_store
from src.terminology.standardize import Standardizer


@lru_cache(maxsize=1)
def _standardizer() -> Standardizer:
    """Build the terminology Standardizer once (the map is small, static reference data)."""
    return Standardizer(terminology_store.load_entries())


@tool
def get_checklist(consultation_id: str) -> dict:
    """Retrieve the clinical checklist for a consultation.

    Returns the checklist items for the given consultation id, grouped by criticality:
    ``critical``, ``non_critical`` and ``irrelevant``. Use the ``critical`` items to
    verify the consultation note covers everything clinically important and to flag gaps.

    If the consultation has no checklist, ``available`` is False and the item lists are
    empty — in that case state that coverage could not be validated rather than guessing.

    Args:
        consultation_id: The consultation id, e.g. "day1_consultation01".
    """
    return checklist_store.get_checklist(consultation_id)


@tool
def get_patient_record(consultation_id: str) -> dict:
    """Retrieve the patient's prior record (mock EHR context) for a consultation.

    Returns the patient's prior context: ``demographics`` (age, sex, occupation,
    living_situation), ``prior_conditions`` (PMH), ``medications`` (current/regular drugs)
    and ``allergies``. Use it to enrich the note with relevant background, and to check the
    plan for safety — e.g. an allergy to a drug being prescribed, or an interaction with a
    current medication.

    If no record exists, ``available`` is False and the fields are empty — in that case do
    not invent prior context. Do not add prior context that this record does not contain.

    Args:
        consultation_id: The consultation id, e.g. "day1_consultation01".
    """
    return patient_store.get_patient_record(consultation_id)


@tool
def standardize_terminology(text: str) -> dict:
    """Standardize colloquial or abbreviated medical terms in a piece of text.

    Pass your draft note (or any text). Returns:
    - ``standardized_text``: the text with colloquial/abbreviated terms replaced by their
      standard equivalents (e.g. "tummy" -> "abdomen", "3/7" -> "3 days", "SOB" -> "shortness
      of breath").
    - ``substitutions``: an auditable list of ``{term, standard, category, count}`` for every
      replacement made.

    Use the standardized text and the substitution list to write the final note in standard
    clinical terminology. Apply judgement on ambiguous terms rather than accepting every
    replacement blindly.

    Args:
        text: The text to standardize (typically your draft note).
    """
    return _standardizer().standardize(text)
