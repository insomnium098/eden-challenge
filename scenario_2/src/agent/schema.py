"""Structured output schema for the agent's final note + checklist coverage.

Every field is **required** (no defaults). This mirrors the lesson from scenario_1:
Anthropic structured outputs compile the schema into a constrained-decoding grammar,
and optional fields make that grammar combinatorial. All-required keeps it linear;
"required" only means the key is present, so empty string / empty list still expresses
"nothing here".
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class CriticalCoverage(BaseModel):
    item: str = Field(description="The critical checklist item being assessed.")
    covered: bool = Field(description="True if the final note captures this item.")
    evidence: str = Field(description="The phrase in the note that covers it, or '' if uncovered.")


class TermSubstitution(BaseModel):
    term: str = Field(description="The colloquial/abbreviated term found in the draft.")
    standard: str = Field(description="The standard equivalent used in the final note.")


class EnrichedNote(BaseModel):
    consultation_id: str = Field(description="The consultation id this note is for.")
    checklist_available: bool = Field(
        description="True if a checklist existed for this consultation and coverage was validated."
    )
    patient_record_available: bool = Field(
        description="True if a mock patient record was returned and used for prior context."
    )
    note: str = Field(
        description="The final consultation note, revised to cover the critical checklist items "
        "that are supported by the transcript. Clinician shorthand style."
    )
    critical_coverage: list[CriticalCoverage] = Field(
        description="One entry per critical checklist item; empty list if no checklist was available."
    )
    gaps: list[str] = Field(
        description="Critical items NOT supported by the transcript (genuine gaps to flag); "
        "empty list if none or no checklist."
    )
    safety_flags: list[str] = Field(
        description="Allergy / medication / contraindication concerns from cross-referencing the "
        "plan against the patient record; empty list if none or no record."
    )
    terminology_substitutions: list[TermSubstitution] = Field(
        description="Colloquial/abbreviated terms that were standardized in the final note; "
        "empty list if none."
    )
    summary: str = Field(
        description="One or two sentences on what the checklist validation and patient record "
        "changed or flagged."
    )
