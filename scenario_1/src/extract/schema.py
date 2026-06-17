"""Pydantic schema for the per-consultation structured clinical note.

Fields mirror the section structure of the PriMock57 clinician notes (presenting
complaint, HPC, PMHx, DHx, SHx, allergies, examination, impression, plan) and add
a ``narrative_note`` written in the same terse clinician style so the output can be
compared head-to-head against the reference note.

Convention: absent information is the empty string / empty list — never invented.

Every field is **required** (no Pydantic defaults). This is deliberate: the Anthropic
structured-outputs grammar is compiled from this schema, and *optional* fields force the
compiler to encode every subset/ordering of present-vs-absent keys — a combinatorial blow-up
that triggers "Grammar compilation timed out" once there are ~10 of them. Marking every field
required keeps the grammar linear. "Required" only means the key must be present, so the
empty-string / empty-list convention above is preserved — the model emits the key with an
empty value when there is nothing to record.
"""
from __future__ import annotations

from pydantic import BaseModel, Field


class SocialHistory(BaseModel):
    smoking: str = Field(description="Smoking status/history; '' if not discussed.")
    alcohol: str = Field(description="Alcohol use; '' if not discussed.")
    occupation: str = Field(description="Patient's occupation; '' if not discussed.")
    living_situation: str = Field(description="Who they live with / home setup; '' if not discussed.")
    other: list[str] = Field(description="Other social history points (diet, travel, exercise...); [] if none.")


class ClinicalNote(BaseModel):
    presenting_complaint: str = Field(description="The main reason for the consultation, in the patient's terms.")
    history_of_presenting_complaint: str = Field(description="Narrative of the presenting complaint: onset, duration, character, severity, course.")
    associated_symptoms: list[str] = Field(description="Symptoms reported alongside the main complaint (include explicit negatives, e.g. 'no fever'); [] if none.")
    past_medical_history: list[str] = Field(description="Pre-existing conditions and relevant past medical history; [] if none.")
    medications: list[str] = Field(description="Current medications, including OTC and inhalers; [] if none.")
    allergies: list[str] = Field(description="Drug/other allergies; include 'NKDA' only if explicitly stated; [] if none.")
    family_history: list[str] = Field(description="Relevant family history; [] if none.")
    social_history: SocialHistory = Field(description="Social history (smoking, alcohol, occupation, living situation, other).")
    examination_findings: list[str] = Field(description="Examination findings (often absent in remote consultations); [] if none.")
    impression: list[str] = Field(description="Working diagnosis / differential(s); [] if none.")
    management_plan: list[str] = Field(description="Investigations, treatments, referrals, advice agreed; [] if none.")
    safety_netting: str = Field(description="Follow-up arrangements and when to seek further help; '' if not discussed.")
    narrative_note: str = Field(description="A concise free-text consultation note in clinician shorthand style, suitable for direct comparison with a clinician-written note.")
