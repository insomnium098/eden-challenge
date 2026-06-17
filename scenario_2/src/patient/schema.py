"""Structured schema for the mock patient record extracted from a consultation note.

Every field is **required** (no defaults) — the same constrained-decoding-grammar lesson
from scenario_1/2: optional fields make the grammar combinatorial and can time out.
"required" only means the key is present, so ``""`` / ``[]`` still express "not stated".

The record is *prior* context (demographics + pre-existing PMH/DH/allergies), strictly
grounded in what the note states; it deliberately excludes today's impression and plan.
"""
from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


class PatientRecord(BaseModel):
    consultation_id: str = Field(description="The consultation id this record is for.")
    age: str = Field(description="Patient age as stated (e.g. '34'), or '' if not stated.")
    sex: str = Field(description="Patient sex if stated ('male'/'female'/...), else ''.")
    occupation: str = Field(description="Occupation from the social history, or '' if not stated.")
    living_situation: str = Field(
        description="Living situation from the social history (e.g. 'lives with wife and children'), "
        "or '' if not stated."
    )
    prior_conditions: list[str] = Field(
        description="Pre-existing conditions / past medical history (PMH). Exclude today's new "
        "diagnosis/impression. Empty list if none stated."
    )
    medications: list[str] = Field(
        description="Regular/current medications (drug history, DH). Empty list if none stated."
    )
    allergies: list[str] = Field(
        description="Known allergies as stated. Empty list if none stated — do NOT invent."
    )
    context_notes: str = Field(
        description="Any other relevant prior context (e.g. smoking/alcohol, relevant family "
        "history), or '' if none."
    )

    @field_validator("prior_conditions", "medications", "allergies", mode="before")
    @classmethod
    def _coerce_list(cls, v):
        """Tolerate the model emitting '' / null for an empty list field -> []."""
        if v is None:
            return []
        if isinstance(v, str):
            v = v.strip()
            return [v] if v else []
        return v
