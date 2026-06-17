"""Render an extracted ClinicalNote dict to plain text for evaluation prompts."""
from __future__ import annotations


def render_candidate(note: dict) -> str:
    """Human-readable rendering of the structured extraction + narrative note."""
    lines: list[str] = []

    def add(label: str, value) -> None:
        if not value:
            return
        if isinstance(value, list):
            items = [str(v) for v in value if str(v).strip()]
            if items:
                lines.append(f"{label}: " + "; ".join(items))
        elif isinstance(value, dict):
            inner = "; ".join(f"{k}: {v}" for k, v in value.items() if v)
            if inner:
                lines.append(f"{label}: {inner}")
        else:
            if str(value).strip():
                lines.append(f"{label}: {value}")

    add("Presenting complaint", note.get("presenting_complaint"))
    add("History of presenting complaint", note.get("history_of_presenting_complaint"))
    add("Associated symptoms", note.get("associated_symptoms"))
    add("Past medical history", note.get("past_medical_history"))
    add("Medications", note.get("medications"))
    add("Allergies", note.get("allergies"))
    add("Family history", note.get("family_history"))
    add("Social history", note.get("social_history"))
    add("Examination", note.get("examination_findings"))
    add("Impression", note.get("impression"))
    add("Management plan", note.get("management_plan"))
    add("Safety netting", note.get("safety_netting"))
    narrative = note.get("narrative_note", "")
    if narrative:
        lines.append("\nNarrative note:\n" + narrative)
    return "\n".join(lines)
