"""Structured clinical-note extraction with Claude Opus 4.8."""
from __future__ import annotations

import anthropic

from src.config import Config
from src.extract.schema import ClinicalNote
from src.llm import parse_structured, thinking_param

SYSTEM_PROMPT = """\
You are an experienced UK primary-care clinician acting as a medical scribe. You \
are given the transcript of a single primary-care consultation between a doctor \
and a patient (lines are labelled "Doctor:" and "Patient:"). Produce a structured \
consultation note.

Rules:
- Use ONLY information stated or clearly implied in the transcript. Never invent \
findings, diagnoses, medications, or history that were not discussed.
- Record clinically relevant explicit negatives (e.g. "no blood in stool", \
"no fever") in associated_symptoms — they matter in primary care.
- If a field was not discussed, leave it as an empty string or empty list. Do not \
write "not mentioned" or "N/A".
- Be concise and use standard clinical shorthand where natural (e.g. "3/7" for \
three days, "PMH", "LLQ", "OTC"). British English and British clinical conventions.
- The narrative_note field must be a single terse free-text note in the style a GP \
would actually write — short fragments, abbreviations, sectioned roughly as HPC / \
associated symptoms / PMH / DH / SH / impression / plan — capturing the salient \
clinical content of the consultation.
- The transcript comes from automatic speech recognition and may contain errors; \
interpret charitably but do not fabricate to fill gaps."""


def build_user_prompt(transcript: str) -> str:
    return (
        "Here is the consultation transcript:\n\n"
        f"{transcript}\n\n"
        "Extract the structured clinical note."
    )


def extract_consultation(
    client: anthropic.Anthropic, cfg: Config, transcript: str
) -> ClinicalNote:
    return parse_structured(
        client,
        model=cfg.llm["model"],
        system=SYSTEM_PROMPT,
        user=build_user_prompt(transcript),
        output_format=ClinicalNote,
        max_tokens=cfg.llm["max_tokens"],
        thinking=thinking_param(cfg),
    )
