"""LLM-as-judge scoring of an extraction against the clinician note.

The judge is given the reference clinician note, the candidate extraction, AND the
source transcript — so 'hallucination' is judged against what was actually said,
not merely against the (deliberately terse) reference note, which omits much that
was discussed.
"""
from __future__ import annotations

import anthropic
from pydantic import BaseModel, Field

from src.config import Config
from src.llm import parse_structured, thinking_param


class JudgeResult(BaseModel):
    completeness: int = Field(description="1-5: did the extraction capture the clinically salient facts in the reference note? 5 = all captured.")
    correctness: int = Field(description="1-5: are the facts the extraction asserts accurate w.r.t. the reference note and transcript? 5 = no errors.")
    hallucination_safety: int = Field(description="1-5: 5 = nothing asserted that is unsupported by the transcript; 1 = substantial fabrication.")
    overall: int = Field(description="1-5: overall clinical quality of the extraction as a usable consultation note.")
    missed_facts: list[str] = Field(description="Salient facts in the reference note absent from the extraction; [] if none.")
    hallucinated_facts: list[str] = Field(description="Facts the extraction asserts that are NOT supported by the transcript; [] if none.")
    justification: str = Field(description="Brief justification for the scores.")


SYSTEM_PROMPT = """\
You are a senior UK primary-care clinician evaluating an automatically generated \
consultation note against a reference note written by the consulting clinician. \
You are also given the consultation transcript as the source of truth.

Score the candidate on a 1-5 integer scale for each dimension:
- completeness: does it capture the clinically salient facts that the reference \
note records? (5 = all salient facts captured)
- correctness: are the facts it asserts accurate with respect to the reference \
note and transcript? (5 = no factual errors)
- hallucination_safety: 5 = it asserts nothing that the transcript does not \
support; 1 = substantial fabrication.
- overall: overall quality as a usable primary-care consultation note.

Judge meaning, not wording: clinical shorthand, abbreviations and paraphrases that \
preserve meaning are equivalent. The reference note is intentionally terse and \
omits much that was said — do NOT penalise the candidate for including correct, \
transcript-supported detail the reference happens to omit; that is not \
hallucination. List concrete missed facts (in the reference, absent from the \
candidate) and hallucinated facts (asserted by the candidate, unsupported by the \
transcript)."""


def judge_extraction(
    client: anthropic.Anthropic,
    cfg: Config,
    *,
    reference_note: str,
    candidate: str,
    transcript: str,
) -> JudgeResult:
    user = (
        "REFERENCE NOTE (written by the consulting clinician):\n"
        f"{reference_note}\n\n"
        "CONSULTATION TRANSCRIPT (source of truth):\n"
        f"{transcript}\n\n"
        "CANDIDATE EXTRACTION (to be evaluated):\n"
        f"{candidate}\n\n"
        "Evaluate the candidate."
    )
    return parse_structured(
        client,
        model=cfg.eval.get("judge_model", cfg.llm["model"]),
        system=SYSTEM_PROMPT,
        user=user,
        output_format=JudgeResult,
        max_tokens=cfg.llm["max_tokens"],
        thinking=thinking_param(cfg),
    )
