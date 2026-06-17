"""Clinical-fact alignment: precision / recall / F1 + highlights recall.

A single LLM call decomposes the reference note and the candidate extraction into
atomic clinical facts and marks, for each, whether the other side expresses it
(semantic match, ignoring shorthand/phrasing). From that we derive:
  recall    = supported reference facts / all reference facts
  precision = supported candidate facts / all candidate facts
  F1        = harmonic mean
  highlights_recall = clinician 'highlights' captured by the candidate / all highlights
"""
from __future__ import annotations

import anthropic
from pydantic import BaseModel, Field

from src.config import Config
from src.llm import parse_structured, thinking_param


class FactItem(BaseModel):
    fact: str
    supported: bool = Field(description="True if the other document expresses this fact (semantic match).")


class FactAlignment(BaseModel):
    reference_facts: list[FactItem] = Field(description="Atomic facts from the reference note; supported = present in the candidate; [] if none.")
    candidate_facts: list[FactItem] = Field(description="Atomic facts from the candidate; supported = present in the reference note; [] if none.")
    highlights: list[FactItem] = Field(description="Each clinician highlight; supported = captured by the candidate; [] if none.")


SYSTEM_PROMPT = """\
You align clinical facts between two consultation notes. Treat clinical shorthand, \
abbreviations and paraphrases that preserve meaning as equivalent (e.g. "3/7 hx of \
diarrhoea" == "diarrhoea for three days"; "LLQ pain" == "left lower quadrant pain").

Given a REFERENCE note, a CANDIDATE note, and a list of clinician HIGHLIGHTS:
1. Decompose the REFERENCE into atomic clinical facts; mark each supported=true if \
the CANDIDATE expresses that fact.
2. Decompose the CANDIDATE into atomic clinical facts; mark each supported=true if \
the REFERENCE expresses that fact.
3. For each HIGHLIGHT phrase, mark supported=true if the CANDIDATE captures it.
Keep facts atomic (one clinical assertion each) and ignore pure wording differences."""


def align_facts(
    client: anthropic.Anthropic,
    cfg: Config,
    *,
    reference_note: str,
    candidate: str,
    highlights: list[str],
) -> FactAlignment:
    highlights_block = "\n".join(f"- {h}" for h in highlights) or "(none provided)"
    user = (
        f"REFERENCE NOTE:\n{reference_note}\n\n"
        f"CANDIDATE NOTE:\n{candidate}\n\n"
        f"CLINICIAN HIGHLIGHTS:\n{highlights_block}\n\n"
        "Produce the fact alignment."
    )
    return parse_structured(
        client,
        model=cfg.eval.get("judge_model", cfg.llm["model"]),
        system=SYSTEM_PROMPT,
        user=user,
        output_format=FactAlignment,
        max_tokens=cfg.llm["max_tokens"],
        thinking=thinking_param(cfg),
    )


def _ratio(items: list[FactItem]) -> float | None:
    if not items:
        return None
    return sum(1 for it in items if it.supported) / len(items)


def fact_metrics(alignment: FactAlignment) -> dict:
    recall = _ratio(alignment.reference_facts)
    precision = _ratio(alignment.candidate_facts)
    if precision is not None and recall is not None and (precision + recall) > 0:
        f1 = 2 * precision * recall / (precision + recall)
    else:
        f1 = None
    return {
        "fact_precision": precision,
        "fact_recall": recall,
        "fact_f1": f1,
        "highlights_recall": _ratio(alignment.highlights),
        "n_reference_facts": len(alignment.reference_facts),
        "n_candidate_facts": len(alignment.candidate_facts),
        "n_highlights": len(alignment.highlights),
    }
