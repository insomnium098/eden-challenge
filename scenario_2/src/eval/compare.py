"""Head-to-head pairwise scoring of scenario_1's note vs scenario_2's enriched note.

Scoring each note *independently* against the deliberately terse clinician reference note
saturates at the top of the scale (both look "complete") and ROUGE penalises the longer enriched
note — so the two scenarios look equal. This judge instead compares **both notes side by side in
one call**, given the transcript (source of truth), the reference note, the consultation's
CRITICAL checklist items, and the patient record, and scores each 0-100 on the dimensions where
enrichment actually adds clinical value. A pairwise comparison breaks the ceiling and is far more
discriminative.

Fairness: the two notes are presented anonymised as "Note A" / "Note B" in a per-consultation
randomised order (seeded on the consultation id, so re-runs are stable), then mapped back to
scenario_1 / scenario_2 in code — the judge never sees which pipeline produced which note.
"""
from __future__ import annotations

import json
import random
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

# Composite weighting of the five scored dimensions (sum = 1.0). Coverage and completeness
# dominate (a note's primary job); enrichment / safety / terminology reward the agent's extras.
COMPOSITE_WEIGHTS = {
    "coverage": 0.30,
    "completeness": 0.25,
    "enrichment": 0.20,
    "safety": 0.15,
    "terminology": 0.10,
}

_Side = Literal["note_a", "note_b", "tie"]

# The five weighted dimensions + overall. Scored 0-100 for each note. Kept flat (one scalar per
# field, no nested objects) because nested models in tool-calling structured output are fragile
# and occasionally come back truncated/malformed.
_DIMS = ("coverage", "completeness", "enrichment", "terminology", "safety", "overall")


class PairwiseResult(BaseModel):
    # Note A — 0-100 per dimension.
    a_coverage: int = Field(description="Note A 0-100: how many of the CRITICAL checklist items it covers (salient transcript facts if no checklist).")
    a_completeness: int = Field(description="Note A 0-100: how completely it captures the clinically salient facts actually said in the transcript.")
    a_enrichment: int = Field(description="Note A 0-100: how well it incorporates relevant PRIOR context (PMH/meds/allergies) as background.")
    a_terminology: int = Field(description="Note A 0-100: use of standard clinical terminology rather than colloquial/abbreviated terms.")
    a_safety: int = Field(description="Note A 0-100: safety-netting and surfacing of allergy/medication/contraindication risks.")
    a_overall: int = Field(description="Note A 0-100: overall quality as a usable primary-care consultation note.")
    # Note B — 0-100 per dimension.
    b_coverage: int = Field(description="Note B 0-100: critical-item coverage.")
    b_completeness: int = Field(description="Note B 0-100: completeness vs the transcript.")
    b_enrichment: int = Field(description="Note B 0-100: prior-context enrichment.")
    b_terminology: int = Field(description="Note B 0-100: standard terminology.")
    b_safety: int = Field(description="Note B 0-100: safety-netting / risk surfacing.")
    b_overall: int = Field(description="Note B 0-100: overall quality.")
    # Per-dimension and overall winners.
    winner_overall: _Side = Field(description="Which note is the better clinical document overall.")
    winner_coverage: _Side
    winner_completeness: _Side
    winner_enrichment: _Side
    winner_terminology: _Side
    winner_safety: _Side
    margin: int = Field(description="0-100: how much better the overall winner is (0 = tie).")
    rationale: str = Field(description="Brief justification for the comparison.")


SYSTEM_PROMPT = """\
You are a senior UK primary-care clinician comparing TWO automatically generated consultation \
notes (Note A and Note B) written for the SAME consultation, to decide which is the better \
clinical document. You are given the consultation transcript (the source of truth), the \
clinician's terse reference note, the consultation's CRITICAL checklist items (what a good note \
must cover), and the patient's prior record (PMH / medications / allergies).

Score EACH note on a 0-100 scale for each dimension:
- coverage: how many of the CRITICAL checklist items it covers. If no checklist is provided, \
score coverage of the clinically salient facts in the transcript instead.
- completeness: how completely it captures the clinically salient facts ACTUALLY SAID in the \
transcript. Reward correct, transcript-supported detail — do NOT penalise a note for being \
longer or richer than the terse reference note.
- enrichment: how well it weaves in relevant PRIOR context from the patient record (existing \
conditions, regular medications, allergies) as background the transcript alone doesn't carry.
- terminology: use of standard clinical terminology rather than colloquial or abbreviated terms \
(e.g. "abdomen" not "tummy", "3 days" not "3/7", "shortness of breath" not "SOB").
- safety: explicit safety-netting and surfacing of allergy / medication / contraindication \
concerns when the plan is checked against the record.
- overall: overall quality as a usable primary-care consultation note.

Judge meaning, not wording: clinical shorthand and paraphrases that preserve meaning are \
equivalent. Reward correct enrichment grounded in the transcript or the record, but PENALISE \
fabrication — anything asserted that the transcript/record does not support should lower \
completeness and safety. Then pick the winner of each dimension and overall (note_a / note_b / \
tie), give a 0-100 margin for how much better the overall winner is, and a brief rationale."""


def _user_prompt(reference_note, transcript, critical_items, patient_record, note_a, note_b) -> str:
    crit = "\n".join(f"- {c}" for c in critical_items) or "(no checklist available for this consultation)"
    return (
        "CONSULTATION TRANSCRIPT (source of truth):\n"
        f"{transcript}\n\n"
        "CLINICIAN REFERENCE NOTE (terse; omits much that was said):\n"
        f"{reference_note or '(none)'}\n\n"
        "CRITICAL CHECKLIST ITEMS (what a good note must cover):\n"
        f"{crit}\n\n"
        "PATIENT PRIOR RECORD (JSON; prior context to weave in as background):\n"
        f"{json.dumps(patient_record, indent=2)}\n\n"
        "NOTE A:\n"
        f"{note_a or '(empty)'}\n\n"
        "NOTE B:\n"
        f"{note_b or '(empty)'}\n\n"
        "Compare the two notes."
    )


_WINNER_FIELDS = {
    "overall": "winner_overall",
    "cov": "winner_coverage",
    "complete": "winner_completeness",
    "enrich": "winner_enrichment",
    "term": "winner_terminology",
    "safety": "winner_safety",
}


def composite(scores: dict) -> float:
    """Weighted 0-100 blend of the five dimension scores (``overall`` excluded)."""
    return round(sum(w * scores.get(dim, 0) for dim, w in COMPOSITE_WEIGHTS.items()), 1)


def pairwise_score(
    llm,
    *,
    reference_note: str,
    transcript: str,
    critical_items: list[str],
    patient_record: dict,
    note_s1: str,
    note_s2: str,
    seed: str = "",
) -> dict:
    """Compare both notes in one anonymised call; return scores keyed back to s1 / s2.

    Returns ``{"s1": <scores+composite>, "s2": <scores+composite>, "winners": {dim: 'scenario_1'|
    'scenario_2'|'tie'}, "margin": int, "rationale": str}``.
    """
    # Randomise which scenario is Note A vs Note B (seeded => reproducible per consultation).
    s2_is_a = random.Random(seed).random() < 0.5
    note_a, note_b = (note_s2, note_s1) if s2_is_a else (note_s1, note_s2)

    result: PairwiseResult = llm.with_structured_output(PairwiseResult).invoke([
        SystemMessage(content=SYSTEM_PROMPT),
        HumanMessage(content=_user_prompt(reference_note, transcript, critical_items, patient_record, note_a, note_b)),
    ])

    a_scores = {dim: getattr(result, f"a_{dim}") for dim in _DIMS}
    b_scores = {dim: getattr(result, f"b_{dim}") for dim in _DIMS}
    s2_scores, s1_scores = (a_scores, b_scores) if s2_is_a else (b_scores, a_scores)

    def _map(side: str) -> str:
        if side == "tie":
            return "tie"
        is_a = side == "note_a"
        return "scenario_2" if (is_a == s2_is_a) else "scenario_1"

    winners = {dim: _map(getattr(result, field)) for dim, field in _WINNER_FIELDS.items()}

    s1_scores["composite"] = composite(s1_scores)
    s2_scores["composite"] = composite(s2_scores)
    return {
        "s1": s1_scores,
        "s2": s2_scores,
        "winners": winners,
        "margin": result.margin,
        "rationale": result.rationale,
    }
