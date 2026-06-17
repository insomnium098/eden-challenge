"""Lexical similarity of the enriched note vs the clinician reference note.

Identical configuration to scenario_1 (``scenario_1/src/eval_extract/lexical.py``) — ROUGE-1/2/L
with stemming — so the numbers are comparable to scenario_1's stored scores.
"""
from __future__ import annotations

from rouge_score import rouge_scorer

_SCORER = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)


def rouge(candidate_note: str, reference_note: str) -> dict:
    scores = _SCORER.score(reference_note or "", candidate_note or "")
    return {
        "rouge1": scores["rouge1"].fmeasure,
        "rouge2": scores["rouge2"].fmeasure,
        "rougeL": scores["rougeL"].fmeasure,
    }
