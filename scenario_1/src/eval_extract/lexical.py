"""Lexical similarity of the generated narrative note vs the clinician note.

ROUGE-1/2/L tie our output back to the kind of automatic metrics reported in the
PriMock57 note-generation work. BERTScore is optional (requires torch) and is
gated behind eval.use_bertscore.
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


def bertscore(candidate_note: str, reference_note: str) -> dict | None:
    """Optional BERTScore F1; returns None if bert-score isn't installed."""
    try:
        from bert_score import score as _bertscore
    except ImportError:
        return None
    P, R, F = _bertscore([candidate_note or ""], [reference_note or ""], lang="en")
    return {"bertscore_f1": float(F.mean())}
