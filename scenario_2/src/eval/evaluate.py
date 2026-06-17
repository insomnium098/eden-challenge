"""Score one enriched note against scenario_1 and assemble a ``note_evaluations`` row.

Always computes deterministic, objective signals (terminology standardization for both notes,
ROUGE of the enriched note vs the clinician reference, the agent's native coverage signals). When
an ``llm`` is supplied, also runs the **pairwise judge** (``compare.py``) that scores both notes
side by side on the enrichment-aware dimensions and declares per-dimension winners — the part that
actually discriminates the two scenarios.
"""
from __future__ import annotations

import json

from src import primock_io
from src.checklist.store import get_checklist
from src.eval import compare, enrichment, lexical
from src.patient.store import get_patient_record
from src.terminology.store import load_entries

# Map a NoteScores dict -> column suffixes (compact column names, all lowercase).
_DIM_COLS = {
    "coverage": "cov", "completeness": "complete", "enrichment": "enrich",
    "terminology": "term", "safety": "safety", "overall": "overall", "composite": "composite",
}
_PW_WINNER_COLS = {
    "overall": "pw_winner", "cov": "pw_winner_cov", "complete": "pw_winner_complete",
    "enrich": "pw_winner_enrich", "term": "pw_winner_term", "safety": "pw_winner_safety",
}


def _transcript(cfg, cid: str) -> str:
    """The same transcript the agent drafted from (ASR by default, ground-truth if configured)."""
    if cfg.agent.get("input", "asr") == "ground_truth":
        try:
            return primock_io.ground_truth_transcript(cfg.primock_root, cid)
        except Exception:  # noqa: BLE001
            return ""
    path = primock_io.asr_transcript_path(cfg.scenario1_data, cid)
    return path.read_text() if path.exists() else ""


def _reference(cfg, cid: str) -> str:
    try:
        return (primock_io.load_note(cfg.primock_root, cid).get("note", "") or "")
    except Exception:  # noqa: BLE001
        return ""


def _scenario1_note(cfg, cid: str) -> str:
    """scenario_1's plain extraction note text (its ``narrative_note``); '' if absent."""
    path = cfg.scenario1_data / "extractions" / f"{cid}.json"
    if not path.exists():
        return ""
    try:
        return json.loads(path.read_text()).get("note", {}).get("narrative_note", "") or ""
    except Exception:  # noqa: BLE001
        return ""


def evaluate_note(cfg, cid: str, enriched_note: dict, *, llm=None) -> dict:
    """Return a flat dict matching the ``note_evaluations`` columns."""
    candidate_s2 = enriched_note.get("note", "") or ""
    candidate_s1 = _scenario1_note(cfg, cid)
    meta = enriched_note.get("meta") or {}

    row: dict = {
        "consultation_id": cid,
        "transcript_source": meta.get("input"),
        "model": meta.get("model"),
        "llm_scored": False,
        "pairwise_detail": {},
    }

    # --- deterministic: ROUGE (minor lexical signal) --- #
    r = lexical.rouge(candidate_s2, _reference(cfg, cid))
    row["s2_rouge1"], row["s2_rouge2"], row["s2_rougel"] = r["rouge1"], r["rouge2"], r["rougeL"]

    # --- deterministic: terminology standardization for BOTH notes (lower = more standard) --- #
    try:
        entries = load_entries(cfg.database_url)
    except Exception:  # noqa: BLE001
        entries = []
    row["s1_nonstandard_terms"] = enrichment.nonstandard_terms(candidate_s1, entries)
    row["s2_nonstandard_terms"] = enrichment.nonstandard_terms(candidate_s2, entries)

    # --- scenario_2-native coverage signals (from the enriched note itself) --- #
    coverage = enriched_note.get("critical_coverage") or []
    n_critical = len(coverage)
    n_covered = sum(1 for c in coverage if c.get("covered"))
    row["n_critical"] = n_critical
    row["n_covered"] = n_covered
    row["coverage_pct"] = (100.0 * n_covered / n_critical) if n_critical else None
    row["n_gaps"] = len(enriched_note.get("gaps") or [])
    row["n_safety_flags"] = len(enriched_note.get("safety_flags") or [])
    row["n_terminology_subs"] = len(enriched_note.get("terminology_substitutions") or [])

    # --- pairwise judge: scenario_1 note vs scenario_2 note, side by side --- #
    if llm is not None:
        try:
            checklist = get_checklist(cid, cfg.agent.get("annotator", "clinician_1"), cfg.database_url)
            critical_items = [c["item"] for c in checklist.get("critical", [])]
        except Exception:  # noqa: BLE001
            critical_items = []
        try:
            patient_record = get_patient_record(cid, cfg.database_url)
        except Exception:  # noqa: BLE001
            patient_record = {}

        pw = compare.pairwise_score(
            llm,
            reference_note=_reference(cfg, cid),
            transcript=_transcript(cfg, cid),
            critical_items=critical_items,
            patient_record=patient_record,
            note_s1=candidate_s1,
            note_s2=candidate_s2,
            seed=cid,
        )
        for dim, col in _DIM_COLS.items():
            row[f"s1_{col}"] = pw["s1"].get(dim)
            row[f"s2_{col}"] = pw["s2"].get(dim)
        for dim, col in _PW_WINNER_COLS.items():
            row[col] = pw["winners"].get(dim)
        row["pw_margin"] = pw["margin"]
        row["pairwise_detail"] = {"rationale": pw["rationale"], "s1": pw["s1"], "s2": pw["s2"]}
        row["llm_scored"] = True

    return row
