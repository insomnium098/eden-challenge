#!/usr/bin/env python3
"""Stage 3: evaluate extractions against the clinician notes (hybrid).

Three scorers per consultation:
  - lexical: ROUGE-1/2/L (narrative note vs clinician note); optional BERTScore
  - LLM-as-judge: completeness / correctness / hallucination_safety / overall (1-5)
  - clinical fact alignment: precision / recall / F1 + highlights recall

Lexical runs without an API key; judge + facts require ANTHROPIC_API_KEY.

Writes:
  data/reports/extraction_eval.json   per-consultation detail + corpus means
  data/reports/extraction_eval.csv    one numeric row per consultation
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import primock_io  # noqa: E402
from src.config import load_config  # noqa: E402
from src.eval_extract import facts as factslib  # noqa: E402
from src.eval_extract import lexical as lexlib  # noqa: E402
from src.eval_extract.judge import judge_extraction  # noqa: E402
from src.eval_extract.render import render_candidate  # noqa: E402
from src.llm import get_client  # noqa: E402

NUMERIC_COLS = [
    "rouge1", "rouge2", "rougeL", "bertscore_f1",
    "completeness", "correctness", "hallucination_safety", "overall",
    "fact_precision", "fact_recall", "fact_f1", "highlights_recall",
]


def transcript_for_judge(cfg, cid: str, source: str) -> str:
    if source == "ground_truth":
        return primock_io.ground_truth_transcript(cfg.primock_root, cid)
    txt = cfg.transcripts_dir / f"{cid}.txt"
    return txt.read_text() if txt.exists() else ""


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None, help="comma-separated consultation ids")
    ap.add_argument("--lexical-only", action="store_true",
                    help="skip the LLM judge + fact alignment")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.ensure_dirs()

    extraction_files = sorted(cfg.extractions_dir.glob("*.json"))
    if args.only:
        wanted = set(args.only.split(","))
        extraction_files = [p for p in extraction_files if p.stem in wanted]
    if not extraction_files:
        print("[run_extraction_eval] no extractions found — run run_extraction.py first.")
        return

    use_llm = not args.lexical_only and bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not use_llm:
        why = "(--lexical-only)" if args.lexical_only else "(ANTHROPIC_API_KEY not set)"
        print(f"[run_extraction_eval] lexical metrics only {why}")
    client = get_client() if use_llm else None
    use_bertscore = cfg.eval.get("use_bertscore", False)

    rows, details = [], []
    for i, ext_path in enumerate(extraction_files, 1):
        cid = ext_path.stem
        extraction = json.loads(ext_path.read_text())
        note = extraction["note"]
        source = extraction.get("transcript_source", "asr")

        ref = primock_io.load_note(cfg.primock_root, cid)
        reference_note = ref.get("note", "")
        highlights = ref.get("highlights", []) or []

        candidate_text = render_candidate(note)
        narrative = note.get("narrative_note", "")

        row = {"cid": cid, "transcript_source": source}
        detail = {"cid": cid, "transcript_source": source}

        row.update(lexlib.rouge(narrative, reference_note))
        if use_bertscore:
            bs = lexlib.bertscore(narrative, reference_note)
            if bs:
                row.update(bs)

        if use_llm:
            transcript = transcript_for_judge(cfg, cid, source)
            print(f"[{i}/{len(extraction_files)}] {cid}: judging + fact alignment...", flush=True)
            jr = judge_extraction(
                client, cfg,
                reference_note=reference_note, candidate=candidate_text, transcript=transcript,
            )
            row.update({
                "completeness": jr.completeness,
                "correctness": jr.correctness,
                "hallucination_safety": jr.hallucination_safety,
                "overall": jr.overall,
            })
            detail["judge"] = jr.model_dump()

            alignment = factslib.align_facts(
                client, cfg,
                reference_note=reference_note, candidate=candidate_text, highlights=highlights,
            )
            row.update(factslib.fact_metrics(alignment))
            detail["fact_alignment"] = alignment.model_dump()
        else:
            print(f"[{i}/{len(extraction_files)}] {cid}: lexical only", flush=True)

        rows.append(row)
        details.append(detail)

    df = pd.DataFrame(rows)
    df.to_csv(cfg.reports_dir / "extraction_eval.csv", index=False)
    means = {c: float(df[c].mean()) for c in NUMERIC_COLS if c in df and df[c].notna().any()}
    (cfg.reports_dir / "extraction_eval.json").write_text(
        json.dumps({"corpus_means": means, "per_consultation": details, "rows": rows}, indent=2)
    )

    print(f"[run_extraction_eval] {len(rows)} consultation(s). Corpus means:")
    for k, v in means.items():
        print(f"  {k:22s} {v:.4f}")
    print(f"  report -> {cfg.reports_dir / 'extraction_eval.csv'}")


if __name__ == "__main__":
    main()
