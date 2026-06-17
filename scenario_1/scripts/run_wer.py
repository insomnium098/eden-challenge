#!/usr/bin/env python3
"""Stage 1b: score ASR transcripts against the TextGrid ground truth.

Reads data/transcripts_asr/{cid}.json, writes:
  data/reports/wer_report.json   per-consultation results + corpus summary
  data/reports/wer_report.csv    one row per consultation (doctor / patient / combined WER)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd  # noqa: E402

from src import primock_io  # noqa: E402
from src.config import load_config  # noqa: E402
from src.eval_asr import wer as werlib  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None, help="comma-separated consultation ids")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.ensure_dirs()

    available = {p.stem for p in cfg.transcripts_dir.glob("*.json")}
    ids = [c for c in primock_io.consultation_ids(cfg.primock_root) if c in available]
    if args.only:
        ids = [c for c in ids if c in set(args.only.split(","))]
    if not ids:
        print("[run_wer] no ASR transcripts found — run run_asr.py first.")
        return

    results = []
    rows = []
    for cid in ids:
        asr_result = werlib.load_asr_result(cfg.transcripts_dir, cid)
        res = werlib.consultation_wer(cfg.primock_root, cid, asr_result)
        results.append(res)
        rows.append(
            {
                "cid": cid,
                "wer_doctor": res["speakers"].get("doctor", {}).get("wer"),
                "wer_patient": res["speakers"].get("patient", {}).get("wer"),
                "wer_combined": res["combined"]["wer"],
                "ref_words": res["combined"]["ref_words"],
            }
        )

    summary = werlib.corpus_summary(results)
    (cfg.reports_dir / "wer_report.json").write_text(
        json.dumps({"summary": summary, "per_consultation": results}, indent=2)
    )
    pd.DataFrame(rows).to_csv(cfg.reports_dir / "wer_report.csv", index=False)

    c = summary["combined"]
    print(f"[run_wer] {summary['n_consultations']} consultations")
    print(f"  corpus WER (combined): {c['wer']:.4f}  over {c['ref_words']} reference words")
    for sp in primock_io.SPEAKERS:
        if sp in summary:
            print(f"  corpus WER ({sp}):    {summary[sp]['wer']:.4f}")
    print(f"  report -> {cfg.reports_dir / 'wer_report.csv'}")


if __name__ == "__main__":
    main()
