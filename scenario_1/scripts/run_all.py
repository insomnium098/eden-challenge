#!/usr/bin/env python3
"""Run the full scenario_1 pipeline: ASR -> WER -> extraction -> extraction eval.

Each stage is a separate script invoked as a subprocess so a failure in one stage
is reported without aborting the orchestration log. Stages that need
ANTHROPIC_API_KEY are skipped (with a warning) when it is absent.

Examples:
  python scripts/run_all.py
  python scripts/run_all.py --only day1_consultation01
  python scripts/run_all.py --limit 5 --source ground_truth
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PY = sys.executable


def run(script: str, extra: list[str]) -> int:
    cmd = [PY, str(ROOT / "scripts" / script), *extra]
    print(f"\n=== {script} {' '.join(extra)} ===", flush=True)
    return subprocess.call(cmd, cwd=ROOT)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--source", default=None, choices=["asr", "ground_truth"])
    ap.add_argument("--skip-asr", action="store_true", help="reuse existing transcripts")
    ap.add_argument("--lexical-only", action="store_true")
    args = ap.parse_args()

    common = []
    if args.config:
        common += ["--config", args.config]
    select = list(common)
    if args.only:
        select += ["--only", args.only]
    if args.limit:
        select += ["--limit", str(args.limit)]

    have_key = bool(os.environ.get("ANTHROPIC_API_KEY"))

    if not args.skip_asr:
        run("run_asr.py", select)
    run("run_wer.py", common + (["--only", args.only] if args.only else []))

    if have_key and not args.lexical_only:
        ext_args = list(select)
        if args.source:
            ext_args += ["--source", args.source]
        run("run_extraction.py", ext_args)
    else:
        print("\n[run_all] skipping extraction (no ANTHROPIC_API_KEY)" if not have_key
              else "\n[run_all] skipping extraction (--lexical-only)")

    eval_args = common + (["--only", args.only] if args.only else [])
    if args.lexical_only or not have_key:
        eval_args += ["--lexical-only"]
    run("run_extraction_eval.py", eval_args)

    print("\n[run_all] pipeline complete. Reports in data/reports/.")


if __name__ == "__main__":
    main()
