#!/usr/bin/env python3
"""Stage 1a: transcribe all consultations with Whisper and write transcripts.

Outputs, per consultation:
  data/transcripts_asr/{cid}.json   word-level + segment-level ASR (both channels)
  data/transcripts_asr/{cid}.txt    merged speaker-labelled transcript (extraction input)
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

# Allow `python scripts/run_asr.py` from the scenario_1 root.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import primock_io  # noqa: E402
from src.asr.merge import merge_transcript  # noqa: E402
from src.asr.transcribe import load_backend, transcribe_consultation  # noqa: E402
from src.config import load_config  # noqa: E402


def is_processed(cfg, cid: str) -> bool:
    """A consultation is done only when BOTH outputs exist (partial writes are redone)."""
    return (cfg.transcripts_dir / f"{cid}.json").exists() and (
        cfg.transcripts_dir / f"{cid}.txt"
    ).exists()


def select_ids(cfg, only: str | None, limit: int | None, overwrite: bool) -> tuple[list[str], int]:
    """Return (pending ids, count already processed). Skips processed unless overwrite."""
    ids = primock_io.consultation_ids(cfg.primock_root)
    if only:
        ids = [c for c in ids if c in set(only.split(","))]
    if limit:
        ids = ids[:limit]
    if overwrite:
        return ids, 0
    pending = [c for c in ids if not is_processed(cfg, c)]
    return pending, len(ids) - len(pending)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None, help="comma-separated consultation ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true",
                    help="re-transcribe even consultations that already have outputs")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.ensure_dirs()
    ids, skipped = select_ids(cfg, args.only, args.limit, args.overwrite)

    backend_name = cfg.asr.get("backend", "faster-whisper")
    if backend_name == "openai":
        if not os.environ.get("OPENAI_API_KEY"):
            print("[run_asr] ERROR: ASR_BACKEND=openai but OPENAI_API_KEY is not set.",
                  file=sys.stderr)
            sys.exit(1)
        engine = f"backend=openai model={cfg.asr.get('openai_model', 'whisper-1')}"
    else:
        engine = (f"backend={backend_name} model={cfg.asr['model']} "
                  f"device={cfg.asr['device']} compute={cfg.asr['compute_type']}")
    print(f"[run_asr] {len(ids)} pending, {skipped} already processed (skipped); {engine}")

    if not ids:
        print("[run_asr] nothing to do. Use --overwrite to re-transcribe.")
        return

    backend = load_backend(cfg)
    for i, cid in enumerate(ids, 1):
        json_out = cfg.transcripts_dir / f"{cid}.json"
        txt_out = cfg.transcripts_dir / f"{cid}.txt"
        if is_processed(cfg, cid) and not args.overwrite:  # belt-and-braces (e.g. concurrent run)
            print(f"[{i}/{len(ids)}] {cid}: already processed, skipping")
            continue
        print(f"[{i}/{len(ids)}] {cid}: transcribing both channels...", flush=True)
        result = transcribe_consultation(backend, cfg, cid)
        json_out.write_text(json.dumps(result, indent=2))
        txt_out.write_text(merge_transcript(result))
    print("[run_asr] done.")


if __name__ == "__main__":
    main()
