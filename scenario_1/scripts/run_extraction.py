#!/usr/bin/env python3
"""Stage 2: structured clinical-note extraction from transcripts.

Input source is controlled by extraction.input in config.yaml (or S1_EXTRACTION__INPUT):
  asr           -> data/transcripts_asr/{cid}.txt   (default; end-to-end)
  ground_truth  -> the TextGrid reference transcript (ablation: isolates extraction)

Writes data/extractions/{cid}.json.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import primock_io  # noqa: E402
from src.config import load_config  # noqa: E402
from src.extract.extract import extract_consultation  # noqa: E402
from src.llm import get_client  # noqa: E402


def get_transcript(cfg, cid: str, source: str) -> str | None:
    if source == "ground_truth":
        return primock_io.ground_truth_transcript(cfg.primock_root, cid)
    txt = cfg.transcripts_dir / f"{cid}.txt"
    return txt.read_text() if txt.exists() else None


def select_ids(cfg, source: str, only: str | None, limit: int | None) -> list[str]:
    ids = primock_io.consultation_ids(cfg.primock_root)
    if source == "asr":
        available = {p.stem for p in cfg.transcripts_dir.glob("*.txt")}
        ids = [c for c in ids if c in available]
    if only:
        ids = [c for c in ids if c in set(only.split(","))]
    if limit:
        ids = ids[:limit]
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=None)
    ap.add_argument("--only", default=None, help="comma-separated consultation ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--source", default=None, choices=["asr", "ground_truth"],
                    help="override extraction.input")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config(args.config)
    cfg.ensure_dirs()
    source = args.source or cfg.extraction["input"]

    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[run_extraction] ERROR: ANTHROPIC_API_KEY is not set.", file=sys.stderr)
        sys.exit(1)

    ids = select_ids(cfg, source, args.only, args.limit)
    if not ids:
        print(f"[run_extraction] nothing to do (source={source}). "
              "If source=asr, run run_asr.py first.")
        return
    print(f"[run_extraction] {len(ids)} consultation(s); source={source}; "
          f"model={cfg.llm['model']}")

    client = get_client()
    for i, cid in enumerate(ids, 1):
        out = cfg.extractions_dir / f"{cid}.json"
        if out.exists() and not args.overwrite:
            print(f"[{i}/{len(ids)}] {cid}: cached, skipping")
            continue
        transcript = get_transcript(cfg, cid, source)
        if not transcript:
            print(f"[{i}/{len(ids)}] {cid}: no transcript, skipping")
            continue
        print(f"[{i}/{len(ids)}] {cid}: extracting...", flush=True)
        note = extract_consultation(client, cfg, transcript)
        out.write_text(
            json.dumps(
                {
                    "cid": cid,
                    "transcript_source": source,
                    "model": cfg.llm["model"],
                    "extracted_at": datetime.now(timezone.utc).isoformat(),
                    "note": note.model_dump(),
                },
                indent=2,
            )
        )
    print("[run_extraction] done.")


if __name__ == "__main__":
    main()
