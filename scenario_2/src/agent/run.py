"""Drive the agent over consultations and write one note per consultation.

Resumable (skips consultations already written unless ``--overwrite``), mirroring
scenario_1's run scripts. The transcript the agent drafts from is selected by
``agent.input`` (asr | ground_truth).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from src import primock_io
from src.agent.graph import build_agent, run_consultation
from src.config import Config, load_config


def load_transcript(cfg: Config, cid: str) -> str | None:
    if cfg.agent.get("input", "asr") == "ground_truth":
        return primock_io.ground_truth_transcript(cfg.primock_root, cid)
    path = primock_io.asr_transcript_path(cfg.scenario1_data, cid)
    return path.read_text() if path.exists() else None


def select_ids(cfg: Config, only: str | None, limit: int | None, overwrite: bool) -> list[str]:
    ids = primock_io.consultation_ids(cfg.primock_root)
    if only:
        wanted = set(only.split(","))
        ids = [c for c in ids if c in wanted]
    if limit:
        ids = ids[:limit]
    if not overwrite:
        ids = [c for c in ids if not (cfg.notes_dir / f"{c}.json").exists()]
    return ids


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="comma-separated consultation ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()
    ids = select_ids(cfg, args.only, args.limit, args.overwrite)

    source = cfg.agent.get("input", "asr")
    print(f"[run_agent] {len(ids)} consultation(s); input={source}; model={cfg.llm['model']}")
    if not ids:
        print("[run_agent] nothing to do (use --overwrite to redo).")
        return

    app = build_agent(cfg)
    for i, cid in enumerate(ids, 1):
        transcript = load_transcript(cfg, cid)
        if not transcript:
            print(f"[{i}/{len(ids)}] {cid}: no {source} transcript found, skipping")
            continue
        print(f"[{i}/{len(ids)}] {cid}: drafting + validating against checklist...", flush=True)
        note = run_consultation(app, cid, transcript)
        note["meta"] = {"input": source, "model": cfg.llm["model"]}
        out = cfg.notes_dir / f"{cid}.json"
        out.write_text(json.dumps(note, indent=2))
        cov = note.get("critical_coverage", [])
        covered = sum(1 for c in cov if c.get("covered"))
        flag = "no checklist" if not note.get("checklist_available") else f"{covered}/{len(cov)} critical covered"
        record = "record" if note.get("patient_record_available") else "no record"
        print(f"        -> {flag}; {len(note.get('gaps', []))} gap(s); "
              f"{record}, {len(note.get('safety_flags', []))} safety flag(s); "
              f"{len(note.get('terminology_substitutions', []))} term(s) standardized")
    print("[run_agent] done.")


if __name__ == "__main__":
    main()
