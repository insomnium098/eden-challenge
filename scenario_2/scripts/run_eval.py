#!/usr/bin/env python3
"""Stage 2: evaluate the agent's enriched notes against scenario_1's plain extractions.

For each saved note in ``data/agent_notes/*.json`` this compares scenario_1's note and
scenario_2's enriched note. Deterministic signals always (terminology standardization for both
notes + ROUGE). When ``ANTHROPIC_API_KEY`` is set, a pairwise judge scores both notes 0-100 on
coverage / completeness / enrichment / terminology / safety and a weighted composite, and picks
per-dimension winners. Results are upserted into the ``note_evaluations`` Postgres table.

It also (re)derives scenario_1's ASR **WER** report — window-aligning scenario_1's ASR transcripts
against the PriMock57 TextGrid ground truth — into ``data/reports/wer_report.json`` for the
frontend's Evaluation tab. This part is deterministic (no LLM) and runs even with no agent notes
yet; skip it with ``--skip-wer``.

Idempotent (upsert). By default skips consultations already evaluated; ``--overwrite`` re-scores
them. ``--lexical-only`` forces deterministic-only (no LLM calls).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import primock_io  # noqa: E402
from src.config import load_config  # noqa: E402
from src.eval import evaluate, store, wer as werlib  # noqa: E402


def _mean(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _write_wer_report(cfg, only: set[str] | None) -> None:
    """Re-derive scenario_1's ASR WER and write data/reports/wer_report.json.

    Deterministic (no LLM): window-aligns scenario_1's ASR transcripts against the
    PriMock57 TextGrid ground truth. The frontend's Evaluation tab reads this file.
    """
    transcripts_dir = cfg.scenario1_data / "transcripts_asr"
    if not transcripts_dir.exists():
        print(f"[run_eval] no ASR transcripts at {transcripts_dir} — skipping WER report.")
        return
    available = {p.stem for p in transcripts_dir.glob("*.json")}
    cids = [c for c in primock_io.consultation_ids(cfg.primock_root) if c in available]
    if only:
        cids = [c for c in cids if c in only]
    if not cids:
        print("[run_eval] no consultations with ASR transcripts — skipping WER report.")
        return

    results = []
    for cid in cids:
        asr_result = werlib.load_asr_result(transcripts_dir, cid)
        results.append(werlib.consultation_wer(cfg.primock_root, cid, asr_result))
    summary = werlib.corpus_summary(results)

    cfg.reports_dir.mkdir(parents=True, exist_ok=True)
    out = cfg.reports_dir / "wer_report.json"
    out.write_text(json.dumps({"summary": summary, "per_consultation": results}, indent=2))

    c = summary["combined"]
    print(f"[run_eval] WER over {summary['n_consultations']} consultation(s): "
          f"combined={c['wer']:.4f} ({c['ref_words']} ref words)", flush=True)
    for sp in primock_io.SPEAKERS:
        if sp in summary:
            print(f"            WER ({sp}): {summary[sp]['wer']:.4f}")
    print(f"            report -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--only", default=None, help="comma-separated consultation ids")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--overwrite", action="store_true", help="re-score consultations already evaluated")
    ap.add_argument("--lexical-only", action="store_true", help="ROUGE + coverage only (no LLM judge)")
    ap.add_argument("--skip-wer", action="store_true", help="skip writing the ASR WER report")
    args = ap.parse_args()

    cfg = load_config()

    # ASR WER report (deterministic, independent of the note scoring below). Written first so it
    # is produced even when there are no agent notes to score yet.
    if not args.skip_wer:
        only = set(args.only.split(",")) if args.only else None
        _write_wer_report(cfg, only)

    notes_dir = cfg.notes_dir
    if not notes_dir.exists():
        print(f"[run_eval] no notes dir at {notes_dir} — run `run_agent.py` first.")
        return

    cids = sorted(p.stem for p in notes_dir.glob("*.json"))
    if args.only:
        wanted = set(args.only.split(","))
        cids = [c for c in cids if c in wanted]
    if not args.overwrite:
        done = store.existing_ids(cfg.database_url)
        cids = [c for c in cids if c not in done]
    if args.limit:
        cids = cids[: args.limit]

    use_llm = not args.lexical_only and bool(os.environ.get("ANTHROPIC_API_KEY"))
    if not use_llm:
        why = "(--lexical-only)" if args.lexical_only else "(ANTHROPIC_API_KEY not set)"
        print(f"[run_eval] deterministic metrics only {why}")
    llm = store.build_llm(cfg) if use_llm else None

    print(f"[run_eval] {len(cids)} note(s) to evaluate; model={cfg.llm['model'] if use_llm else 'n/a'}")
    if not cids:
        print("[run_eval] nothing to do (use --overwrite to re-score).")
        return

    scored: list[dict] = []
    failures: list[str] = []
    for i, cid in enumerate(cids, 1):
        note = json.loads((notes_dir / f"{cid}.json").read_text())
        print(f"[{i}/{len(cids)}] {cid}: {'pairwise judge' if use_llm else 'deterministic'}...", flush=True)
        # First try the full (pairwise) scoring; if the judge call fails (e.g. a malformed
        # structured response), fall back to deterministic-only so the row is still written and
        # the batch keeps going instead of aborting.
        try:
            row = evaluate.evaluate_note(cfg, cid, note, llm=llm)
        except Exception as exc:  # noqa: BLE001
            print(f"        !! pairwise scoring failed ({type(exc).__name__}: {exc}); "
                  f"storing deterministic-only", flush=True)
            failures.append(cid)
            row = evaluate.evaluate_note(cfg, cid, note, llm=None)
        store.upsert_evaluation(cfg.database_url, row)
        scored.append(row)
        terms = f"nonstd terms s1={row['s1_nonstandard_terms']} s2={row['s2_nonstandard_terms']}"
        if row.get("s2_composite") is not None:
            print(f"        -> composite s2={row['s2_composite']:.0f} vs s1={row['s1_composite']:.0f} "
                  f"(winner: {row['pw_winner']}); {terms}")
        else:
            print(f"        -> {terms}; coverage={row['coverage_pct']}")

    if use_llm:
        ms2, ms1 = _mean(scored, "s2_composite"), _mean(scored, "s1_composite")
        judged = [r for r in scored if r.get("pw_winner")]
        wins = sum(1 for r in judged if r["pw_winner"] == "scenario_2")
        if ms2 is not None and ms1 is not None:
            print(f"[run_eval] corpus mean composite: scenario_2={ms2:.1f} vs scenario_1={ms1:.1f} "
                  f"(Δ {ms2 - ms1:+.1f}); scenario_2 wins {wins}/{len(judged)}")
    if failures:
        print(f"[run_eval] {len(failures)} consultation(s) fell back to deterministic-only: "
              f"{', '.join(failures)} (re-run with --overwrite to retry)")
    print("[run_eval] done.")


if __name__ == "__main__":
    main()
