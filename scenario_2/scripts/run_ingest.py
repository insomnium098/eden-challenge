#!/usr/bin/env python3
"""Stage 0: build the tool-backing tables in Postgres.

Three parts, all idempotent (truncate + reload):
1. **Checklists** — parse every ``consultation_checklists/**/*.xlsx`` into ``checklist_items``.
2. **Patient records** — LLM-extract a mock prior patient record from each consultation note
   into ``patient_records``. Extraction is cached to ``data/patient_records.json`` so re-runs
   only call the LLM for new consultations (use ``--refresh-patient`` to force re-extraction).
   This part needs ``ANTHROPIC_API_KEY``.
3. **Terminology map** — parse ``terminology.yaml`` (colloquial/abbrev -> standard) into
   ``terminology_map``. No LLM, no key.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import primock_io  # noqa: E402
from src.checklist import ingest  # noqa: E402
from src.config import load_config  # noqa: E402
from src.patient import extract as patient_extract  # noqa: E402
from src.terminology import ingest as terminology_ingest  # noqa: E402

SCHEMA_SQL = (Path(__file__).resolve().parents[1] / "db" / "schema.sql").read_text()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--refresh-patient",
        action="store_true",
        help="re-extract all patient records, ignoring the cache",
    )
    args = ap.parse_args()

    cfg = load_config()
    cfg.ensure_dirs()

    # 1. Checklists.
    rows = ingest.collect_rows(cfg.primock_root)
    cids = sorted({r["consultation_id"] for r in rows})
    print(f"[run_ingest] parsed {len(rows)} checklist items across {len(cids)} consultations")
    n = ingest.load_into_db(cfg.database_url, rows, schema_sql=SCHEMA_SQL)
    print(f"[run_ingest] loaded {n} rows into checklist_items.")

    # 2. Patient records (mock prior context, LLM-extracted from the notes).
    ids = primock_io.consultation_ids(cfg.primock_root)
    print(f"[run_ingest] extracting patient records for {len(ids)} consultations "
          f"(cache: {cfg.patient_records_cache})")
    records = patient_extract.extract_all(cfg, ids, refresh=args.refresh_patient)
    m = patient_extract.load_into_db(cfg.database_url, records, schema_sql=SCHEMA_SQL)
    print(f"[run_ingest] loaded {m} rows into patient_records.")

    # 3. Terminology map (colloquial/abbreviated -> standard).
    term_rows = terminology_ingest.parse_terminology(cfg.terminology_file)
    t = terminology_ingest.load_into_db(cfg.database_url, term_rows, schema_sql=SCHEMA_SQL)
    print(f"[run_ingest] loaded {t} rows into terminology_map. done.")


if __name__ == "__main__":
    main()
