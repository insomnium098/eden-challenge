-- Checklist storage for scenario_2. Loaded by Postgres on first boot
-- (mounted into /docker-entrypoint-initdb.d) and re-applied idempotently by the
-- ingestion script.

CREATE TABLE IF NOT EXISTS checklist_items (
    id              SERIAL PRIMARY KEY,
    consultation_id TEXT NOT NULL,
    annotator       TEXT NOT NULL,                 -- clinician_1 | clinician_2
    section         TEXT,                          -- best-effort header (PC/HPC, PMH, ...)
    item_text       TEXT NOT NULL,
    tag             TEXT NOT NULL
                    CHECK (tag IN ('critical', 'non_critical', 'irrelevant')),
    raw_tag         TEXT,                          -- original c / nc / i as written
    column_index    INT NOT NULL DEFAULT 1         -- which CHECKLIST column-pair (1-based)
);

-- Idempotent migration for volumes created before column_index existed.
ALTER TABLE checklist_items ADD COLUMN IF NOT EXISTS column_index INT NOT NULL DEFAULT 1;

CREATE INDEX IF NOT EXISTS idx_checklist_cid ON checklist_items (consultation_id);
CREATE INDEX IF NOT EXISTS idx_checklist_cid_annotator
    ON checklist_items (consultation_id, annotator);

-- Mock patient record per consultation. The "second tool": prior patient context
-- (demographics, prior conditions, medications, allergies) extracted from the PriMock57
-- consultation note during ingestion. Strictly grounded in the note; unknown fields stay
-- empty ('' / []). One row per consultation, so consultation_id is the primary key.
CREATE TABLE IF NOT EXISTS patient_records (
    consultation_id  TEXT PRIMARY KEY,
    age              TEXT,                          -- '' when not stated
    sex              TEXT,
    occupation       TEXT,
    living_situation TEXT,
    prior_conditions JSONB NOT NULL DEFAULT '[]',   -- list[str] (PMH)
    medications      JSONB NOT NULL DEFAULT '[]',   -- list[str] (DH)
    allergies        JSONB NOT NULL DEFAULT '[]',   -- list[str]
    context_notes    TEXT,                          -- other relevant prior context, free text
    source           TEXT                           -- 'note_extraction'
);

-- Terminology standardization map. The "third tool": maps colloquial/abbreviated terms to
-- standard equivalents. Ingested from terminology.yaml. `term` is a literal term (is_pattern
-- false) or a regex with a capture group (is_pattern true); `standard` is the replacement
-- (a template like '\1 days' for patterns). `case_sensitive` keeps clinical abbreviations
-- (SOB, NKDA) strict while lay terms (tummy) match any case.
CREATE TABLE IF NOT EXISTS terminology_map (
    id             SERIAL PRIMARY KEY,
    term           TEXT NOT NULL,
    standard       TEXT NOT NULL,
    category       TEXT,
    is_pattern     BOOLEAN NOT NULL DEFAULT FALSE,
    case_sensitive BOOLEAN NOT NULL DEFAULT FALSE
);

-- Evaluation of the agent's enriched note vs scenario_1's plain extraction. One row per
-- consultation (upsertable). Scoring each note independently against the terse clinician note
-- ceilings out, so instead a PAIRWISE judge scores BOTH notes side by side (0-100) on the
-- dimensions where enrichment adds value — coverage / completeness / enrichment / terminology /
-- safety — and a weighted *_composite (0-100) is the headline. s1_* and s2_* hold the two
-- scenarios' scores; pw_* hold the per-dimension and overall winner. Two deterministic signals
-- need no LLM: s*_nonstandard_terms (colloquial/abbrev terms still present; lower = better) and
-- s2_rouge* (minor lexical similarity to the clinician note). n_* are scenario_2-native coverage
-- signals from the enriched note. Written by scripts/run_eval.py and by live frontend runs.
-- (All identifiers lowercase: Postgres folds unquoted names, so the read keys match.)
CREATE TABLE IF NOT EXISTS note_evaluations (
    consultation_id         TEXT PRIMARY KEY,
    transcript_source       TEXT,                          -- asr | ground_truth
    model                   TEXT,                          -- scenario_2 model that wrote the note
    -- deterministic: minor lexical similarity of the enriched note to the clinician reference
    s2_rouge1 REAL, s2_rouge2 REAL, s2_rougel REAL,
    -- deterministic: colloquial/abbreviated terms still present in each note (lower = better)
    s1_nonstandard_terms INT, s2_nonstandard_terms INT,
    -- pairwise judge, 0-100 per note per dimension + the weighted composite headline
    s1_cov REAL, s1_complete REAL, s1_enrich REAL, s1_term REAL, s1_safety REAL,
    s1_overall REAL, s1_composite REAL,
    s2_cov REAL, s2_complete REAL, s2_enrich REAL, s2_term REAL, s2_safety REAL,
    s2_overall REAL, s2_composite REAL,
    -- pairwise winners (scenario_1 | scenario_2 | tie) + overall margin (0-100)
    pw_winner TEXT, pw_winner_cov TEXT, pw_winner_complete TEXT, pw_winner_enrich TEXT,
    pw_winner_term TEXT, pw_winner_safety TEXT, pw_margin INT,
    pairwise_detail JSONB NOT NULL DEFAULT '{}',           -- rationale + raw per-note scores
    llm_scored BOOLEAN NOT NULL DEFAULT FALSE,             -- false = deterministic only (no API key)
    -- scenario_2-native coverage signals (the agent's added value over a plain extraction)
    n_critical INT, n_covered INT, coverage_pct REAL,
    n_gaps INT, n_safety_flags INT, n_terminology_subs INT,
    evaluated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
