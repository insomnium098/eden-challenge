# Scenario 2 — Tool-augmented agent for checklist-validated, context-enriched notes

Extends the scenario_1 pipeline into a **tool-calling agent** (LangGraph + Claude) that
produces a consultation note which is *richer and more reliable* than a single LLM call.
The agent drafts a note from the transcript, then calls **three external Postgres-backed tools**:

- **Checklist retrieval** — verify the note covers every **critical** item for the
  consultation and flag genuine gaps.
- **Patient record lookup** — fetch mock prior context (demographics, prior conditions,
  medications, allergies) to enrich the note with background and surface allergy/medication
  **safety flags**. The mock records are LLM-extracted from the consultation notes during
  ingestion (strictly grounded — never fabricated).
- **Terminology standardization** — map colloquial/abbreviated terms to standard equivalents
  (`tummy`→`abdomen`, `3/7`→`3 days`, `SOB`→`shortness of breath`) from a curated mapping file
  (`terminology.yaml`), so the final note uses standard clinical terminology.

See [`DESIGN.md`](DESIGN.md) for the rationale, the consultation-id ↔ checklist mapping, and
the advantages/disadvantages.

## What the agent does

```
transcript ──► [agent] draft note ──► get_checklist(cid)          ──► Postgres (checklist_items)
                  ▲                  ├─ get_patient_record(cid)      ──► Postgres (patient_records)
                  │                  └─ standardize_terminology(text) ─► Postgres (terminology_map)
                  └──────── tool results ───┘
                            │
                  [finalize] revise note + per-critical-item coverage + gaps
                             + prior-context background + safety flags + standardized terminology
                            │
                  data/agent_notes/{cid}.json
```

## Prerequisites

- The PriMock57 dataset at `../../primock57` (its `consultation_checklists/` folder holds the
  `.xlsx` checklists).
- Scenario 1 already run so its ASR transcripts exist at `../scenario_1/data/transcripts_asr/`
  (the default agent input). Or set `INPUT_SOURCE=ground_truth` to draft from the TextGrid
  reference and skip that dependency.
- An `ANTHROPIC_API_KEY`.

## Run with Docker (recommended)

```bash
cd scenario_2
cp .env.example .env          # add ANTHROPIC_API_KEY
docker compose run --rm ingest   # stage 0: checklists + patient records + terminology -> Postgres
docker compose run --rm agent    # stage 1: draft + validate + enrich notes  -> data/agent_notes/
# or, in one go (ingest runs first via dependency):
docker compose run --rm all
```

`db` (Postgres) starts automatically and the agent waits for `ingest` to finish first.
`ingest` LLM-extracts one mock patient record per consultation (so it also needs the API key)
and caches them to `data/patient_records.json`; re-running ingest only extracts new ones (use
`python scripts/run_ingest.py --refresh-patient` to force a re-extraction).

## Evaluation vs scenario_1

The agent's enriched note is only "more reliable" if you can show it. Stage 2 compares
scenario_1's plain extraction against scenario_2's enriched note and stores the result in Postgres:

```bash
docker compose run --rm eval        # score data/agent_notes/*.json -> note_evaluations
# docker compose run --rm eval --lexical-only   # deterministic metrics only (no LLM, no key)
```

Scoring each note *independently* against the deliberately terse clinician reference note
**ceilings out** (both look "complete") and ROUGE *penalises* the longer enriched note — so the
two scenarios look equal. Instead a **pairwise judge** scores **both notes side by side in one
call** (given the transcript, the reference note, the consultation's critical checklist items and
the patient record), rating each **0–100** on the dimensions where enrichment adds clinical value:

| Dimension | What it rewards |
|-----------|-----------------|
| **coverage** | how many of the CRITICAL checklist items the note covers |
| **completeness** | salient facts actually said in the transcript (detail is rewarded, not penalised) |
| **enrichment** | relevant prior context (PMH / meds / allergies) woven in as background |
| **terminology** | standard clinical terminology vs colloquial/abbreviated |
| **safety** | safety-netting + allergy/medication risk surfacing |

A weighted **composite (0–100)** is the headline. Two deterministic signals need no API key:
`s*_nonstandard_terms` (colloquial/abbrev terms still present, via the terminology engine) and a
minor ROUGE. **Fairness:** the two notes are shown to the judge anonymised as "Note A"/"Note B"
in a per-consultation randomised order (seeded on the id, so re-runs are stable), then mapped back
in code. The `note_evaluations` table is upsertable; a live "Run agent" in the frontend also
auto-scores that consultation. Results are visualised in the frontend's **Evaluation** tab
(grouped bar chart, composite/win-rate tiles, per-consultation table + drill-down with per-dimension
winners and the judge's rationale). On the seed consultations scenario_2 leads ~**93 vs 81**.

## Web frontend (Plotly Dash + Mantine)

A single-page UI to interact with the agent and inspect its data — see
[`frontend/`](frontend/README.md).

```bash
docker compose run --rm ingest   # populate the Postgres tables first
docker compose up frontend       # then open http://localhost:8050
```

Four tabs: **Chat** (pick a consultation or paste a transcript, run the agent, watch its
draft → tool-call → final-note steps), **Agent Notes** (visual render of an `EnrichedNote` —
coverage table, gaps, safety flags, terminology), **Evaluation** (pairwise head-to-head scoring
vs scenario_1 — see above), and **Database** (browse `checklist_items`, `patient_records`,
`terminology_map`, `note_evaluations`). The Database, Notes and Evaluation tabs work without an
API key (Evaluation shows the deterministic metrics); the Chat tab runs the agent live, so it
needs `ANTHROPIC_API_KEY`.

## Run locally (no Docker)

```bash
cd scenario_2
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PRIMOCK_ROOT=../../primock57
export SCENARIO1_DATA=../scenario_1/data
export DATABASE_URL=postgresql://primock:primock@localhost:5432/primock   # a reachable Postgres
export ANTHROPIC_API_KEY=sk-ant-...

python scripts/run_ingest.py
python scripts/run_agent.py --only day1_consultation01
```

Handy flags on `run_agent.py`: `--only <cid[,cid...]>`, `--limit N`, `--overwrite`.

## Output (`data/agent_notes/{cid}.json`)

```jsonc
{
  "consultation_id": "day1_consultation01",
  "checklist_available": true,
  "patient_record_available": true,
  "note": "3 days watery diarrhoea ... Background: asthma (on inhalers).",  // revised + enriched + standardized
  "critical_coverage": [                          // one entry per critical item
    {"item": "*no blood", "covered": true, "evidence": "no blood in stool"}
  ],
  "gaps": ["..."],                                // critical items NOT supported by the transcript
  "safety_flags": ["..."],                        // allergy / medication / contraindication concerns
  "terminology_substitutions": [                  // colloquial/abbrev terms standardized
    {"term": "3/7", "standard": "3 days"}
  ],
  "summary": "...",
  "meta": {"input": "asr", "model": "claude-opus-4-8"}
}
```

For the **37 consultations with no checklist**, `checklist_available` is `false` and the
agent says coverage could not be validated instead of inventing one. All 57 consultations
have a note, so `patient_record_available` is normally `true`.

## Choosing the model / input

`.env` shortcuts (see `.env.example`):

| Variable | Purpose | Default |
|----------|---------|---------|
| `ANTHROPIC_MODEL` | Claude model for the agent | `claude-opus-4-8` |
| `INPUT_SOURCE` | `asr` (scenario_1 transcript) or `ground_truth` (TextGrid) | `asr` |
| `DATABASE_URL` | Postgres connection | `postgresql://primock:primock@db:5432/primock` |

Any `config.yaml` value can also be overridden with an `S2_` env var (e.g.
`S2_AGENT__ANNOTATOR=clinician_2`, `S2_LLM__THINKING=adaptive`).

The terminology mapping lives in [`terminology.yaml`](terminology.yaml) (edit + re-run `ingest`
to extend it).

## Tests

```bash
pip install pytest
PRIMOCK_ROOT=../../primock57 pytest tests/ -q
```

Covers the filename→id mapping, the xlsx tag parser, annotator coverage, the patient-record
source builder, the terminology engine (word boundaries, case sensitivity, longest-match,
pattern rules), the schemas, and (if langgraph is installed) that the agent graph compiles —
no DB or API key required.
