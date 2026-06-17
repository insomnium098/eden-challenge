# Scenario 2 — Design

## Problem

Extend the pipeline so an **agent calls external tools** to produce a consultation note that
is *richer and more reliable* than a single LLM call. Implemented as two callable tools:

- **Checklist retrieval** — given a consultation id, return the checklist items tagged
  critical / non-critical / irrelevant. The agent uses it to validate that its note covers all
  critical items and to flag gaps.
- **Patient record lookup** — given a consultation id, return mock prior patient context
  (demographics, prior conditions, medications, allergies). The mock data is **extracted from
  the consultation notes** during ingestion. The agent uses it to enrich the note with relevant
  background and to surface allergy/medication **safety flags**.
- **Terminology standardization** — given text, map colloquial/abbreviated terms to standard
  equivalents (`tummy`→`abdomen`, `3/7`→`3 days`, `SOB`→`shortness of breath`) from a curated
  mapping file. The agent runs it on its draft so the final note uses standard terminology.

Orchestration: **LangGraph**. All three tools are backed by **Postgres** (one ingestion stage).

## The dataset insight that shapes everything: the consultation-id ↔ checklist mapping

There was a worry that nothing links a `consultation_id` to its checklist. There is — it's in
the **filename**. The checklists live at
`primock57/consultation_checklists/{Clinician_1,Clinician_2}/Day N Consultation M - Checklist.xlsx`,
and that name normalises deterministically to the `dayN_consultationMM` id used everywhere else:

```
day\s*(\d+)\s*consultation\s*(\d+)   ->   f"day{d}_consultation{m:02d}"
```

`primock_io.checklist_filename_to_cid` is that function (pure, unit-tested; maps all files).
Inside each sheet, an item-text column sits next to a tag column with `c` / `nc` / `i` =
**critical / non-critical / irrelevant** — exactly the tagging the task asks for.

Facts that shaped the design (all verified against the data):

- **Coverage is partial — only 20 of 57 consultations have a checklist.** The tool returns
  `available: false` for the other 37 so the agent reports it cannot validate rather than
  inventing coverage.
- **Two annotator folders; `Clinician_2` (7 ids) ⊂ `Clinician_1` (20 ids).** Clinician_1 is the
  canonical superset; `annotator` is a column, so the overlap is data, not a special case.
- Each sheet's header labels checklist columns `CHECKLIST` with the tag in the next column;
  later `Note 1` / `Note 2` columns are note-scoring and are **not** ingested. We ingest **every**
  `CHECKLIST` column-pair, stamped with a 1-based `column_index`. In practice only
  `day1_consultation01` carries a second checklist column (the other 26 files have one); ingesting
  all pairs is general and keeps that extra data instead of dropping it.
- A row with item text but a blank/unknown tag is a **section header** (e.g. `PC/HPC`) and sets
  the running `section` for the items beneath it.

## Pipeline

```
consultation_checklists/*.xlsx ──ingest (openpyxl)─────► Postgres: checklist_items
                                                            (cid, annotator, section, item, tag)
notes/{cid}.json ──ingest (LLM extract, cached)────────► Postgres: patient_records
                                                            (cid, demographics, PMH, meds, allergies)
terminology.yaml ──ingest (parse)──────────────────────► Postgres: terminology_map
                                                            (term, standard, is_pattern, case_sensitive)
scenario_1 ASR transcript ──► LangGraph agent ──► get_checklist(cid)         ──► Postgres
                                   │              ├─ get_patient_record(cid)   ──► Postgres
                                   │              └─ standardize_terminology(text) ─► Postgres
                                   │  draft → validate coverage + enrich w/ prior context + standardize → revise
                                   ▼
                       data/agent_notes/{cid}.json
                       (note + critical_coverage + gaps + safety_flags + terminology_substitutions)
```

### Stage 0a — Checklist ingestion (`src/checklist/ingest.py`)

`openpyxl` reads each xlsx; `parse_checklist` (pure, testable) finds **every** `CHECKLIST`
column-pair, normalises `c|nc|i`, carries section headers, and emits
`{section, item, tag, column_index}`. `collect_rows` tags each with the `consultation_id` (from
the filename) and `annotator` (from the folder) across both annotator folders. `load_into_db`
truncates and bulk-loads — idempotent, so re-running is safe.

### Stage 0b — Patient record extraction (`src/patient/extract.py`)

For each of the 57 consultations, an LLM call (`with_structured_output(PatientRecord)`) reads
the ground-truth note (`notes/{cid}.json`) and extracts a **mock prior patient record**:
demographics, prior conditions (PMH), current medications (DH), allergies. This is "mock" in
that it's a stand-in EHR record synthesised from the note rather than pulled from a real system.

Two deliberate decisions:
- **Strictly grounded** — extract only what the note states/clearly implies; unknown fields stay
  empty (`age: ""`, `allergies: []`). We do **not** fabricate clinical facts: an invented
  allergy or condition would be trusted by the agent and is a patient-safety risk. (Fabricating
  plausible demographics/allergies for a fuller mock EHR was the considered alternative.)
- **Prior context only** — the prompt excludes today's impression and plan (e.g. an `Imp:
  gastroenteritis` line is today's diagnosis, not a prior condition), so the record is genuinely
  the patient's *prior* state.

Extraction is **cached** to `data/patient_records.json` (keyed by id), so re-running ingestion
only calls the LLM for new consultations — re-runs are free. `load_into_db` truncates and
bulk-loads, list fields as JSONB. (Alternatively a one-time committed seed file would let ingest
run with no API key; caching gives the same re-run cost after the first run.)

### Stage 0c — Terminology map ingestion (`src/terminology/ingest.py`)

`terminology.yaml` — a curated, categorized mapping file (the "reasonable mapping file" the task
asks for) — is parsed into the `terminology_map` table. It has two kinds of entry:

- **static terms** (`tummy`→`abdomen`, `SOB`→`shortness of breath`) with a `case_sensitive` flag
  — clinical abbreviations are case-sensitive (`SOB` ≠ the word "sob"), lay terms are not;
- **regex patterns** with a capture group (`(\d+)/7`→`\1 days`, `x(\d+)/day`→`\1 times per day`)
  for the numeric duration/frequency shorthand that appears 45× in the notes.

The file is **seeded from the abbreviations that actually occur in the PriMock57 notes** (`SOB`,
`PMH`, `NKDA`, `N&V`, `LLQ`, `HTN`, …) plus common patient-facing colloquialisms, so it is
grounded rather than invented. No LLM, no API key.

The robustness is in the **matching engine** (`src/terminology/standardize.py`), not the
dictionary — a pure, unit-tested `Standardizer`:

- **word-boundary aware** via `(?<!\w)…(?!\w)` (so "pee" doesn't match inside "speech", and
  terms with non-word chars like `N&V` / `c/o` still anchor correctly);
- **longest-match-first** at each position (multi-word phrases and `…on exertion` win over their
  prefixes);
- **per-entry case sensitivity**; **single left-to-right pass**, non-overlapping, so a
  replacement is never re-scanned;
- **pattern templates** applied with `match.expand`.

It returns both a deterministically `standardized_text` **and** an auditable `substitutions`
list, so the agent adopts standard terms while keeping judgement on ambiguous ones.

### Stage 1 — The agent (`src/agent/graph.py`)

A LangGraph `StateGraph` with three nodes:

1. **`agent`** — `ChatAnthropic` (claude-opus-4-8) bound to **all three** tools
   (`get_checklist`, `get_patient_record`, `standardize_terminology`). It drafts the note and
   decides to call the tools.
2. **`tools`** — LangGraph's `ToolNode` executes the tools. `get_checklist` and
   `get_patient_record` each run a single `SELECT ... WHERE consultation_id = ?` against Postgres;
   `standardize_terminology` loads the (small, static) map once and scans the supplied text.
   Control loops back to `agent` until it stops calling tools (capped by `max_tool_iterations`,
   raised to 8 to give three tools room).
3. **`finalize`** — a clean `with_structured_output(EnrichedNote)` call consolidates the
   transcript, the agent's draft/analysis, the retrieved checklist, patient record **and**
   terminology result into the final note plus per-critical-item coverage, flagged gaps, safety
   flags and the terminology substitutions applied. It builds a fresh prompt instead of replaying
   the tool-loop messages, avoiding any dangling tool-call/tool-result pairing; the three tool
   results are told apart by tool name (`_last_tool(messages, name)`).

The structured schema (`src/agent/schema.py`) has **all fields required** — the same
constrained-decoding-grammar lesson carried over from scenario_1 (optional fields make the
grammar combinatorial and can time out).

Agent input is scenario_1's ASR transcript by default (`agent.input = asr`), switchable to the
TextGrid ground truth for an ASR-vs-oracle comparison.

## Evaluation vs scenario_1 (stage 2)

To make "more reliable than a single call" measurable, stage 2 (`scripts/run_eval.py`, `src/eval/`)
compares scenario_1's plain extraction with scenario_2's enriched note and persists the result to
the `note_evaluations` table (upsertable; a live frontend run also writes its row).

- **Why not score each note against the reference?** That's what we tried first, and both notes
  saturated at 5/5 while ROUGE *penalised* the longer enriched note — the terse clinician note is a
  poor discriminator and rewards brevity. So independent-vs-reference scoring is the wrong shape.
- **Pairwise judge.** `src/eval/compare.py` scores **both notes side by side in one call** (given
  the transcript, the reference note, the consultation's CRITICAL checklist items and the patient
  record), rating each **0–100** on **coverage / completeness / enrichment / terminology / safety /
  overall** — the dimensions where enrichment adds value. Completeness *rewards* transcript-supported
  detail; fabrication is penalised. A weighted **composite** (`COMPOSITE_WEIGHTS`) is the headline,
  and per-dimension + overall **winners** are recorded.
- **Fairness.** The notes are shown anonymised as "Note A"/"Note B" in a per-consultation
  randomised order (seeded on the id → stable re-runs), then mapped back to s1/s2 in code, so the
  judge never sees which pipeline produced which note.
- **Deterministic backstop (no key).** `src/eval/enrichment.py` counts colloquial/abbreviated terms
  still present in each note by reusing the agent's own terminology engine (`Standardizer`), plus a
  minor ROUGE — both run without an API key, so the tab is never empty. The agent-native coverage
  signals (`coverage_pct`, `n_gaps`, `n_safety_flags`, `n_terminology_subs`) come straight from the
  enriched note.
- **Result.** On the seed consultations scenario_2 leads on the composite (~93 vs ~81) and wins
  every head-to-head, driven by coverage / enrichment / safety — the things the agent's tools add.

## Advantages

- **Filename→id normalisation** turns the "no join key" worry into a deterministic mapping;
  `annotator` as a column keeps the Clinician_2 overlap as plain data.
- **More reliable than one call** — critical coverage is checked against an *external* source and
  gaps are surfaced explicitly, not left to a single model pass that can quietly omit things.
- **Richer than one call** — the patient-record tool injects *prior* context the transcript alone
  doesn't carry (existing PMH, regular meds, allergies), letting the note add background and the
  agent raise allergy/medication **safety flags** a transcript-only pass can't.
- **Standard terminology, deterministically** — the terminology tool guarantees consistent,
  auditable shorthand expansion (`3/7`→`3 days`, `SOB`→`shortness of breath`) instead of relying
  on the model to remember every abbreviation; the rule engine is pure and unit-tested.
- **Genuine multi-tool use** — the model chooses to call `get_checklist`, `get_patient_record`
  and `standardize_terminology`; the graph isn't hard-wired to fetch them, so the pattern extends
  to more tools (e.g. a guideline/red-flag reference) by adding them to the tool list. All three
  tools share one ingestion stage and one DB.
- **Honest on missing data** — 37 consultations have no checklist; the tool says so and the agent
  doesn't fabricate coverage. The patient record is grounded too — empty where the note is silent,
  never invented.
- **Reproducible** — one-command Docker Compose (Postgres + ingest + agent), deterministic config
  with `.env` / `S2_` overrides, dataset and scenario_1 transcripts mounted read-only.

## Disadvantages / risks (and mitigations)

| Risk | Mitigation |
|------|------------|
| **Postgres is heavy for 20 rows** of checklist data | Honest trade-off: a JSON/SQLite store would suffice; Postgres was chosen to demonstrate a realistic service-backed tool and a clean DB boundary. The tool interface (`store.get_checklist`) hides the backend, so swapping is a one-file change. |
| **LangGraph + `langchain_anthropic`** is a wrapper around Claude, not the raw Anthropic SDK | It still calls Claude (`claude-opus-4-8`); the native Anthropic-SDK tool-use loop is the drop-in alternative if we want to drop the LangChain layer. |
| **Coverage is judged by the LLM** (semantic match of note vs critical items) | Grounded on the transcript and the explicit checklist; output is structured (`covered` + `evidence`) so it's auditable; could be cross-checked by a second model. |
| **Only 20/57 have checklists** → validation is partial | Tool returns `available: false`; the agent still produces the best transcript-grounded note and states coverage was not validated. |
| **Sheet has two checklist column-pairs / messy section rows** | Deterministic rule: ingest every `CHECKLIST` pair (stamped with `column_index`); blank-tag rows become sections. Only `day1_consultation01` has a second pair. Documented and unit-tested on a real file. |
| **Patient records are LLM-extracted** → ingest now needs an API key and could hallucinate | Strictly-grounded prompt (only what the note states; prior context only); cached to `data/patient_records.json` so it runs once and re-runs are deterministic/free. A committed seed file is the zero-key alternative. |
| **Mock record can only be as rich as the note** — notes rarely state age/allergies | Honest: those fields stay empty rather than fabricated. The structured `safety_flags` only fire when there's a real documented allergy/medication to cross-check. |
| **Terminology map is curated, so coverage is finite** and some terms are ambiguous (e.g. "discharge") | The map is grounded in shorthand that actually occurs in the notes and is trivially extendable (edit `terminology.yaml`, re-ingest). The tool *reports* substitutions and the agent keeps judgement on ambiguous terms rather than blindly rewriting; case-sensitivity + word boundaries prevent the obvious false positives. |
| **Agent ↔ tool loop could run away** | `max_tool_iterations` caps the rounds (shared across both tools); structured outputs keep behaviour stable without relying on `temperature` (deprecated on opus-4.8). |

## Key files

```
terminology.yaml            curated colloquial/abbrev -> standard mapping file
db/schema.sql               checklist_items + patient_records + terminology_map tables
src/primock_io.py           dataset I/O + checklist_filename_to_cid (the mapping)
src/llm.py                  shared ChatAnthropic builder (opus-4.8 temperature/thinking handling)
src/checklist/ingest.py     xlsx -> normalised rows -> Postgres
src/checklist/store.py      get_checklist(cid) query (the tool's data layer)
src/patient/schema.py       PatientRecord (demographics + PMH/meds/allergies), all-required
src/patient/extract.py      note -> LLM-extracted mock record (cached) -> Postgres
src/patient/store.py        get_patient_record(cid) query (the tool's data layer)
src/terminology/ingest.py   terminology.yaml -> rows -> Postgres
src/terminology/standardize.py  the matching engine (word-boundary, longest-match, patterns)
src/terminology/store.py    load_entries() (the tool's data layer)
src/agent/tools.py          @tool get_checklist, get_patient_record, standardize_terminology
src/agent/schema.py         EnrichedNote (+ coverage, gaps, safety_flags, terminology_subs), all-required
src/agent/graph.py          LangGraph: agent <-> tools -> finalize
src/agent/run.py            iterate consultations, write outputs (resumable)
src/eval/compare.py         pairwise judge (both notes 0-100 + winners + composite)
src/eval/enrichment.py      deterministic terminology metric (non-standard terms still present)
src/eval/lexical.py         ROUGE (minor lexical signal)
src/eval/evaluate.py        score one enriched note vs scenario_1 -> a note_evaluations row
src/eval/store.py           upsert/get note_evaluations + schema migration (+ shared LLM builder)
scripts/run_ingest.py       stage 0 CLI (checklists + patient records + terminology)
scripts/run_agent.py        stage 1 CLI
scripts/run_eval.py         stage 2 CLI (score notes vs scenario_1 -> note_evaluations)
```
