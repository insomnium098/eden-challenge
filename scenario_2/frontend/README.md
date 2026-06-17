# Frontend — Plotly Dash + Mantine UI for the scenario_2 agent

A single-page web app to **interact with** the tool-augmented clinical-note agent and
**inspect** its outputs, instead of reading JSON files and running `psql`.

Design language is copied from [`../../../cohort-catalog/frontend`](../../../cohort-catalog):
Plotly Dash + `dash-mantine-components` 2.3.0, Mantine's default light theme, bordered cards
(`withBorder`, `shadow="sm"`, `radius="md"`), filled large buttons, a large centered container.

## Tabs

| Tab | What it does |
|-----|--------------|
| **Chat** | Pick one of the 57 PriMock57 consultations (auto-loads its ASR transcript) **or** paste a raw `Doctor:/Patient:` transcript, then **Run agent**. The agent's steps stream in as chat bubbles: draft → `get_checklist` / `get_patient_record` / `standardize_terminology` tool calls + results → final note. |
| **Agent Notes** | Renders an `EnrichedNote` visually: the note (markdown), checklist/patient-record badges, a critical-coverage table (✓/✗ + evidence), gaps & safety-flag alerts, a terminology-substitution table, and the summary. Shows the latest run or any saved `data/agent_notes/*.json`. |
| **Evaluation** | scenario_1's plain extraction vs scenario_2's enriched note, scored **head-to-head by a pairwise judge** (0–100) on coverage / completeness / enrichment / terminology / safety + a weighted **composite**, plus deterministic terminology counts. A grouped bar chart (corpus means), composite / win-rate / non-standard-term tiles, a per-consultation table (composite Δ + winner), and a per-consultation drill-down (per-dimension winners + the judge's rationale). Reads the `note_evaluations` table (written by `docker compose run --rm eval` and by live Chat runs). A separate **WER** section at the bottom shows scenario_1's ASR Word Error Rate against the PriMock57 ground truth (corpus + per-speaker tiles, a per-consultation chart and table) — re-derived by the same `eval` stage into `data/reports/wer_report.json`. |
| **Database** | Browse the Postgres tables backing the agent's tools (`checklist_items`, `patient_records`, `terminology_map`) plus the `note_evaluations` results, with an optional consultation-id filter. |

## Run

From `scenario_2/` (the frontend is a service in that compose file):

```bash
cp .env.example .env             # add ANTHROPIC_API_KEY (needed for the Chat tab)
docker compose run --rm ingest   # populate the Postgres tables (one-off)
docker compose run --rm eval     # score saved notes vs scenario_1 (optional; populates Evaluation tab)
docker compose up frontend       # then open http://localhost:8050
```

The **Database** and **Agent Notes** tabs work without an API key. The **Chat** tab needs
`ANTHROPIC_API_KEY` (the agent runs live); without it the app still loads and shows a notice.
The **Evaluation** tab shows the deterministic terminology/ROUGE metrics without a key, and adds
the pairwise-judge 0–100 dimensions + composite when one is set. A live Chat run also auto-evaluates
that consultation and persists it.

## How it works

`agent_io.py` is the only bridge to scenario_2 — it reuses the existing entry points
(`build_agent`, `INITIAL_TEMPLATE`, `load_transcript`, `load_config`, `primock_io`) and invokes
the compiled LangGraph **directly** (rather than `run_consultation`) so it can surface the
message log — the tool calls and results — to the chat. `app.py` is pure Dash UI. The agent is
compiled **once at startup**; each "Run" calls `AGENT.invoke(...)` inside a callback.

The Evaluation tab reuses `src/eval/` (the same module the `eval` stage uses): a live Chat run
calls `agent_io.evaluate_and_store(...)` to score the note and upsert its `note_evaluations`
row, and the tab reads those rows back with `agent_io.load_evaluations()`.

### Design choice: single Dash app that imports scenario_2 (vs. a separate backend API)

**Advantages**
- Simplest deployment — one container, one service, no extra HTTP API to define/version.
- Zero changes to scenario_2's `src/` — the UI reuses the exact functions the CLI uses.
- DB access is a direct `psycopg.connect(cfg.database_url)` in a callback — no serialization layer.

**Disadvantages**
- The image is heavier (it carries scenario_2's LLM deps), not just `dash`.
- An agent run **blocks a Dash worker** for its duration (no streaming/SSE). Fine for a
  single-user demo; a multi-user deployment would want a task queue or a dedicated backend.
