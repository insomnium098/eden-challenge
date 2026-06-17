# Eden Challenge — Clinical-Note Generation from Primary-Care Consultations

An end-to-end system that turns recorded primary-care consultations into structured clinical notes,
built over the [PriMock57](https://github.com/babylonhealth/primock57) dataset (57 mock
consultations). The work is organized as three self-contained **scenarios** of increasing scope:
transcription & extraction → a tool-augmented agent → a real-time deployment design.

📄 **Start with the [project report](Report.md)** — a concise summary of all three
scenarios: problems, methodology, results, limitations, and trade-offs.

## Deployment

This app has been deployed here: http://ec2-13-58-254-85.us-east-2.compute.amazonaws.com:8050/


## Scenarios

| # | Scenario | What it does | Docs |
|---|---|---|---|
| **1** | **ASR + structured extraction** | Transcribe dual-channel audio with Whisper `large-v3`, evaluate **WER** against the TextGrid ground truth, then extract a structured clinical note (JSON) per consultation with Claude Opus 4.8 and score it (LLM-judge + fact P/R/F1 + ROUGE). | [README](scenario_1/README.md) · [DESIGN](scenario_1/DESIGN.md) |
| **2** | **Tool-augmented note agent** | A LangGraph + Claude agent that drafts a note and calls **three external tools** — checklist retrieval, patient-record lookup, terminology standardization — for a richer, safety-aware, standardized note. Includes a Postgres backend and a Plotly Dash/Mantine web UI. | [README](scenario_2/README.md) · [DESIGN](scenario_2/DESIGN.md) · [Frontend](scenario_2/frontend/README.md) |
| **3** | **Real-time deployment design** | A design exercise (no code): how to serve this as a real-time service for **50 concurrent clinicians** at **p50 < 5 s** — streaming ASR, queue-based orchestration, tiered fast/reasoning models, MCP tools, and a cloud lakehouse. | [README](scenario_3/README.md) · [DESIGN](scenario_3/DESIGN.md) |

## Headline results

- **ASR:** 18.99% WER (doctor 17.33% / patient 21.52%) over 57 consultations.
- **Extraction:** LLM-judged overall **4.89/5**, fact-F1 **0.737**, highlights-recall **0.96**.
- **Agent vs baseline:** pairwise judge prefers the tool-augmented note, composite **≈93 vs ≈81**
  (seed consultations — indicative).

See [`Report.md`](Report.md) for the full results table and interpretation.

## Repository layout

```
.
├── Report.md          # scientific-style summary of all three scenarios
├── scenario_1/        # ASR + structured extraction (Docker Compose pipeline)
│   ├── README.md  ·  DESIGN.md
├── scenario_2/        # tool-augmented agent + Postgres + Dash frontend
│   ├── README.md  ·  DESIGN.md  ·  frontend/README.md
└── scenario_3/        # real-time deployment design (docs only — no compose)
    └── README.md  ·  DESIGN.md
```

Each scenario folder is a self-contained deliverable with its own design doc (rationale +
advantages/disadvantages). Scenarios 1 and 2 are runnable via **Docker Compose**; scenario 3 is a
documentation-only design exercise.

## Quickstart

**Prerequisites:** the PriMock57 dataset checked out next to this repo at `../primock57` (audio is
Git LFS — run `git lfs pull`), and an `ANTHROPIC_API_KEY` for the LLM stages.

```bash
# Scenario 1 — ASR → WER → extraction → extraction eval
cd scenario_1
cp .env.example .env            # add ANTHROPIC_API_KEY
docker compose run --rm all

# Scenario 2 — ingest tools data, run the agent, then the web UI
cd ../scenario_2
cp .env.example .env            # add ANTHROPIC_API_KEY
docker compose run --rm ingest  # populate Postgres tool tables
docker compose run --rm agent   # draft + enrich notes
docker compose up frontend      # then open http://localhost:8050
```

See each scenario's README for individual stages, configuration, and the full set of compose
services.

## Stack

faster-whisper (Whisper large-v3) · Claude Opus 4.8 (structured outputs) · LangGraph ·
PostgreSQL · Plotly Dash + dash-mantine-components · Docker Compose. The proposed production
deployment (scenario 3) adds streaming ASR, a durable queue, `claude-haiku-4-5` for fast drafting,
MCP tool servers, and a Databricks/Snowflake lakehouse.
