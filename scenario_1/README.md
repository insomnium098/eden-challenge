# Scenario 1 — PriMock57 ASR + Structured Clinical Extraction

An end-to-end pipeline over the [PriMock57](https://github.com/babylonhealth/primock57)
dataset of 57 mock primary-care consultations:

1. **ASR** — transcribe the audio with Whisper `large-v3` and **evaluate WER** against the
   TextGrid ground truth.
2. **Extraction** — produce a **structured clinical note (JSON) per consultation** with
   Claude Opus 4.8.
3. **Extraction evaluation** — score each note against the clinician-written reference with a
   **hybrid** of LLM-as-judge, clinical fact precision/recall/F1, and ROUGE.

See [`DESIGN.md`](DESIGN.md) for the rationale and the advantages/disadvantages of this
approach.

## Prerequisites

- The PriMock57 dataset checked out next to this repo, i.e. `../../primock57` relative to
  `scenario_1/` (the audio is Git LFS — run `git lfs pull` so the `.wav` files are real).
- An `ANTHROPIC_API_KEY` for stages 2–3 (stage 1 needs no key).

## Run with Docker (recommended)

```bash
cd scenario_1
cp .env.example .env          # add your ANTHROPIC_API_KEY
docker compose run --rm all   # ASR -> WER -> extraction -> extraction eval
```

Individual stages:

```bash
docker compose run --rm asr      # transcribe all consultations  -> data/transcripts_asr/
docker compose run --rm wer      # WER report                    -> data/reports/wer_report.*
docker compose run --rm extract  # structured JSON per consult.  -> data/extractions/
docker compose run --rm eval     # hybrid extraction eval        -> data/reports/extraction_eval.*
```

> macOS note: Docker has no GPU passthrough, so Whisper runs **CPU-only (int8)** and the full
> 57-consultation ASR pass is slow (leave it running). On a CUDA host, set
> `S1_ASR__DEVICE=cuda` and `S1_ASR__COMPUTE_TYPE=float16` in `.env` and add a GPU reservation
> to `docker-compose.yml`. The compose file mounts `../../primock57` read-only and persists the
> downloaded model weights in the `whisper-cache` volume.

## Run locally (no Docker — uses native Apple-Silicon/host acceleration)

```bash
cd scenario_1
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PRIMOCK_ROOT=../../primock57
export ANTHROPIC_API_KEY=sk-ant-...

python scripts/run_all.py --only day1_consultation01   # one consultation, end-to-end
python scripts/run_all.py                               # full corpus
```

Handy flags: `--only <cid[,cid...]>`, `--limit N`, `--source {asr,ground_truth}`,
`--skip-asr`, `--lexical-only`. Each stage script (`scripts/run_*.py`) is also runnable
standalone with `--help`.

## Outputs (`data/`)

| Path | Contents |
|------|----------|
| `transcripts_asr/{cid}.json` | per-channel word + segment level ASR |
| `transcripts_asr/{cid}.txt`  | merged speaker-labelled transcript (extraction input) |
| `extractions/{cid}.json`     | structured clinical note + metadata |
| `reports/wer_report.{csv,json}` | per-consultation / per-speaker / corpus WER |
| `reports/extraction_eval.{csv,json}` | ROUGE + judge scores + fact P/R/F1 + highlights recall |

## Ablation: how much does ASR error cost the extraction?

Run extraction from the **ground-truth** transcript instead of the ASR output and compare:

```bash
python scripts/run_extraction.py --source ground_truth --overwrite
python scripts/run_extraction_eval.py
```

Ground-truth-fed scores should be ≥ ASR-fed scores; the gap quantifies the downstream impact
of ASR errors.

## Tests

```bash
pip install pytest
PRIMOCK_ROOT=../../primock57 pytest tests/ -q
```

The smoke suite covers the dataset I/O, transcript merge, WER mechanics, schema and ROUGE — no
GPU or API key required.

## Choosing the ASR engine

Whisper can run **locally** (default) or via **OpenAI's hosted API** — pick with `ASR_BACKEND`
in `.env`:

```dotenv
# Local Whisper large-v3 — best WER, offline, no per-minute cost (default)
ASR_BACKEND=faster-whisper
```

```dotenv
# OpenAI hosted Whisper — simplest, no local compute (~$0.006/min)
ASR_BACKEND=openai
OPENAI_API_KEY=sk-...
OPENAI_ASR_MODEL=whisper-1     # keep whisper-1: it returns the word timestamps the WER stage needs
```

Then run Stage 1 as usual: `docker compose run --rm asr && docker compose run --rm wer`.

| Variable | Purpose | Default |
|----------|---------|---------|
| `ASR_BACKEND` | `faster-whisper` (local) or `openai` (hosted) | `faster-whisper` |
| `OPENAI_API_KEY` | required when `ASR_BACKEND=openai` | — |
| `OPENAI_ASR_MODEL` | hosted model | `whisper-1` |

Notes:
- **Use `whisper-1`** for the hosted backend. The newer `gpt-4o-*-transcribe` models don't return
  word-level timestamps, so the WER alignment would be empty (a warning is printed).
- OpenAI caps each request at **25 MB** (~13 min at 16 kHz). Longer channels are **automatically
  split into sub-limit chunks on silence**, transcribed separately, and stitched back with
  timestamps offset into global time — no manual splitting, and WER alignment is unaffected.
  Tune with `openai_chunk_seconds` / `openai_max_bytes` in `config.yaml`.
- Local runs aren't auto-loaded from `.env`: `export ASR_BACKEND=openai OPENAI_API_KEY=sk-...`.

`run_asr` is **resumable**: it skips consultations that already have both a `.json` and `.txt`
in `data/transcripts_asr/` and only transcribes the rest. Pass `--overwrite` to redo everything.

## Choosing the Claude model

Set `ANTHROPIC_MODEL` in `.env` to pick which Claude model does the extraction (and, by
default, the LLM-as-judge):

```dotenv
# .env
ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-sonnet-4-6      # faster / cheaper than the Opus default
```

```dotenv
# Cheapest option — Haiku has no adaptive thinking, so disable it:
ANTHROPIC_MODEL=claude-haiku-4-5
ANTHROPIC_THINKING=disabled
```

Then run as usual: `docker compose run --rm extract` / `docker compose run --rm eval`.

| Variable | Purpose | Default |
|----------|---------|---------|
| `ANTHROPIC_MODEL` | model for extraction + judge | `claude-opus-4-8` (from `config.yaml`) |
| `ANTHROPIC_JUDGE_MODEL` | run the judge on a *different* model (reduces self-preference bias) | follows `ANTHROPIC_MODEL` |
| `ANTHROPIC_THINKING` | `adaptive` (Opus 4.6+/Sonnet 4.6) or `disabled` (use for Haiku 4.5) | `adaptive` |

Examples — extract with Sonnet but judge with Opus (cross-model evaluation):

```dotenv
ANTHROPIC_MODEL=claude-sonnet-4-6
ANTHROPIC_JUDGE_MODEL=claude-opus-4-8
```

**Local (non-Docker) runs** don't auto-read `.env`, so export the vars (or source the file):

```bash
export ANTHROPIC_MODEL=claude-sonnet-4-6
# or: set -a && source .env && set +a
python scripts/run_extraction.py --only day1_consultation01
```

## Configuration

Defaults live in [`config.yaml`](config.yaml); any value can be overridden with an `S1_`
environment variable (e.g. `S1_ASR__MODEL=base`, `S1_EXTRACTION__INPUT=ground_truth`). Key
knobs: ASR model/device/compute_type, the medical `initial_prompt`, the LLM model/effort, and
`extraction.input`.
