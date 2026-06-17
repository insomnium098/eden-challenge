# Scenario 1 — Design

## Problem

Build, over PriMock57 (57 mock primary-care consultations), (1) a working ASR pipeline with
WER evaluation against the TextGrid ground truth, (2) a structured extraction pipeline
producing one JSON per consultation, and (3) an evaluation of extraction quality against the
clinician-written notes.

## The dataset insight that shapes everything

PriMock57 ships audio as **two mono 16 kHz channels per consultation** —
`{cid}_doctor.wav` and `{cid}_patient.wav` — with a matching TextGrid per channel. That means
**speaker attribution is free**: transcribe each channel independently and merge by timestamp.
We never run diarisation, so there is no diarisation error to propagate, the WER comparison is
per-speaker-clean, and the extraction stage receives an accurately speaker-labelled transcript.

`cid = dayN_consultationNN` is the shared key across `audio/`, `transcripts/`, and `notes/`.

## Pipeline

```
audio (2 channels) ──Whisper large-v3──► per-channel words+segments
                                              │
                          ┌───────────────────┴───────────────────┐
                          ▼                                        ▼
            merge by timestamp ►  speaker-labelled         window-align to TextGrid
                  transcript                                utterances ► jiwer WER
                          │                                        │
                          ▼                                  wer_report.{csv,json}
        Claude Opus 4.8 (structured outputs)
                          │
                          ▼
        extractions/{cid}.json  (structured note + narrative_note)
                          │
            ┌─────────────┼─────────────────────────┐
            ▼             ▼                          ▼
       ROUGE/BERTScore   LLM-as-judge        clinical fact P/R/F1
       vs clinician note (1-5 rubric)        + highlights recall
                          │
                          ▼
              extraction_eval.{csv,json}
```

### Stage 1 — ASR + WER

- **Model: Whisper `large-v3` via faster-whisper (CTranslate2).** large-v3 is the strongest
  open Whisper for British-English medical speech and gives word-level timestamps. We use the
  **faster-whisper** backend rather than WhisperX: same weights, but it runs on CTranslate2
  (no torch / pyannote), so the Docker image is small and CPU inference is practical, and it
  still provides native word timestamps + Silero VAD. (WhisperX remains a drop-in alternative
  if forced alignment quality matters more than image size.)
- **Pluggable backend (`ASR_BACKEND`).** The same pipeline also runs against **OpenAI's hosted
  Whisper** (`ASR_BACKEND=openai`, `whisper-1`) for a zero-local-compute option. `whisper-1` is
  required because the WER stage needs word timestamps, which the `gpt-4o-*-transcribe` models
  don't return. Local large-v3 stays the default: better WER, offline, no per-minute cost.
- **25 MB limit → silence-aware chunking.** A channel over OpenAI's 25 MB per-request cap is split
  into contiguous sub-limit chunks at the quietest points (lowest-energy 100 ms window within a
  ±15 s search), transcribed separately, then stitched back with every timestamp **offset by the
  chunk's start** so the merged stream stays in global time and WER window-alignment is unaffected.
  Contiguous cuts (vs. overlap) avoid any dedup bookkeeping; `openai_max_bytes` is configurable so
  the path can be exercised end-to-end without a genuinely oversized file.
- **Resumable ASR.** `run_asr` skips consultations that already have both outputs and transcribes
  only what's pending (`--overwrite` to force) — important now that one oversized channel costs
  several API calls.
- A medical `initial_prompt` biases decoding toward clinical vocabulary to reduce drug-name /
  abbreviation errors.
- **WER protocol — window alignment.** For each annotated reference utterance `[from, to]` we
  collect the ASR words from the same channel overlapping that window, concatenate in time
  order, and score with `jiwer`. Restricting the hypothesis to annotated-speech windows keeps
  the comparison fair (it excludes silence and `<UNIN/>` gaps the annotators left blank) while
  using a **single** transcription pass. Both sides are normalised with the dataset authors'
  own `preprocess_text`, so our references match their intended protocol. The repo's
  clip-based protocol (`extract_utterances.py`) is documented as the faithful alternative.
- We **reuse the dataset's own utilities** (`get_utterances_textgrid`, `strip_transcript_tags`,
  `preprocess_text`, the `get_combined_transcript` merge pattern), vendored into
  `src/primock_io.py`.

### Stage 2 — Structured extraction

- **Claude Opus 4.8 with structured outputs** (`messages.parse` + a Pydantic schema), adaptive
  thinking, and a cache-control system prompt reused across all 57 calls. Structured outputs
  guarantee schema-valid JSON every time.
- The **schema** mirrors the clinician note's section structure (presenting complaint, HPC,
  associated symptoms, PMHx, meds, allergies, family/social history, examination, impression,
  plan, safety netting) **plus a `narrative_note`** in terse clinician style for direct
  comparison with the reference note. Absent information is empty — never invented.
- An **input switch** (`extraction.input = asr | ground_truth`) lets us feed either the ASR
  transcript or the TextGrid reference, enabling a clean ASR-vs-oracle ablation.

### Stage 3 — Extraction evaluation (hybrid)

The clinician notes are terse free-text shorthand ("3/7 hx of diarrhea"), so a single metric
is misleading. We combine three complementary views:

- **LLM-as-judge** (Opus 4.8) scores completeness, correctness, hallucination-safety and
  overall (1–5), and lists missed and hallucinated facts. The judge is grounded on the
  **transcript**, so hallucination is measured against what was actually said, not against the
  deliberately incomplete note.
- **Clinical fact alignment** decomposes both notes into atomic facts and computes
  **precision / recall / F1**, plus **highlights recall** against the clinician's own
  `highlights` key-facts — an objective, interpretable anchor.
- **Lexical** ROUGE-1/2/L (optional BERTScore) of the narrative note vs the clinician note,
  comparable to the automatic metrics in the PriMock note-generation work.

## Advantages

- **Dual-channel = free, accurate speaker labels** — no diarisation error; cleaner WER and a
  speaker-tagged transcript that improves extraction.
- **Whisper large-v3, local** — best open WER on this domain, word timestamps, no per-minute
  API cost, fully offline/private (PHI-friendly). faster-whisper keeps it lightweight.
- **Faithful, comparable WER** — reuses the dataset authors' parsing and normalisation, so the
  numbers mean what they mean in the PriMock papers.
- **Guaranteed-valid structured JSON** — structured outputs + Pydantic; the narrative field
  enables direct comparison to the clinician note.
- **Hybrid evaluation** — the LLM judge captures semantic completeness/hallucination that
  ROUGE misses; fact-F1 and highlights-recall give objective grounding; ROUGE ties back to
  published baselines. The **ground-truth-vs-ASR ablation** separates ASR error from
  extraction error.
- **Reproducible** — one-command Docker Compose; deterministic config with env overrides.

## Disadvantages / risks (and mitigations)

| Risk | Mitigation |
|------|------------|
| **CPU-only in Docker on macOS** — large-v3 is slow without a GPU | Documented native + CUDA paths; model-weight cache volume; `--limit`/`--only` for quick runs |
| **Medical vocabulary errors** (drug names, abbreviations) | `initial_prompt` biasing; the ground-truth-vs-ASR ablation quantifies the downstream cost |
| **LLM-judge self-preference** (Opus extracts *and* judges) | Judge grounded on the transcript; independent ROUGE + fact-F1 reported alongside; `judge_model` is configurable for a cross-family judge |
| **Window-alignment WER vs clip-based** can differ slightly at boundaries | Clip-based protocol documented as a faithful drop-in; both share the same normalisation |
| **Cost** — 3 Opus calls/consultation (extract + judge + facts) | Prompt caching of frozen system prompts; `--lexical-only` and `--limit` for cheap iterations; Batches API is an easy add for the non-interactive runs |
| **Reference notes are incomplete** — they omit much that was said | Judge told not to penalise correct, transcript-supported detail the note omits; fact-recall is computed *into* the candidate, precision *into* the reference |

## Key files

```
src/primock_io.py          dataset I/O (vendored PriMock utils)
src/asr/transcribe.py      faster-whisper large-v3 per channel
src/asr/merge.py           timestamp merge -> speaker-labelled transcript
src/eval_asr/wer.py        window-aligned jiwer WER
src/extract/schema.py      Pydantic clinical-note schema
src/extract/extract.py     Opus 4.8 structured extraction
src/eval_extract/judge.py  LLM-as-judge
src/eval_extract/facts.py  fact P/R/F1 + highlights recall
src/eval_extract/lexical.py ROUGE / BERTScore
scripts/run_*.py           per-stage CLIs + run_all.py orchestrator
```
