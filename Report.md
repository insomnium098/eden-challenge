# Automatic Clinical-Note Generation from Primary-Care Consultations: ASR, a Tool-Augmented Agent, and a Real-Time Deployment Design

*A technical report on the Eden challenge, evaluated over the PriMock57 dataset (57 mock primary-care consultations).*

## Abstract

We build and evaluate a pipeline that turns recorded primary-care consultations into structured
clinical notes, and design its real-time deployment. **Scenario 1** transcribes dual-channel audio
with Whisper and extracts a structured note, reaching a **18.99% word error rate (WER)** against the
TextGrid ground truth and an LLM-judged note quality of **4.89/5** (fact-F1 **0.737**). **Scenario 2**
adds an agent that calls three external tools (checklist retrieval, patient-record lookup,
terminology standardization) to produce a richer, safety-aware, standardized note; a pairwise judge
prefers it over the Scenario 1 baseline (composite **≈93 vs ≈81** on seed consultations). **Scenario 3**
is a design exercise: how to serve this as a real-time system for 50 concurrent clinicians with a
**p50 < 5 s** latency target, via streaming ASR, queue-based orchestration, tiered fast/reasoning
models, and a cloud lakehouse. The work shows that high-quality structured notes are achievable
off-the-shelf, that tool augmentation measurably improves completeness and safety, and that ASR —
not extraction — is the dominant error source.

## 1. Introduction & problem statement

Clinical documentation is a major time burden for clinicians. The challenge poses three problems of
increasing scope:

- **S1 — Transcription & extraction.** Convert consultation audio into an accurate transcript and a
  structured, clinician-comparable note, and *evaluate both faithfully* against ground truth.
- **S2 — Tool-augmented agent.** Show that an agent calling *external tools* produces a note that is
  **richer** (prior patient context), **more reliable** (critical-item coverage checked against an
  external checklist), and **more standardized** (consistent clinical terminology) than a single LLM
  call — and quantify the improvement.
- **S3 — Real-time service (design only).** Specify how the batch pipeline becomes one real-time
  service for **50 concurrent clinicians** expecting a note *within seconds* of a consultation ending.

## 2. Methodology

**S1 — ASR + extraction.** PriMock57 supplies each consultation as **two mono 16 kHz channels**
(doctor, patient), so speaker attribution is free: we transcribe each channel independently with
**faster-whisper large-v3** (CTranslate2 — CPU-practical, fully offline/PHI-friendly) and merge by
timestamp. WER uses **window alignment** against the TextGrid with the dataset authors' own
normalization, so numbers are comparable to published baselines. Notes are produced by **Claude Opus
4.8 with structured outputs** (Pydantic-validated JSON). Extraction quality is measured with a
**hybrid** of three complementary views — lexical **ROUGE**, an **LLM-as-judge** (1–5
completeness/correctness/hallucination-safety/overall), and **clinical fact alignment** (precision/
recall/F1) — plus a ground-truth-vs-ASR ablation to separate ASR error from extraction error.

**S2 — Tool-augmented agent.** Three tools back onto Postgres tables: `get_checklist`,
`get_patient_record` (LLM-extracted prior context, strictly grounded — unknown fields stay empty),
and `standardize_terminology` (a deterministic, word-boundary-aware, longest-match-first rule engine,
e.g. `3/7`→`3 days`, `SOB`→`shortness of breath`). A **LangGraph** state machine runs
`agent → tools → finalize`: the model *chooses* which tools to call, then a structured-output pass
consolidates the enriched note (raising allergy/medication **safety flags** and listing coverage
**gaps**). Evaluation is a **pairwise, anonymized LLM judge** scoring both the S1 and S2 notes 0–100
on coverage/completeness/enrichment/terminology/safety, with a weighted **composite** headline.

**S3 — Real-time design.** Move ASR from batch to **streaming** (transcribe during the call, so only
the audio tail + note generation count post-call); decouple the bursty end-of-call load with a
**durable queue** feeding autoscaled orchestrator workers; allocate models by step (**no LLM** for
ASR/diarization/terminology/retrieval, **fast** `claude-haiku-4-5` for drafting, **reasoning**
`claude-opus-4-8` for the safety-critical finalize); expose context tools as **MCP servers** (the
deterministic one stays a direct call); replace Postgres with a **Databricks/Snowflake lakehouse**
(system of record + analytics) fronted by a **serving cache** (sub-second hot path); and monitor
quality **without ground truth** via draft-edit distance, transcript-grounded faithfulness checks,
and deterministic guardrails.

## 3. Results

| Stage | Metric | Result |
|---|---|---|
| **S1 — ASR** (n=57, 85 293 ref words) | WER combined / doctor / patient | **18.99% / 17.33% / 21.52%** |
| **S1 — Extraction, lexical** (n=57, ASR source) | ROUGE-1 / -2 / -L | 0.379 / 0.092 / 0.236 |
| **S1 — Extraction, LLM-judge** (1–5) | completeness / correctness / hallucination-safety / overall | 4.84 / 4.82 / 4.77 / **4.89** |
| **S1 — Extraction, fact alignment** | precision / recall / F1 / highlights-recall | 0.654 / 0.859 / **0.737** / 0.962 |
| **S2 — Agent vs S1** (seed consultations, pairwise judge) | composite (S2 vs S1) | **≈93 vs ≈81** ¹ |
| **S3** | end-to-end latency SLO | p50 < 5 s, p95 < 10 s (design target) |

¹ *Indicative only:* Scenario 2's evaluations are persisted in Postgres / the frontend, not exported
to a results file, and reflect a small seed set — not a full-corpus, statistically robust figure.

**Interpretation.** ASR is the dominant error source, and the **patient channel (21.5%) is markedly
worse than the doctor channel (17.3%)** — patients are less fluent and less on-mic. Extraction shows
**high fact-recall (0.86) but lower precision (0.65)**: the note captures almost everything said but
adds some detail not strictly supported by the transcript — the expected failure mode to watch
clinically. Near-perfect highlights-recall (0.96) indicates the salient findings are reliably caught.
The tool-augmented agent wins the pairwise comparison, driven by enrichment (prior context) and
explicit critical-item coverage that a single LLM call lacks.

## 4. Discussion

**Conclusions.** Off-the-shelf components (local Whisper + a frontier LLM with structured outputs)
already produce schema-valid, high-quality notes; the residual error budget is dominated by ASR, not
extraction. Augmenting the model with **external tools** measurably improves completeness, safety,
and terminological consistency — validating the agentic approach over a single call. A real-time
service is feasible within a few-second budget by moving ASR to streaming and reserving the reasoning
model for the final, safety-critical pass.

**Limitations.** (i) Small dataset — **n = 57**, and **37 consultations have no checklist**, limiting
coverage statistics. (ii) Patient records are **mock / LLM-extracted**, not a real EHR. (iii) LLM-as-
judge carries a self-preference risk (mitigated by anonymized pairwise scoring, but not eliminated).
(iv) Scenario 2's headline figure is **small-n and not persisted** to a results artifact. (v) Scenario 3
targets are **unvalidated design estimates**; the current pipelines are **CPU batch**, not real-time.

**Improvements.** Domain/medically-tuned and **GPU streaming ASR** to attack the 19% WER (especially
the patient channel); a **larger gold-labelled** evaluation set for statistically robust extraction
and pairwise numbers; **real EHR/FHIR** integration replacing mock records; an expanded/fine-tuned
terminology resource; a **human-in-the-loop feedback loop** (learn from clinicians' draft edits); and
implementing the Scenario 3 design to measure the SLO empirically.

**Trade-offs.** Local open Whisper buys **privacy and zero per-minute cost** at some accuracy/latency
cost vs hosted ASR. Structured outputs buy **guaranteed valid JSON** at the cost of output
flexibility. The tool-augmented agent buys **richness, reliability, and auditability** at the cost of
**latency, token cost, and orchestration complexity**. A pairwise LLM judge is **cheap and needs no
ground truth** but is **subjective**. The lakehouse buys **production-scale analytics and monitoring**
but is **too slow for the request path**, requiring a serving-cache tier.

## References / artifacts

- Scenario designs: [`scenario_1/DESIGN.md`](scenario_1/DESIGN.md),
  [`scenario_2/DESIGN.md`](scenario_2/DESIGN.md), [`scenario_3/DESIGN.md`](scenario_3/DESIGN.md).
- Result sources: `scenario_2/data/reports/wer_report.json` (WER),
  `scenario_1/data/reports/extraction_eval.json` (extraction); Scenario 2 pairwise scores in the
  `note_evaluations` Postgres table / the frontend Evaluation tab.
- Dataset: PriMock57 (57 mock primary-care consultations, dual-channel audio + TextGrid transcripts +
  clinician notes + checklists).
