# Scenario 3 — Real-time clinical-note service for 50 concurrent clinicians

This document describes how the batch pipelines of scenario_1 (ASR) and
scenario_2 (note agent) become **one real-time service** that returns a draft note **within seconds
of a consultation ending**, for **50 clinicians at once**.

## Problem & target SLO

| | Today (scenarios 1 & 2) | scenario_3 target |
|---|---|---|
| ASR | `faster-whisper` large-v3, CPU/int8, **batch**, files on disk | **streaming** during the call, GPU |
| Note agent | LangGraph, `run_consultation()` **synchronous**, blocks a worker | async workers behind a queue |
| Coupling | two repos, manual `transcripts_asr/*.json` hand-off | **one project**, transcript streamed in-process |
| Data | Postgres | **cloud lakehouse** (Databricks/Snowflake) + serving cache |
| Users | 1 (Dash app "not multi-user") | **50 concurrent** |

**SLO (design target, to be validated):** time from *end-of-consultation* to *draft note ready* —
**p50 < 5 s, p95 < 10 s**. Load is **bursty** (clinic slots end together), not a steady 50 rps —
this drives the queue + autoscale choices below.

**The insight that makes "seconds" achievable:** move ASR from batch to **streaming**. Transcribe
*during* the consultation so that when it ends, only the short audio tail + the LLM note generation
remain on the clock. The two scenarios merge into one project so the transcript flows straight from
ASR into the orchestrator — no file hand-off.

---

## 1. System diagram & communication patterns

**One project, internal service boundaries.** Three communication patterns, each chosen per hop:
**streaming** (audio↔ASR), **sync request/response** (client reads, tool reads), **queue-based**
(the end-of-call burst → workers).

```mermaid
flowchart LR
  subgraph Client
    C[Clinician device / EHR]
  end
  C <-->|"① streaming audio (WS/gRPC)"| GW[API Gateway / BFF]
  GW <-->|stream| ASR[Streaming ASR service<br/>GPU pool, dual-channel]
  ASR --> SS[(Session store<br/>live transcript)]
  GW -->|"② sync: status / fetch note"| NOTE[(Note store)]
  GW -->|"③ consultation-ended event"| Q[[Durable queue<br/>Kafka / SQS / Redis Streams]]
  Q --> ORC[Orchestrator workers<br/>LangGraph: draft→tools→finalize]
  SS --> ORC
  ORC <-->|tool calls| TOOLS[Tool services<br/>checklist · patient-record · terminology]
  TOOLS --> CACHE[(Serving cache<br/>Redis / feature serving)]
  CACHE -.warmed from.-> LAKE[(Cloud lakehouse<br/>Databricks / Snowflake)]
  TOOLS --> EHR[(EHR / FHIR)]
  ORC <-->|fast + reasoning| LLMGW[LLM gateway → Anthropic]
  ORC --> NOTE
  ORC -.async telemetry.-> LAKE
```

<details><summary>ASCII fallback of the architecture</summary>

```
 Clinician/EHR <==① streaming audio==> API Gateway <==stream==> Streaming ASR (GPU)
      ^  |                                  |                          |
      |  | ② sync (status / fetch note)     | ③ ended-event            v
      |  v                                  v                    Session store
   Note store <------------------------ Durable queue ----> Orchestrator workers
                                                              | (LangGraph)   |
                                              tool calls ----/                 \---- LLM gateway
                                                   |                                (fast+reasoning)
                                            Tool services -> Serving cache <~ warmed ~ Lakehouse
                                                   \-> EHR/FHIR        (Databricks/Snowflake)
                                  Orchestrator --- async quality telemetry ---> Lakehouse
```
</details>

**One consultation's lifecycle:**

```mermaid
sequenceDiagram
  participant Cl as Clinician
  participant GW as Gateway
  participant ASR as Streaming ASR
  participant Q as Queue
  participant W as Orchestrator worker
  participant T as Tools/Cache
  participant L as LLM gateway
  Cl->>ASR: ① audio stream (during call)
  ASR-->>Cl: partial transcript (live)
  Cl->>GW: consultation ended
  GW->>ASR: flush tail
  GW->>Q: ③ ended-event {consultation_id}
  Q->>W: dequeue
  W->>T: ② get_checklist / get_patient_record (sync, cached)
  W->>L: draft + tool-routing (fast model)
  W->>L: finalize structured note (reasoning model, streamed)
  L-->>Cl: note tokens stream in
  W-->>GW: note persisted
```

**Why each pattern:** streaming keeps audio latency off the post-call clock; **sync** request/response
suits low-latency reads (status, cached tool data); **queue** decouples the bursty end-of-call spike
from worker capacity and provides at-least-once delivery + retries + a dead-letter queue.

---

## 2. Tools as services — MCP vs. direct API

Today the three tools (`scenario_2/src/agent/tools.py`) are in-process LangChain functions over
Postgres. As network services:

| Tool | Nature | Exposure | Why |
|---|---|---|---|
| `standardize_terminology` | deterministic regex, **no LLM**, hot path | **direct API / in-process lib** | an MCP protocol hop adds latency for zero benefit on a pure function |
| `get_checklist` | reference-data read | **MCP server** | reusable, model-discoverable, governed, swappable backend |
| `get_patient_record` | becomes a real **EHR/FHIR** lookup | **MCP server** | same, plus a clean PHI/audit boundary around the patient system |

**Decision rule:** *MCP when the tool is a reusable, model-facing capability you want
discoverable / portable / governed across agents; direct API when it's latency-critical or a purely
internal deterministic function.* (The MCP serialization hop is fine for a cached DB read, not for
the hot deterministic pass.) All tool services sit behind the gateway with per-clinician scoping.

**Where tools read from:** the data lives in the **lakehouse** (system of record) but is served
through a **low-latency cache** — a raw warehouse query (hundreds of ms+) blows the sub-second tool
budget. Near-static reference data (checklist, terminology) is cache-warmed; per-session patient
context is fetched once and pinned for the session.

### Data platform — cloud lakehouse instead of Postgres

Postgres is replaced by a **Databricks (Delta Lake)** or **Snowflake** lakehouse as the single
shared store for the merged project. The four tables map directly:
`checklist_items`, `patient_records`, `terminology_map`, `note_evaluations` → lakehouse tables;
transcripts + generated notes → lakehouse (or object store referenced from it).

**Two-tier access is the key point:** lakehouse = system of record + heavy **analytics/monitoring**;
**serving cache** = the sub-second hot path. *Never put the warehouse in the request path.* A
lakehouse fits *this* system because §5's reference-free quality monitoring is fundamentally an
analytics problem over every note/edit/transcript — exactly what Databricks/Snowflake do well (SQL,
notebooks, scheduled LLM-judge jobs, and streaming ingest via Delta Live Tables / Snowpipe).

---

## 3. Model allocation & latency budget

| Pipeline step | Model class | Budget (post-call) |
|---|---|---|
| Streaming ASR | **none** (streaming Whisper) | ~0 — runs during the call; only the tail flush counts |
| Diarization / channel split | **none** — dual channels = free speaker labels (as scenario_1) | 0 |
| Terminology standardization | **none** — regex | < 50 ms |
| Checklist / patient-record retrieval | **none** — cache reads over lakehouse/EHR | tens of ms |
| ASR tail flush | none | ~0.5 s |
| Draft note + tool-routing loop | **fast** — `claude-haiku-4-5` | ~2.5 s |
| Finalize structured note (safety-critical) | **reasoning** — `claude-opus-4-8` | ~3.5 s |
| I/O / overhead | — | ~0.8 s |
| **Total** | | **≈ 7.5 s p50, headroom to 10 s p95** |

**Tiered/cascade routing:** the routine drafting/tool loop runs on the **fast** model; the system
escalates to the **reasoning** model for the final note and whenever coverage/confidence is low.
**Perceived** latency is cut further by **streaming the note tokens** to the clinician — first token,
not full note. (All numbers are design targets to validate, not measurements.)

---

## 4. Scaling, failure handling, writing-style adaptation

**Scaling.** Stateless orchestrator workers behind the queue, **autoscaled on queue depth** (absorbs
the bursty end-of-slot spike). ASR scaled separately on a **GPU pool** with sticky WebSocket sessions
— it is the heavy tier (vs. scenario_1's CPU/int8 batch default). LLM throughput is governed by an
**LLM gateway** (concurrency control + provider rate limits) plus the fast/reasoning split; a
**batch API** path handles non-real-time reprocessing. A **serving cache** fronts the lakehouse so
the warehouse never sits in the hot path and scales for analytics independently. Size for **peak
concurrent + queue smoothing**, not steady 50 rps.

**Failure handling — when a tool call fails mid-pipeline:**
- Tools are **non-fatal**: on timeout/error the agent proceeds and flags the note *"context
  unavailable"* rather than failing the run — generalizing today's `available=False` behavior.
- Per-tool **timeout + retry with backoff** and a **circuit breaker** per service; idempotent reads;
  `max_tool_iterations` already bounds the loop.
- The queue gives **at-least-once delivery + DLQ**; a crashed worker's job is redelivered. Notes are
  keyed by `consultation_id`, so reprocessing is an idempotent upsert (as `note_evaluations` already
  is).
- LLM failures: retry → **fall back across tiers** (reasoning↔fast) → persist *"transcript + partial
  note saved, retry queued"* and surface it. **Always persist the transcript** so work is never lost.

**Adapting to clinician writing styles.** A per-clinician **style profile**: few-shot exemplars from
that clinician's accepted notes and their edits are injected into the finalize prompt; note
template/structure is configurable per clinician/specialty; the **draft→signed diff** is the
adaptation signal. Personalize **style/format only** — clinical **content** stays model-driven so
style tuning never changes facts. Prompt/context personalization first; no per-clinician fine-tuning
needed initially.

---

## 5. Monitoring note quality **without ground truth**

In production there is no PriMock57 reference note. Every signal below is written **async to the
lakehouse**, where scheduled Databricks/Snowflake jobs aggregate them into per-clinician / per-cohort
quality dashboards and drift alerts — the analytics workload the warehouse choice is *for*.

- **Edit distance / acceptance rate** *(primary proxy)* — how much the clinician changes the draft
  before signing; low edit ⇒ high quality. Tracked per clinician/section over time.
- **Reference-free LLM-as-judge** — the scenario_2 judge re-pointed at **transcript-grounded** rubrics:
  *"is every claim supported by the transcript?"* (hallucination) and *"are critical checklist items
  covered?"* Sampled / async, off the hot path.
- **Deterministic guardrails (no LLM, on 100% of notes)** — non-standard-term count, checklist
  coverage %, safety-flag presence, schema validity, empty-section/length checks — all already in
  `scenario_2/src/eval/`. Cheap, run on every note.
- **Faithfulness/grounding score** — fraction of note facts entailed by the transcript (generalizing
  scenario_2's fact-alignment) to catch hallucination, the key clinical risk.
- **Operational signals** — SLO adherence, tool failure/degrade rate, model-escalation rate,
  regenerate/reject rate.
- **Human-in-the-loop** — the note is always a **draft the clinician reviews and signs** (not
  autonomous); plus sampled clinical audit and drift alerts. Accepted/edited notes feed back as style
  exemplars (closing the loop with §4).

---

## Advantages / Disadvantages

**Advantages**
- One merged project removes the brittle inter-scenario file hand-off and gives a single shared data layer.
- Streaming ASR moves almost all latency off the post-call clock.
- The queue absorbs the bursty end-of-slot load and adds durability + retries.
- Tiered fast/reasoning routing meets the SLO at lower cost; token streaming improves perceived latency.
- The MCP tool boundary makes context sources reusable, discoverable, and governable.
- Graceful tool degradation: one flaky dependency never blocks a note.
- The lakehouse makes reference-free quality monitoring across the whole corpus a first-class analytics workload.

**Disadvantages / risks (+ mitigation)**

| Risk | Mitigation |
|---|---|
| Streaming ASR is more complex & GPU-cost-heavy than batch CPU | dedicated GPU pool; only the tier that needs it |
| Reasoning-model finalize is the latency long-pole | stream tokens; escalate to reasoning selectively |
| LLM provider rate limits cap real concurrency | LLM gateway + fast tier + batch API for non-real-time |
| MCP hop adds latency | direct call for the hot deterministic tool |
| A warehouse is too slow for hot-path reads | serving-cache tier in front; warehouse for analytics only |
| No ground truth ⇒ monitoring is *proxy*, not *truth* | mandatory human sign-off + sampled clinical audit |
| PHI everywhere raises compliance burden | gateway auth, per-clinician scoping, audit logs, lakehouse governance (e.g. Unity Catalog) |

---

## Key components (evolution of scenarios 1 & 2)

| Component | From | Becomes in scenario_3 |
|---|---|---|
| ASR | scenario_1 `src/asr/` — faster-whisper large-v3, batch | streaming ASR service, GPU pool, dual-channel kept |
| Orchestrator | scenario_2 `src/agent/graph.py` — sync 3-node graph | async workers behind a queue; fast→reasoning cascade |
| Tools | scenario_2 `src/agent/tools.py` over Postgres | MCP servers (checklist, patient/EHR) + direct lib (terminology), cache-served |
| Eval | scenario_2 `src/eval/` — offline, ground-truth | reference-free production monitoring in the lakehouse |
| Data | Postgres (4 tables) | Databricks/Snowflake lakehouse + serving cache |
| Client | single Dash app ("not multi-user") | gateway/BFF + streaming client for 50 clinicians |
| Models | `claude-opus-4-8` only | `claude-haiku-4-5` (draft/route) + `claude-opus-4-8` (finalize) |
