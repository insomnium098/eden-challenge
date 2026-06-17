"""The LangGraph agent: draft -> retrieve checklist (tool) -> validate -> finalize.

Flow
----
1. ``agent`` — Claude (bound to the ``get_checklist`` tool) drafts a consultation note
   from the transcript and decides to call the tool to fetch the checklist.
2. ``tools`` — LangGraph's ToolNode runs ``get_checklist`` against Postgres and feeds the
   result back; control returns to ``agent`` until it stops calling tools (capped by
   ``max_tool_iterations``).
3. ``finalize`` — a clean structured-output call consolidates the transcript, the agent's
   draft/analysis and the retrieved checklist into the ``EnrichedNote`` (note + per-item
   critical coverage + flagged gaps). Finalize builds a fresh prompt rather than replaying
   the tool-loop messages, so there are no dangling tool-call/tool-result pairs.

This is what makes the note *more reliable than a single call*: critical coverage is
checked against an external source and gaps are surfaced instead of hidden.
"""
from __future__ import annotations

import json
from typing import Annotated, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode

from src.agent.schema import EnrichedNote
from src.agent.tools import get_checklist, get_patient_record, standardize_terminology
from src.llm import make_llm

AGENT_SYSTEM = """\
You are an experienced UK primary-care clinician acting as a medical scribe with access \
to tools. You are given the transcript of one consultation (lines labelled "Doctor:" and \
"Patient:").

Do the following:
1. Draft a concise consultation note in clinician shorthand, using ONLY information stated \
or clearly implied in the transcript. Never invent findings, diagnoses or history.
2. Call the get_checklist tool with the consultation id to retrieve the checklist of items \
tagged critical / non_critical / irrelevant for this consultation.
3. Call the get_patient_record tool with the consultation id to retrieve the patient's prior \
context (demographics, prior conditions, medications, allergies). Use it to enrich the note: \
add a brief background line for relevant prior conditions / regular medications, and check the \
plan against known allergies and current medications for safety concerns (e.g. prescribing a \
drug the patient is allergic to, or an interaction). Do NOT invent prior context the record \
does not contain.
4. Call the standardize_terminology tool with your draft note text to map colloquial or \
abbreviated terms to their standard equivalents (e.g. "tummy" -> "abdomen", "3/7" -> "3 days", \
"SOB" -> "shortness of breath"). Adopt the standard terms in the final note; use judgement on \
ambiguous terms rather than accepting every replacement blindly.
5. Compare your draft against the CRITICAL items. For each critical item, decide whether the \
transcript supports it and whether your note covers it. If a critical item is supported by \
the transcript but missing from your note, add it. If a critical item is NOT supported by \
the transcript, do not fabricate it — it is a genuine gap to flag.

Always call get_checklist, get_patient_record and standardize_terminology before finishing. \
If a tool reports the data is unavailable, say so rather than guessing."""

INITIAL_TEMPLATE = """\
Consultation id: {cid}

Transcript:
{transcript}

Draft the consultation note, then call get_checklist("{cid}") and get_patient_record("{cid}") \
to validate critical-item coverage and enrich the note with prior patient context, and \
standardize_terminology(<your draft note>) to standardize the terminology."""

FINALIZE_SYSTEM = """\
You produce the final structured consultation note for this consultation. Use the transcript \
as ground truth, the retrieved checklist to drive critical-item coverage, the patient record \
for prior context, and the draft/analysis as a starting point.

Rules:
- The note must cover every critical item that the transcript supports; weave them in naturally.
- Do NOT add any critical item that the transcript does not support — list those in `gaps`.
- `critical_coverage` has one entry per critical checklist item with covered=true/false and the \
evidence phrase from your note (or '' if uncovered).
- If the checklist was unavailable, set checklist_available=false, leave critical_coverage and \
gaps empty, and still return the best note from the transcript.
- Use the patient record (if available) to add brief relevant background and to populate \
`safety_flags` with allergy / medication / contraindication concerns you notice when comparing \
the plan against the patient's allergies and current medications. Set patient_record_available \
to reflect whether a record was returned. Do NOT invent prior context; `safety_flags` is [] \
when there is nothing to flag or no record.
- Write the note in standard terminology using the terminology tool's result; record the \
colloquial/abbreviated terms you standardized in `terminology_substitutions` (term -> standard), \
or [] if none."""

FINALIZE_TEMPLATE = """\
Consultation id: {cid}

Transcript:
{transcript}

Retrieved checklist (JSON; null if none was available):
{checklist}

Retrieved patient record (JSON; null if none was available):
{patient_record}

Terminology standardization (JSON; null if not run) — standardized_text + substitutions:
{terminology}

Your draft note and analysis so far:
{draft}

Now produce the final structured note."""


class AgentState(TypedDict):
    consultation_id: str
    transcript: str
    messages: Annotated[list, add_messages]
    final: Optional[dict]


def _text(message) -> str:
    content = message.content
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(
            b.get("text", "") for b in content if isinstance(b, dict) and b.get("type") == "text"
        )
    return str(content)


def _last_tool(messages, name: str) -> Optional[dict]:
    """Return the most recent result of the named tool, parsed to a dict (or None)."""
    for m in reversed(messages):
        if getattr(m, "type", None) == "tool" and getattr(m, "name", None) == name:
            content = m.content
            if isinstance(content, str):
                try:
                    return json.loads(content)
                except json.JSONDecodeError:
                    return {"raw": content}
            return content
    return None


def build_agent(cfg):
    """Compile and return the LangGraph app for the given config."""
    llm = make_llm(cfg)
    tools = [get_checklist, get_patient_record, standardize_terminology]
    llm_with_tools = llm.bind_tools(tools)
    # Finalize emits the full EnrichedNote (note + one critical_coverage entry per critical item +
    # gaps + safety_flags + terminology + summary), which can exceed the draft budget on large
    # checklists — give it its own, larger max_tokens so the structured output isn't truncated.
    finalize_llm = make_llm(cfg, max_tokens=cfg.llm.get("finalize_max_tokens", 8000))
    structured_llm = finalize_llm.with_structured_output(EnrichedNote)
    max_tool_iterations = cfg.llm.get("max_tool_iterations", 4)

    def agent_node(state: AgentState) -> dict:
        resp = llm_with_tools.invoke([SystemMessage(content=AGENT_SYSTEM)] + state["messages"])
        return {"messages": [resp]}

    def route(state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            tool_rounds = sum(1 for m in state["messages"] if getattr(m, "type", None) == "tool")
            return "tools" if tool_rounds < max_tool_iterations else "finalize"
        return "finalize"

    def finalize_node(state: AgentState) -> dict:
        checklist = _last_tool(state["messages"], "get_checklist")
        patient_record = _last_tool(state["messages"], "get_patient_record")
        terminology = _last_tool(state["messages"], "standardize_terminology")
        draft = "\n".join(
            t for t in (_text(m) for m in state["messages"] if getattr(m, "type", None) == "ai") if t
        ).strip()
        human = HumanMessage(
            content=FINALIZE_TEMPLATE.format(
                cid=state["consultation_id"],
                transcript=state["transcript"],
                checklist=json.dumps(checklist, indent=2) if checklist is not None else "null",
                patient_record=json.dumps(patient_record, indent=2) if patient_record is not None else "null",
                terminology=json.dumps(terminology, indent=2) if terminology is not None else "null",
                draft=draft or "(none)",
            )
        )
        note: EnrichedNote = structured_llm.invoke([SystemMessage(content=FINALIZE_SYSTEM), human])
        data = note.model_dump()
        data["consultation_id"] = state["consultation_id"]  # never trust the model for the key
        if checklist is not None:
            data["checklist_available"] = bool(checklist.get("available"))
        if patient_record is not None:
            data["patient_record_available"] = bool(patient_record.get("available"))
        return {"final": data}

    g = StateGraph(AgentState)
    g.add_node("agent", agent_node)
    g.add_node("tools", ToolNode(tools))
    g.add_node("finalize", finalize_node)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", route, {"tools": "tools", "finalize": "finalize"})
    g.add_edge("tools", "agent")
    g.add_edge("finalize", END)
    return g.compile()


def run_consultation(app, cid: str, transcript: str) -> dict:
    """Invoke the compiled agent on one consultation and return the EnrichedNote dict."""
    result = app.invoke(
        {
            "consultation_id": cid,
            "transcript": transcript,
            "messages": [HumanMessage(content=INITIAL_TEMPLATE.format(cid=cid, transcript=transcript))],
            "final": None,
        }
    )
    return result["final"]
