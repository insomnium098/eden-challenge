"""Scenario 2 — Plotly Dash + Mantine frontend for the clinical-note agent.

Four tabs:
  * Chat       — pick a consultation (or paste a transcript), run the agent, watch its
                 draft -> tool-call -> final-note steps stream in as chat bubbles.
  * Agent Notes — render an EnrichedNote visually (note, critical coverage, gaps,
                 safety flags, terminology substitutions, summary).
  * Evaluation — the enriched note scored head-to-head against scenario_1's plain extraction
                 (pairwise composite), plus scenario_1's own ASR Word Error Rate (WER) against
                 the PriMock57 ground truth.
  * Database    — browse the Postgres tables backing the agent's tools + the evaluations.

Design language mirrors ../cohort-catalog (Mantine default light theme, bordered cards,
filled large buttons, a large centered container).
"""
from __future__ import annotations

import dash
from dash import Input, Output, State, callback, dcc, html, no_update
import dash_mantine_components as dmc
import plotly.graph_objects as go

import agent_io

# Bubble palettes for the chat trace (background, left-border accent).
BUBBLE_STYLE = {
    "user": ("#e7f5ff", "#1971c2"),
    "agent": ("#f1f3f5", "#868e96"),
    "tool_call": ("#fff9db", "#f08c00"),
    "tool_result": ("#ebfbee", "#2f9e44"),
    "final": ("#e6fcf5", "#0ca678"),
    "error": ("#fff5f5", "#e03131"),
}

app = dash.Dash(__name__, suppress_callback_exceptions=True)
app.title = "Scenario 2 — Clinical Note Agent"
server = app.server  # for gunicorn / WSGI if ever needed


# --------------------------------------------------------------------------- #
# Small presentational helpers
# --------------------------------------------------------------------------- #
def bubble(kind: str, title: str, body: str, markdown: bool = False):
    bg, accent = BUBBLE_STYLE.get(kind, BUBBLE_STYLE["agent"])
    content = (
        dcc.Markdown(body, style={"whiteSpace": "normal"})
        if markdown
        else dmc.Text(body, style={"whiteSpace": "pre-wrap", "fontFamily": "monospace", "fontSize": 13})
    )
    return dmc.Paper(
        withBorder=True,
        radius="md",
        p="md",
        mb="sm",
        style={"backgroundColor": bg, "borderLeft": f"4px solid {accent}"},
        children=[
            dmc.Text(title, fw=700, size="sm", mb=6, style={"color": accent}),
            content,
        ],
    )


def kv_badge(label: str, on: bool):
    return dmc.Badge(label, color="green" if on else "gray", variant="filled" if on else "light")


def section_title(text: str):
    return dmc.Text(text, fw=700, size="lg", mt="md", mb="xs")


def render_note(note: dict | None):
    """Visual render of one EnrichedNote dict."""
    if not note:
        return dmc.Text("No note selected. Run the agent in the Chat tab or pick a saved note above.",
                        c="dimmed")

    children = [
        dmc.Group(
            [
                dmc.Title(note.get("consultation_id", "—"), order=3),
                kv_badge("checklist" if note.get("checklist_available") else "no checklist",
                         note.get("checklist_available", False)),
                kv_badge("patient record" if note.get("patient_record_available") else "no record",
                         note.get("patient_record_available", False)),
            ],
            gap="sm",
            mb="sm",
        ),
    ]

    # The note itself (markdown).
    children.append(dmc.Card(
        withBorder=True, shadow="sm", radius="md", p="lg",
        children=[section_title("Note"), dcc.Markdown(note.get("note", ""))],
    ))

    # Summary.
    if note.get("summary"):
        children.append(dmc.Alert(note["summary"], title="Summary", color="blue", mt="md"))

    # Critical coverage table.
    coverage = note.get("critical_coverage") or []
    if coverage:
        rows = []
        for c in coverage:
            ok = c.get("covered")
            rows.append(dmc.TableTr([
                dmc.TableTd(dmc.Text("✓" if ok else "✗", fw=700,
                                     c="green" if ok else "red")),
                dmc.TableTd(c.get("item", "")),
                dmc.TableTd(dmc.Text(c.get("evidence", ""), c="dimmed", size="sm")),
            ]))
        children.append(dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=[
                section_title("Critical-item coverage"),
                dmc.Table(
                    striped=True, highlightOnHover=True, withTableBorder=True,
                    children=[
                        dmc.TableThead(dmc.TableTr([
                            dmc.TableTh("Covered"), dmc.TableTh("Item"), dmc.TableTh("Evidence"),
                        ])),
                        dmc.TableTbody(rows),
                    ],
                ),
            ],
        ))

    # Gaps.
    gaps = note.get("gaps") or []
    if gaps:
        children.append(dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=[section_title("Gaps (critical items not supported by the transcript)")]
            + [dmc.Alert(g, color="yellow", mb="xs") for g in gaps],
        ))

    # Safety flags.
    flags = note.get("safety_flags") or []
    if flags:
        children.append(dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=[section_title("Safety flags")]
            + [dmc.Alert(f, color="red", mb="xs") for f in flags],
        ))

    # Terminology substitutions.
    subs = note.get("terminology_substitutions") or []
    if subs:
        rows = [
            dmc.TableTr([dmc.TableTd(dmc.Code(s.get("term", ""))), dmc.TableTd("→"),
                         dmc.TableTd(dmc.Code(s.get("standard", "")))])
            for s in subs
        ]
        children.append(dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=[
                section_title("Terminology standardized"),
                dmc.Table(withTableBorder=True, children=[
                    dmc.TableThead(dmc.TableTr([
                        dmc.TableTh("Colloquial / abbreviated"), dmc.TableTh(""), dmc.TableTh("Standard"),
                    ])),
                    dmc.TableTbody(rows),
                ]),
            ],
        ))

    return dmc.Stack(children, gap="xs")


# --------------------------------------------------------------------------- #
# Tab layouts
# --------------------------------------------------------------------------- #
def chat_tab():
    cids = agent_io.consultation_ids()
    return dmc.Stack([
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=[dmc.Stack([
                dmc.Group([
                    dmc.Select(
                        id="cid-select",
                        label="Consultation",
                        placeholder="Pick a PriMock57 consultation…",
                        data=[{"value": c, "label": c} for c in cids],
                        searchable=True,
                        clearable=True,
                        style={"flex": 1},
                    ),
                    dmc.Button("Load transcript", id="load-transcript", variant="light",
                               mt=25),
                ], align="flex-end", grow=False),
                dmc.Textarea(
                    id="transcript",
                    label="Transcript",
                    placeholder="Doctor: …\nPatient: …\n(pick a consultation above, or paste your own)",
                    autosize=True, minRows=8, maxRows=18,
                    style={"fontFamily": "monospace"},
                ),
                dmc.Button("Run agent", id="run-agent", variant="filled", size="lg", fullWidth=True),
            ])],
        ),
        dcc.Loading(
            type="default",
            children=dmc.Stack(id="chat", gap="xs", mt="md",
                               children=[dmc.Text("The conversation will appear here.", c="dimmed")]),
        ),
    ])


def notes_tab():
    return dmc.Stack([
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=dmc.Group([
                dmc.Select(
                    id="note-source",
                    label="Note to view",
                    placeholder="Latest run, or a saved note…",
                    data=_note_options(),
                    searchable=True,
                    style={"flex": 1},
                ),
                dmc.Button("Refresh list", id="refresh-notes", variant="light", mt=25),
            ], align="flex-end"),
        ),
        html.Div(id="note-view", children=render_note(None)),
    ])


def _note_options():
    opts = [{"value": "__last__", "label": "★ Latest run (this session)"}]
    opts += [{"value": c, "label": f"saved · {c}"} for c in agent_io.note_files()]
    return opts


def database_tab():
    return dmc.Stack([
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=dmc.Stack([
                dmc.SegmentedControl(
                    id="table-select",
                    value="checklist_items",
                    data=[{"value": t, "label": t} for t in agent_io.TABLES],
                    fullWidth=True,
                ),
                dmc.Group([
                    dmc.TextInput(id="cid-filter", placeholder="filter by consultation id (optional)…",
                                  style={"flex": 1}),
                    dmc.Button("Load", id="load-table", variant="filled", mt=0),
                ], align="flex-end", grow=False),
            ]),
        ),
        dcc.Loading(html.Div(id="table-view")),
    ])


# --------------------------------------------------------------------------- #
# Evaluation tab — pairwise enrichment-aware scoring, scenario_1 vs scenario_2
# --------------------------------------------------------------------------- #
# Pairwise dimensions (column suffix, label). Composite is the weighted headline; the five
# scored dimensions each carry a per-consultation winner column (pw_winner_<suffix>).
CHART_DIMS = [
    ("composite", "Composite"), ("cov", "Coverage"), ("complete", "Completeness"),
    ("enrich", "Enrichment"), ("term", "Terminology"), ("safety", "Safety"),
]
# Drill-down dimensions: each with the winner column it maps to ('' = derive from values).
DETAIL_DIMS = [
    ("composite", "Composite", ""), ("cov", "Coverage", "pw_winner_cov"),
    ("complete", "Completeness", "pw_winner_complete"), ("enrich", "Enrichment", "pw_winner_enrich"),
    ("term", "Terminology", "pw_winner_term"), ("safety", "Safety", "pw_winner_safety"),
    ("overall", "Overall (judge)", "pw_winner"),
]


def _mean(rows: list[dict], key: str):
    vals = [r[key] for r in rows if r.get(key) is not None]
    return sum(vals) / len(vals) if vals else None


def _fmt(value, nd: int = 2) -> str:
    return "—" if value is None else f"{value:.{nd}f}"


def _delta_cell(s1, s2, nd: int = 1):
    if s1 is None or s2 is None:
        return dmc.TableTd(dmc.Text("—", c="dimmed"))
    d = s2 - s1
    color = "green" if d > 0 else "red" if d < 0 else "gray"
    return dmc.TableTd(dmc.Text(f"{d:+.{nd}f}", fw=700, c=color))


def _winner_label(row: dict, winner_col: str, s1, s2) -> str:
    w = row.get(winner_col) if winner_col else None
    if not w:  # derive from the two values (composite has no explicit winner column)
        if s1 is None or s2 is None:
            return "—"
        w = "scenario_2" if s2 > s1 else "scenario_1" if s1 > s2 else "tie"
    return {"scenario_2": "scenario_2", "scenario_1": "scenario_1", "tie": "tie"}.get(w, "—")


def _winner_badge(label: str):
    color = "green" if label == "scenario_2" else "red" if label == "scenario_1" else "gray"
    return dmc.Badge(label, color=color, variant="filled" if label != "tie" else "light")


def _eval_chart(rows: list[dict]):
    labels, s1, s2 = [], [], []
    for key, label in CHART_DIMS:
        labels.append(label)
        s1.append(_mean(rows, f"s1_{key}"))
        s2.append(_mean(rows, f"s2_{key}"))

    fig = go.Figure()
    fig.add_bar(name="scenario_1 (plain extraction)", x=labels, y=s1, marker_color="#868e96")
    fig.add_bar(name="scenario_2 (enriched agent)", x=labels, y=s2, marker_color="#1971c2")
    fig.update_layout(
        barmode="group",
        yaxis=dict(range=[0, 100], title="score (0–100)"),
        margin=dict(l=50, r=20, t=20, b=40), height=360,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0),
        plot_bgcolor="white", font=dict(size=12),
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def _stat_card(label: str, value: str, sub: str = ""):
    return dmc.Card(
        withBorder=True, shadow="sm", radius="md", p="md",
        style={"flex": 1, "minWidth": 150},
        children=[
            dmc.Text(label, size="xs", c="dimmed"),
            dmc.Text(value, fw=700, size="xl"),
            dmc.Text(sub, size="xs", c="dimmed") if sub else html.Div(),
        ],
    )


def _eval_summary(rows: list[dict]):
    n_llm = sum(1 for r in rows if r.get("llm_scored"))
    m1, m2 = _mean(rows, "s1_composite"), _mean(rows, "s2_composite")
    d_comp = (m2 - m1) if (m1 is not None and m2 is not None) else None
    judged = [r for r in rows if r.get("pw_winner")]
    wins = sum(1 for r in judged if r["pw_winner"] == "scenario_2")
    mt1, mt2 = _mean(rows, "s1_nonstandard_terms"), _mean(rows, "s2_nonstandard_terms")

    tiles = dmc.Group([
        _stat_card("Notes evaluated", str(len(rows)), f"{n_llm} pairwise-judged"),
        _stat_card("Mean composite",
                   f"{m2:.0f} vs {m1:.0f}" if (m1 is not None and m2 is not None) else "—",
                   f"Δ {d_comp:+.1f} (scenario_2 − scenario_1)" if d_comp is not None else "needs API key"),
        _stat_card("scenario_2 win rate",
                   f"{wins}/{len(judged)}" if judged else "—", "by overall winner"),
        _stat_card("Non-standard terms",
                   f"{mt2:.1f} vs {mt1:.1f}" if (mt1 is not None and mt2 is not None) else "—",
                   "scenario_2 vs scenario_1 (lower better)"),
    ], grow=True, mb="md")

    return dmc.Stack([
        tiles,
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=[section_title("Corpus means — scenario_1 vs scenario_2 (0–100)"), _eval_chart(rows)],
        ),
    ])


def _eval_table(rows: list[dict]):
    head = dmc.TableThead(dmc.TableTr([
        dmc.TableTh("Consultation"), dmc.TableTh("s1 composite"), dmc.TableTh("s2 composite"),
        dmc.TableTh("Δ"), dmc.TableTh("Winner"), dmc.TableTh("Coverage (agent)"),
        dmc.TableTh("Non-std terms s1→s2"), dmc.TableTh("Scoring"),
    ]))
    body_rows = []
    for r in rows:
        cov = r.get("coverage_pct")
        body_rows.append(dmc.TableTr([
            dmc.TableTd(r.get("consultation_id", "")),
            dmc.TableTd(_fmt(r.get("s1_composite"), 0)),
            dmc.TableTd(_fmt(r.get("s2_composite"), 0)),
            _delta_cell(r.get("s1_composite"), r.get("s2_composite")),
            dmc.TableTd(_winner_badge(_winner_label(r, "pw_winner", r.get("s1_composite"), r.get("s2_composite")))),
            dmc.TableTd(f"{cov:.0f}%" if cov is not None else "—"),
            dmc.TableTd(f"{r.get('s1_nonstandard_terms', '—')} → {r.get('s2_nonstandard_terms', '—')}"),
            dmc.TableTd(kv_badge("pairwise" if r.get("llm_scored") else "deterministic",
                                 bool(r.get("llm_scored")))),
        ]))
    return dmc.Card(
        withBorder=True, shadow="sm", radius="md", p="lg",
        children=[
            section_title("Per-consultation"),
            dmc.ScrollArea(dmc.Table(striped=True, highlightOnHover=True, withTableBorder=True,
                                     children=[head, dmc.TableTbody(body_rows)]), type="auto"),
        ],
    )


def _eval_detail(row: dict | None):
    if not row:
        return dmc.Text("Pick a consultation above to see its per-dimension breakdown.", c="dimmed")

    metric_rows = []
    for key, label, winner_col in DETAIL_DIMS:
        s1, s2 = row.get(f"s1_{key}"), row.get(f"s2_{key}")
        metric_rows.append(dmc.TableTr([
            dmc.TableTd(label),
            dmc.TableTd(_fmt(s1, 0)),
            dmc.TableTd(_fmt(s2, 0)),
            _delta_cell(s1, s2),
            dmc.TableTd(_winner_badge(_winner_label(row, winner_col, s1, s2))),
        ]))
    table = dmc.Table(striped=True, withTableBorder=True, children=[
        dmc.TableThead(dmc.TableTr([
            dmc.TableTh("Dimension"), dmc.TableTh("scenario_1"), dmc.TableTh("scenario_2"),
            dmc.TableTh("Δ"), dmc.TableTh("Winner"),
        ])),
        dmc.TableTbody(metric_rows),
    ])

    children = [
        dmc.Group([
            dmc.Title(row.get("consultation_id", "—"), order=4),
            kv_badge("pairwise-judged" if row.get("llm_scored") else "deterministic only",
                     bool(row.get("llm_scored"))),
        ], gap="sm", mb="sm"),
        dmc.Card(withBorder=True, shadow="sm", radius="md", p="lg",
                 children=[section_title("Pairwise scores — scenario_1 vs scenario_2 (0–100)"), table]),
    ]

    # Deterministic terminology + agent-native coverage chips.
    children.append(dmc.Card(
        withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
        children=[
            section_title("Objective & agent-native signals"),
            dmc.Group([
                kv_badge(f"non-std terms {row.get('s2_nonstandard_terms', '—')} "
                         f"(s1 {row.get('s1_nonstandard_terms', '—')})",
                         (row.get("s2_nonstandard_terms") or 0) <= (row.get("s1_nonstandard_terms") or 0)),
                kv_badge(f"coverage {row.get('coverage_pct'):.0f}%" if row.get("coverage_pct") is not None
                         else "coverage —", (row.get("coverage_pct") or 0) >= 80),
                kv_badge(f"{row.get('n_covered', 0)}/{row.get('n_critical', 0)} critical covered",
                         (row.get("n_critical") or 0) > 0),
                kv_badge(f"{row.get('n_gaps', 0)} gaps", (row.get("n_gaps") or 0) == 0),
                kv_badge(f"{row.get('n_safety_flags', 0)} safety flags", (row.get("n_safety_flags") or 0) >= 0),
                kv_badge(f"{row.get('n_terminology_subs', 0)} terms standardized", True),
            ], gap="sm"),
        ],
    ))

    # Pairwise judge rationale.
    detail = row.get("pairwise_detail") or {}
    if isinstance(detail, str):
        try:
            import json as _json
            detail = _json.loads(detail)
        except Exception:  # noqa: BLE001
            detail = {}
    if detail.get("rationale"):
        children.append(dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=[section_title("Judge rationale"), dmc.Alert(detail["rationale"], color="blue")],
        ))

    return dmc.Stack(children, gap="xs")


# --------------------------------------------------------------------------- #
# WER section — scenario_1's ASR Word Error Rate (deterministic, vs TextGrid)
# --------------------------------------------------------------------------- #
def _wer_pct(value) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def _wer_chart(rows: list[dict]):
    ordered = sorted(rows, key=lambda r: r.get("combined", {}).get("wer", 0), reverse=True)
    cids = [r.get("cid", "") for r in ordered]
    wer = [r.get("combined", {}).get("wer", 0) * 100 for r in ordered]
    fig = go.Figure()
    fig.add_bar(x=cids, y=wer, marker_color="#1971c2")
    fig.update_layout(
        yaxis=dict(title="WER (%)", rangemode="tozero"),
        xaxis=dict(tickangle=-45),
        margin=dict(l=50, r=20, t=20, b=120), height=380,
        plot_bgcolor="white", font=dict(size=11),
    )
    return dcc.Graph(figure=fig, config={"displayModeBar": False})


def _wer_table(rows: list[dict]):
    head = dmc.TableThead(dmc.TableTr([
        dmc.TableTh("Consultation"), dmc.TableTh("Doctor WER"), dmc.TableTh("Patient WER"),
        dmc.TableTh("Combined WER"), dmc.TableTh("Ref words"),
    ]))
    body_rows = []
    for r in sorted(rows, key=lambda x: x.get("cid", "")):
        speakers = r.get("speakers") or {}
        combined = r.get("combined") or {}
        body_rows.append(dmc.TableTr([
            dmc.TableTd(r.get("cid", "")),
            dmc.TableTd(_wer_pct(speakers.get("doctor", {}).get("wer"))),
            dmc.TableTd(_wer_pct(speakers.get("patient", {}).get("wer"))),
            dmc.TableTd(dmc.Text(_wer_pct(combined.get("wer")), fw=700)),
            dmc.TableTd(str(combined.get("ref_words", "—"))),
        ]))
    return dmc.ScrollArea(
        dmc.Table(striped=True, highlightOnHover=True, withTableBorder=True,
                  children=[head, dmc.TableTbody(body_rows)]),
        type="auto",
    )


def _wer_section(data: dict | None):
    if not data or not data.get("per_consultation"):
        return dmc.Alert(
            "No WER report yet. Run `docker compose run --rm eval` to (re)derive scenario_1's "
            "ASR Word Error Rate against the PriMock57 ground truth — it writes "
            "data/reports/wer_report.json, which this tab reads.",
            title="ASR WER not generated", color="gray",
        )

    summary = data.get("summary") or {}
    rows = data["per_consultation"]
    combined = summary.get("combined", {})
    doctor = summary.get("doctor", {})
    patient = summary.get("patient", {})

    tiles = dmc.Group([
        _stat_card("Corpus WER (combined)", _wer_pct(combined.get("wer")),
                   f"{combined.get('ref_words', 0)} reference words"),
        _stat_card("Doctor WER", _wer_pct(doctor.get("wer")), "micro-averaged"),
        _stat_card("Patient WER", _wer_pct(patient.get("wer")), "micro-averaged"),
        _stat_card("Consultations", str(summary.get("n_consultations", len(rows))), "ASR-scored"),
    ], grow=True, mb="md")

    return dmc.Stack([
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=dmc.Text(
                "scenario_1's ASR transcripts scored against the PriMock57 TextGrid ground truth "
                "(window-aligned Word Error Rate; lower is better). Deterministic — no LLM.",
                c="dimmed"),
        ),
        tiles,
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=[section_title("Per-consultation WER (combined, worst first)"), _wer_chart(rows)],
        ),
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=[section_title("Per-consultation WER"), _wer_table(rows)],
        ),
    ])


def evaluation_tab():
    return dmc.Stack([
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg",
            children=dmc.Group([
                dmc.Text("scenario_1's plain extraction vs scenario_2's enriched note, scored "
                         "head-to-head by a pairwise judge (0–100) on coverage, completeness, "
                         "enrichment, terminology and safety, plus a weighted composite.",
                         c="dimmed", style={"flex": 1}),
                dmc.Button("Refresh", id="refresh-eval", variant="light"),
            ], align="center"),
        ),
        dcc.Loading(html.Div(id="eval-summary")),
        html.Div(id="eval-table", style={"marginTop": 16}),
        dmc.Card(
            withBorder=True, shadow="sm", radius="md", p="lg", mt="md",
            children=dmc.Select(
                id="eval-cid", label="Inspect a consultation",
                placeholder="Pick an evaluated consultation…", searchable=True, clearable=True,
            ),
        ),
        html.Div(id="eval-detail", style={"marginTop": 12}),
        dmc.Divider(my="xl", label="Scenario 1 — ASR transcription quality (WER)",
                    labelPosition="center"),
        dcc.Loading(html.Div(id="wer-section")),
    ])


# --------------------------------------------------------------------------- #
# App layout
# --------------------------------------------------------------------------- #
def _agent_status_banner():
    if agent_io.AGENT is not None:
        return html.Div()
    return dmc.Alert(
        f"The agent could not be initialised, so the Chat tab is disabled "
        f"(the Database and Agent Notes tabs still work). Reason: {agent_io.AGENT_ERROR}. "
        f"Set ANTHROPIC_API_KEY in scenario_2/.env and restart.",
        title="Agent unavailable", color="orange", mb="lg",
    )


app.layout = dmc.MantineProvider(
    theme={"colorScheme": "light"},
    children=[
        dcc.Store(id="last-note"),
        dcc.Store(id="eval-data"),
        dmc.Container(size="lg", pt=30, children=[
            dmc.Title("Scenario 2 — Clinical Note Agent", order=1,
                      style={"textAlign": "center", "marginBottom": 8}),
            dmc.Text(
                "Chat with the tool-augmented LangGraph agent, inspect its enriched notes, "
                "compare them against scenario_1, and browse the Postgres tables backing its tools.",
                size="lg", c="dimmed", style={"textAlign": "center", "marginBottom": 30}),
            _agent_status_banner(),
            dmc.Tabs(
                id="tabs", value="chat",
                children=[
                    dmc.TabsList([
                        dmc.TabsTab("Chat", value="chat"),
                        dmc.TabsTab("Agent Notes", value="notes"),
                        dmc.TabsTab("Evaluation", value="evaluation"),
                        dmc.TabsTab("Database", value="database"),
                    ]),
                    dmc.TabsPanel(chat_tab(), value="chat", pt="lg"),
                    dmc.TabsPanel(notes_tab(), value="notes", pt="lg"),
                    dmc.TabsPanel(evaluation_tab(), value="evaluation", pt="lg"),
                    dmc.TabsPanel(database_tab(), value="database", pt="lg"),
                ],
            ),
            dmc.Text(f"db: {agent_io.cfg.database_url}", size="xs", c="dimmed",
                     style={"textAlign": "center", "marginTop": 40}),
        ]),
    ],
)


# --------------------------------------------------------------------------- #
# Callbacks
# --------------------------------------------------------------------------- #
@callback(
    Output("transcript", "value"),
    Input("load-transcript", "n_clicks"),
    State("cid-select", "value"),
    prevent_initial_call=True,
)
def _load_transcript(_n, cid):
    if not cid:
        return no_update
    text = agent_io.transcript_for(cid)
    return text if text else f"(no transcript found for {cid})"


@callback(
    Output("chat", "children"),
    Output("last-note", "data"),
    Input("run-agent", "n_clicks"),
    State("cid-select", "value"),
    State("transcript", "value"),
    prevent_initial_call=True,
)
def _run_agent(_n, cid, transcript):
    transcript = (transcript or "").strip()
    if not transcript:
        return [bubble("error", "Nothing to run", "Provide a transcript first.")], no_update
    cid = cid or "frontend_consultation"

    if agent_io.AGENT is None:
        return [bubble("error", "Agent unavailable",
                       agent_io.AGENT_ERROR or "Set ANTHROPIC_API_KEY and restart.")], no_update

    chat = [bubble("user", f"You · {cid}", transcript)]
    try:
        result = agent_io.run_agent_traced(cid, transcript)
    except Exception as exc:  # noqa: BLE001
        chat.append(bubble("error", "Run failed", f"{type(exc).__name__}: {exc}"))
        return chat, no_update

    for step in result["steps"]:
        markdown = step["kind"] == "agent"
        chat.append(bubble(step["kind"], step["title"], step["body"], markdown=markdown))

    final = result.get("final")
    if final:
        summary = final.get("summary", "")
        # Score the enriched note against scenario_1 and persist it (best-effort; never
        # fails the run). The Evaluation tab refreshes off the last-note store change.
        agent_io.evaluate_and_store(final.get("consultation_id", cid), final)
        chat.append(bubble(
            "final", f"Final note · {final.get('consultation_id', cid)}",
            f"{final.get('note', '')}\n\n---\n_{summary}_  \n"
            f"_(open the **Agent Notes** tab for coverage, gaps, safety flags and terminology, "
            f"or the **Evaluation** tab for the scenario_1 comparison)_",
            markdown=True,
        ))
    return chat, final


@callback(
    Output("note-source", "data"),
    Input("refresh-notes", "n_clicks"),
    Input("last-note", "data"),
    prevent_initial_call=True,
)
def _refresh_notes(_n, _last):
    return _note_options()


@callback(
    Output("note-view", "children"),
    Input("note-source", "value"),
    Input("last-note", "data"),
    State("note-source", "value"),
)
def _render_note(selected, last_note, selected_state):
    selected = selected or selected_state
    if selected in (None, "__last__"):
        return render_note(last_note)
    return render_note(agent_io.load_note(selected))


@callback(
    Output("table-view", "children"),
    Input("load-table", "n_clicks"),
    Input("table-select", "value"),
    State("cid-filter", "value"),
)
def _load_table(_n, table, cid_filter):
    try:
        result = agent_io.query_table(table, (cid_filter or "").strip() or None)
    except Exception as exc:  # noqa: BLE001
        hint = ""
        if "does not exist" in str(exc).lower():
            hint = (" — this table hasn't been created yet. Run "
                    "`docker compose run --rm ingest` to (re)build all three tables.")
        return dmc.Alert(f"{type(exc).__name__}: {exc}{hint}", title="Query failed", color="red")

    columns, rows = result["columns"], result["rows"]
    if not rows:
        return dmc.Alert("No rows. Run `docker compose run --rm ingest` to populate the tables.",
                         color="gray")

    head = dmc.TableThead(dmc.TableTr([dmc.TableTh(c) for c in columns]))
    body = dmc.TableTbody([
        dmc.TableTr([dmc.TableTd(dmc.Text(cell, size="xs", style={"whiteSpace": "pre-wrap"}))
                     for cell in row])
        for row in rows
    ])
    return dmc.Stack([
        dmc.Text(f"{len(rows)} row(s) — {table}", c="dimmed", size="sm"),
        dmc.ScrollArea(
            dmc.Table(striped=True, highlightOnHover=True, withTableBorder=True,
                      withColumnBorders=True, children=[head, body]),
            type="auto",
        ),
    ])


@callback(
    Output("eval-data", "data"),
    Input("refresh-eval", "n_clicks"),
    Input("last-note", "data"),
)
def _load_eval(_n, _last):
    return agent_io.load_evaluations()


@callback(
    Output("eval-summary", "children"),
    Output("eval-table", "children"),
    Output("eval-cid", "data"),
    Input("eval-data", "data"),
)
def _render_eval(rows):
    rows = rows or []
    if not rows:
        empty = dmc.Alert(
            "No evaluations yet. Run `docker compose run --rm eval` to score the saved agent "
            "notes against scenario_1, or run a consultation in the Chat tab.",
            title="Nothing to show", color="gray",
        )
        return empty, html.Div(), []
    options = [{"value": r["consultation_id"], "label": r["consultation_id"]} for r in rows]
    return _eval_summary(rows), _eval_table(rows), options


@callback(
    Output("eval-detail", "children"),
    Input("eval-cid", "value"),
    State("eval-data", "data"),
)
def _render_eval_detail(cid, rows):
    if not cid:
        return _eval_detail(None)
    row = next((r for r in (rows or []) if r.get("consultation_id") == cid), None)
    return _eval_detail(row)


@callback(
    Output("wer-section", "children"),
    Input("refresh-eval", "n_clicks"),
)
def _render_wer(_n):
    return _wer_section(agent_io.load_wer())


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=8050)
