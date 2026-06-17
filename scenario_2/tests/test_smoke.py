"""Fast, dependency-light smoke tests for scenario_2.

Covers the non-DB, non-LLM logic: the checklist-filename -> consultation-id mapping
(the join the whole design hinges on), the xlsx parser's tag normalisation, annotator
coverage, and the structured-output schema. Tests needing the PriMock57 dataset auto-skip
if it isn't found; point them at it with PRIMOCK_ROOT.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

SCENARIO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCENARIO_ROOT))

from src import primock_io  # noqa: E402
from src.agent.schema import CriticalCoverage, EnrichedNote, TermSubstitution  # noqa: E402
from src.checklist.ingest import TAG_MAP, _find_checklist_column_pairs, parse_checklist  # noqa: E402
from src.patient.extract import note_source_text  # noqa: E402
from src.patient.schema import PatientRecord  # noqa: E402
from src.terminology.ingest import parse_terminology  # noqa: E402
from src.terminology.standardize import Standardizer  # noqa: E402


def _primock_root() -> Path | None:
    candidates = []
    if os.environ.get("PRIMOCK_ROOT"):
        candidates.append(Path(os.environ["PRIMOCK_ROOT"]))
    candidates.append(SCENARIO_ROOT.parents[1] / "primock57")  # sibling of eden-challenge
    candidates.append(Path("/data/primock57"))
    for c in candidates:
        if (c / "consultation_checklists").is_dir():
            return c
    return None


PRIMOCK = _primock_root()
needs_data = pytest.mark.skipif(PRIMOCK is None, reason="PriMock57 dataset not found")


# --- the mapping that resolves the "no key" worry -------------------------- #
def test_checklist_filename_to_cid():
    f = primock_io.checklist_filename_to_cid
    assert f("Day 1 Consultation 1 - Checklist.xlsx") == "day1_consultation01"
    assert f("Day 5 consultation 10 - Checklist.xlsx") == "day5_consultation10"   # case-insensitive
    assert f("Day 3 Consultation 7 - Checklist.xlsx") == "day3_consultation07"    # zero-padded
    assert f("notes/day2_consultation04.json") == "day2_consultation04"           # generic path too
    assert f("random_file.xlsx") is None


def test_find_checklist_columns_and_tag_map():
    header = ("CHECKLIST", " Critical / Non Critical / Irrelevant", "CHECKLIST", "...", "Note 1")
    assert _find_checklist_column_pairs(header) == [(0, 1), (2, 3)]   # both checklist columns
    assert _find_checklist_column_pairs(("foo", "bar")) == []
    assert TAG_MAP == {"c": "critical", "nc": "non_critical", "i": "irrelevant"}


# --- structured-output schema (grammar-safe: all fields required) ---------- #
def test_enriched_note_schema_all_required():
    for model in (EnrichedNote, CriticalCoverage, PatientRecord, TermSubstitution):
        required = {n for n, f in model.model_fields.items() if f.is_required()}
        assert required == set(model.model_fields), f"{model.__name__} has optional fields"


def test_enriched_note_has_tool_fields():
    fields = set(EnrichedNote.model_fields)
    assert {"patient_record_available", "safety_flags", "terminology_substitutions"} <= fields


# --- terminology standardization engine (pure, the robustness core) -------- #
_TERMS = [
    {"term": "tummy", "standard": "abdomen", "category": "lay", "is_pattern": False, "case_sensitive": False},
    {"term": "SOB", "standard": "shortness of breath", "category": "symptom", "is_pattern": False, "case_sensitive": True},
    {"term": "shortness of breath on exertion", "standard": "SOBOE-std", "category": "symptom", "is_pattern": False, "case_sensitive": False},
    {"term": "pins and needles", "standard": "paraesthesia", "category": "lay", "is_pattern": False, "case_sensitive": False},
    {"term": r"(\d+)/7", "standard": r"\1 days", "category": "duration", "is_pattern": True, "case_sensitive": False},
]


def test_standardize_basic_and_pattern():
    s = Standardizer(_TERMS)
    out = s.standardize("3/7 hx of tummy pain, now SOB")
    assert "3 days" in out["standardized_text"]
    assert "abdomen" in out["standardized_text"]
    assert "shortness of breath" in out["standardized_text"]
    subs = {x["standard"] for x in out["substitutions"]}
    assert {"3 days", "abdomen", "shortness of breath"} <= subs


def test_standardize_word_boundaries():
    """Terms must not match inside other words."""
    s = Standardizer(_TERMS)
    out = s.standardize("the speech was about a tummybug")  # 'pee'/'tummy' embedded
    assert out["standardized_text"] == "the speech was about a tummybug"
    assert out["count"] == 0


def test_standardize_case_sensitivity():
    s = Standardizer(_TERMS)
    # abbreviation is case-sensitive: the lowercase word "sob" must NOT be expanded
    assert s.standardize("he began to sob loudly")["count"] == 0
    # lay term is case-insensitive
    assert "abdomen" in s.standardize("My Tummy hurts")["standardized_text"]


def test_standardize_longest_match_wins():
    s = Standardizer(_TERMS)
    out = s.standardize("shortness of breath on exertion noted")
    assert "SOBOE-std" in out["standardized_text"]
    assert "shortness of breath on exertion" not in out["standardized_text"]


def test_standardize_no_cascade_on_replacement():
    """A replacement's text is not re-scanned (single left-to-right pass)."""
    s = Standardizer(_TERMS)
    out = s.standardize("3/7")
    assert out["standardized_text"] == "3 days"
    assert out["count"] == 1


def test_real_terminology_file_parses_and_drives_engine():
    """The shipped terminology.yaml loads, normalises, and standardizes real shorthand."""
    rows = parse_terminology(SCENARIO_ROOT / "terminology.yaml")
    assert rows, "expected a non-empty terminology map"
    assert any(r["is_pattern"] for r in rows)          # has at least one pattern rule
    assert any(r["case_sensitive"] for r in rows)      # and at least one case-sensitive term
    by_term = {r["term"]: r for r in rows}
    assert by_term["SOB"]["standard"] == "shortness of breath"
    assert by_term["SOB"]["case_sensitive"] is True
    # Drive the engine with the real map.
    out = Standardizer(rows).standardize("3/7 hx of tummy pain, c/o SOB, PMH: HTN")
    text = out["standardized_text"]
    for expect in ("3 days", "abdomen", "shortness of breath", "hypertension", "past medical history"):
        assert expect in text, f"missing {expect!r} in {text!r}"


# --- patient-record source-text builder (pure, no LLM) --------------------- #
def test_note_source_text():
    note = {
        "presenting_complaint": "bad diarrhea for 3 days",
        "note": "PMH: Asthma\nDH: Inhalers",
        "highlights": ["ignored"],
    }
    text = note_source_text(note)
    assert "Presenting complaint: bad diarrhea for 3 days" in text
    assert "PMH: Asthma" in text
    assert "DH: Inhalers" in text
    assert "ignored" not in text                      # highlights are not part of the source
    assert note_source_text({}) == ""                 # nothing stated -> empty


# --- dataset-dependent ----------------------------------------------------- #
@needs_data
def test_annotator_coverage_and_subset():
    c1 = {cid for cid, _ in primock_io.iter_checklist_files(PRIMOCK, "clinician_1")}
    c2 = {cid for cid, _ in primock_io.iter_checklist_files(PRIMOCK, "clinician_2")}
    assert len(c1) == 20
    assert len(c2) == 7
    assert c2 <= c1                                   # clinician_1 is the canonical superset
    all_ids = set(primock_io.consultation_ids(PRIMOCK))
    assert len(all_ids) == 57
    assert len(all_ids - c1) == 37                    # consultations with no checklist


@needs_data
def test_parse_real_checklist_yields_tagged_items():
    cid, path = next(primock_io.iter_checklist_files(PRIMOCK, "clinician_1"))
    rows = parse_checklist(path)
    assert rows, "expected non-empty checklist"
    tags = {r["tag"] for r in rows}
    assert tags <= {"critical", "non_critical", "irrelevant"}
    assert any(r["tag"] == "critical" for r in rows)
    assert all(r["item_text"] for r in rows)          # no empty items
    assert all(r["column_index"] >= 1 for r in rows)


@needs_data
def test_second_checklist_column_is_ingested():
    """day1_consultation01 is the one file with a second CHECKLIST column-pair."""
    files = dict(primock_io.iter_checklist_files(PRIMOCK, "clinician_1"))
    rows = parse_checklist(files["day1_consultation01"])
    assert {r["column_index"] for r in rows} == {1, 2}
    assert any(r["column_index"] == 2 and r["tag"] == "critical" for r in rows)


@pytest.mark.skipif(
    __import__("importlib").util.find_spec("langgraph") is None, reason="langgraph not installed"
)
def test_agent_graph_compiles():
    """Build the LangGraph app with a dummy config (no network: compile only)."""
    from src.agent.graph import build_agent
    from src.agent.tools import get_checklist, get_patient_record, standardize_terminology

    os.environ.setdefault("ANTHROPIC_API_KEY", "sk-test-not-used-at-compile-time")

    class _Cfg:
        llm = {"model": "claude-opus-4-8", "max_tokens": 1000, "temperature": 0, "thinking": "disabled"}

    app = build_agent(_Cfg())
    assert app is not None
    # All three tools are exposed to the agent.
    assert get_checklist.name == "get_checklist"
    assert get_patient_record.name == "get_patient_record"
    assert standardize_terminology.name == "standardize_terminology"
