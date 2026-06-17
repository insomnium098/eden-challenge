"""Read-only access to the PriMock57 dataset for scenario_2.

A slim vendored subset of scenario_1's ``primock_io`` (kept self-contained so the
Docker image needs nothing from the sibling folder), plus the helpers that map the
``consultation_checklists`` spreadsheets to consultation ids — the join that scenario_2
relies on.

The mapping the user worried about: a checklist file is named
``Day N Consultation M - Checklist.xlsx`` and normalises deterministically to the
``dayN_consultationMM`` id used everywhere else. ``checklist_filename_to_cid`` is that
function; it is pure and unit-tested.
"""
from __future__ import annotations

import json
import re
from glob import glob
from pathlib import Path
from typing import Iterator, Literal

import textgrid

Speaker = Literal["doctor", "patient"]
SPEAKERS: tuple[Speaker, Speaker] = ("doctor", "patient")

# Folder name on disk -> canonical annotator key.
ANNOTATOR_DIRS = {"clinician_1": "Clinician_1", "clinician_2": "Clinician_2"}

_CHECKLIST_RE = re.compile(r"day[\s_]*(\d+)[\s_]*consultation[\s_]*(\d+)", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Consultation ids / notes
# --------------------------------------------------------------------------- #
def consultation_ids(primock_root: str | Path) -> list[str]:
    """All consultation ids (``dayN_consultationNN``), sorted, derived from notes."""
    notes_dir = Path(primock_root) / "notes"
    return sorted(Path(p).stem for p in glob(str(notes_dir / "*.json")))


def note_path(primock_root: str | Path, cid: str) -> Path:
    return Path(primock_root) / "notes" / f"{cid}.json"


def load_note(primock_root: str | Path, cid: str) -> dict:
    with open(note_path(primock_root, cid)) as f:
        return json.load(f)


def textgrid_path(primock_root: str | Path, cid: str, speaker: Speaker) -> Path:
    return Path(primock_root) / "transcripts" / f"{cid}_{speaker}.TextGrid"


# --------------------------------------------------------------------------- #
# Checklist <-> consultation id mapping
# --------------------------------------------------------------------------- #
def checklist_filename_to_cid(filename: str | Path) -> str | None:
    """``Day 1 Consultation 1 - Checklist.xlsx`` -> ``day1_consultation01`` (or None)."""
    m = _CHECKLIST_RE.search(Path(filename).name)
    if not m:
        return None
    return f"day{int(m.group(1))}_consultation{int(m.group(2)):02d}"


def checklist_dir(primock_root: str | Path) -> Path:
    return Path(primock_root) / "consultation_checklists"


def iter_checklist_files(
    primock_root: str | Path, annotator: str = "clinician_1"
) -> Iterator[tuple[str, Path]]:
    """Yield ``(consultation_id, xlsx_path)`` for one annotator folder, sorted by id."""
    folder = checklist_dir(primock_root) / ANNOTATOR_DIRS[annotator]
    pairs = []
    for p in sorted(glob(str(folder / "*.xlsx"))):
        cid = checklist_filename_to_cid(p)
        if cid:
            pairs.append((cid, Path(p)))
    return iter(sorted(pairs))


# --------------------------------------------------------------------------- #
# Transcripts the agent drafts from
# --------------------------------------------------------------------------- #
def asr_transcript_path(scenario1_data: str | Path, cid: str) -> Path:
    return Path(scenario1_data) / "transcripts_asr" / f"{cid}.txt"


def _get_utterances(tg_path: str | Path) -> list[dict]:
    tg = textgrid.TextGrid()
    tg.read(str(tg_path))
    out: list[dict] = []
    for tier in tg.tiers:
        for interval in tier.intervals:
            if len(interval.mark) > 0:
                out.append(
                    {"text": interval.mark, "from": float(interval.minTime)}
                )
    return out


def _strip_tags(text: str) -> str:
    for t in ("<UNSURE>", "</UNSURE>", "<UNIN/>", "<INAUDIBLE_SPEECH/>"):
        text = text.replace(t, "")
    return re.sub(r"\s+", " ", text).strip()


# --------------------------------------------------------------------------- #
# WER helpers (ports of scenario_1's primock_io, kept byte-for-byte identical so
# scenario_2's WER numbers match scenario_1's intended protocol).
# --------------------------------------------------------------------------- #
def get_utterances_textgrid(tg_path: str | Path) -> list[dict]:
    """Return non-empty intervals as ``{text, from, to}`` (seconds).

    Unlike ``_get_utterances`` this also captures the interval *end* — WER's
    window-alignment needs both bounds to pick the overlapping ASR words.
    """
    tg = textgrid.TextGrid()
    tg.read(str(tg_path))
    utterances: list[dict] = []
    for tier in tg.tiers:
        for interval in tier.intervals:
            if len(interval.mark) > 0:
                utterances.append(
                    {
                        "text": interval.mark,
                        "from": float(interval.minTime),
                        "to": float(interval.maxTime),
                    }
                )
    return utterances


def strip_transcript_tags(text: str) -> str:
    for t in ("<UNSURE>", "</UNSURE>", "<UNIN/>", "<INAUDIBLE_SPEECH/>"):
        text = text.replace(t, "")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess_text(text: str) -> str:
    """Lower-case, drop tags/punctuation/digits (keeps apostrophes).

    This is the exact normalisation the dataset authors use to build their WER
    reference files; we apply it to *both* reference and hypothesis so the two
    are scored on the same footing.
    """
    text = strip_transcript_tags(text)
    text = text.lower()
    text = text.replace("-", " ")
    text = re.sub(r"[^a-z ']+", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def ground_truth_transcript(primock_root: str | Path, cid: str) -> str:
    """Speaker-labelled merged TextGrid reference transcript for one consultation."""
    rows: list[dict] = []
    for speaker in SPEAKERS:
        for u in _get_utterances(textgrid_path(primock_root, cid, speaker)):
            rows.append({**u, "speaker": speaker.capitalize()})
    rows.sort(key=lambda r: r["from"])
    return "\n".join(f"{r['speaker']}: {_strip_tags(r['text'])}" for r in rows)
