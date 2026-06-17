"""Read-only access to the PriMock57 dataset.

Adapts the helpers shipped in ``primock57/scripts/utils.py`` and
``textgrid_to_transcript.py`` (vendored, not imported, so scenario_1 is
self-contained). Behaviour of the tag-stripping / text-preprocessing is kept
byte-for-byte identical to the dataset authors' code so that WER references match
their intended protocol.
"""
from __future__ import annotations

import json
import re
import wave
from glob import glob
from pathlib import Path
from typing import Iterator, Literal

import textgrid

Speaker = Literal["doctor", "patient"]
SPEAKERS: tuple[Speaker, Speaker] = ("doctor", "patient")


# --------------------------------------------------------------------------- #
# Path helpers
# --------------------------------------------------------------------------- #
def consultation_ids(primock_root: str | Path) -> list[str]:
    """All consultation ids (``dayN_consultationNN``), sorted, derived from notes."""
    notes_dir = Path(primock_root) / "notes"
    ids = [Path(p).stem for p in glob(str(notes_dir / "*.json"))]
    return sorted(ids)


def audio_path(primock_root: str | Path, cid: str, speaker: Speaker) -> Path:
    return Path(primock_root) / "audio" / f"{cid}_{speaker}.wav"


def textgrid_path(primock_root: str | Path, cid: str, speaker: Speaker) -> Path:
    return Path(primock_root) / "transcripts" / f"{cid}_{speaker}.TextGrid"


def note_path(primock_root: str | Path, cid: str) -> Path:
    return Path(primock_root) / "notes" / f"{cid}.json"


def load_note(primock_root: str | Path, cid: str) -> dict:
    with open(note_path(primock_root, cid)) as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# TextGrid parsing  (from primock57/scripts/utils.py)
# --------------------------------------------------------------------------- #
def get_utterances_textgrid(tg_path: str | Path) -> list[dict]:
    """Return non-empty intervals as ``{text, from, to}`` (seconds)."""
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


# --------------------------------------------------------------------------- #
# Text normalisation  (verbatim from primock57/scripts/utils.py)
# --------------------------------------------------------------------------- #
def strip_transcript_tags(text: str) -> str:
    tags = ["<UNSURE>", "</UNSURE>", "<UNIN/>", "<INAUDIBLE_SPEECH/>"]
    for t in tags:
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


# --------------------------------------------------------------------------- #
# Audio slicing  (from primock57/scripts/utils.py)
# --------------------------------------------------------------------------- #
def get_partial_audio(audio_file_path: str | Path, from_sec: float, to_sec: float) -> bytes:
    with wave.open(str(audio_file_path), "rb") as f:
        framerate = f.getframerate()
        assert framerate == 16000, "Wave file framerate needs to be 16000!"
        n_frames = f.getnframes()
        frames = f.readframes(n_frames)
    from_bytes = 2 * int(from_sec * framerate)
    to_bytes = 2 * int(to_sec * framerate)
    return frames[from_bytes:to_bytes]


def write_wave(file_path: str | Path, audio_frames: bytes) -> None:
    with wave.open(str(file_path), "wb") as f:
        f.setparams((1, 2, 16000, 0, "NONE", "no compression"))
        f.writeframes(audio_frames)


def read_wave(audio_file_path: str | Path) -> tuple[bytes, int]:
    """Read a whole 16 kHz mono 16-bit PCM file once → (frames, framerate).

    Returned so callers can slice ``frames[from_bytes:to_bytes]`` in memory (e.g.
    for audio chunking) without re-reading the file per slice.
    """
    with wave.open(str(audio_file_path), "rb") as f:
        assert f.getnchannels() == 1, "Expected mono audio"
        assert f.getsampwidth() == 2, "Expected 16-bit PCM"
        framerate = f.getframerate()
        assert framerate == 16000, "Wave file framerate needs to be 16000!"
        frames = f.readframes(f.getnframes())
    return frames, framerate


# --------------------------------------------------------------------------- #
# Ground-truth combined transcript  (from textgrid_to_transcript.py)
# --------------------------------------------------------------------------- #
def ground_truth_transcript(primock_root: str | Path, cid: str) -> str:
    """Speaker-labelled merged reference transcript for one consultation.

    Mirrors ``textgrid_to_transcript.get_combined_transcript`` and is used as the
    'oracle' input to the extraction stage for the ASR-vs-ground-truth ablation.
    """
    rows: list[dict] = []
    for speaker in SPEAKERS:
        for u in get_utterances_textgrid(textgrid_path(primock_root, cid, speaker)):
            u = dict(u)
            u["speaker"] = speaker.capitalize()
            rows.append(u)
    rows.sort(key=lambda x: x["from"])
    lines = [f"{r['speaker']}: {strip_transcript_tags(r['text'])}" for r in rows]
    return "\n".join(lines)


def iter_consultations(primock_root: str | Path) -> Iterator[str]:
    yield from consultation_ids(primock_root)
