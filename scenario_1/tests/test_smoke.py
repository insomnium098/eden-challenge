"""Fast, dependency-light smoke tests.

These cover the non-model, non-API logic: dataset I/O, TextGrid parsing, transcript
merge, WER mechanics, schema validation, candidate rendering and ROUGE. The heavy
paths (faster-whisper inference, Claude calls) are exercised by the run_* scripts,
not here, so the suite runs in seconds without a GPU or API key.

Tests that need the PriMock57 dataset auto-skip if it isn't found; point them at it
with PRIMOCK_ROOT or by checking out primock57 next to eden-challenge.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

SCENARIO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SCENARIO_ROOT))

from array import array  # noqa: E402

from src import primock_io  # noqa: E402
from src.asr.merge import merge_transcript  # noqa: E402
from src.asr.transcribe import OpenAIWhisperBackend, chunk_spans, quietest_point  # noqa: E402
from src.eval_asr import wer as werlib  # noqa: E402
from src.eval_extract.lexical import rouge  # noqa: E402
from src.eval_extract.render import render_candidate  # noqa: E402
from src.extract.schema import ClinicalNote, SocialHistory  # noqa: E402


def _primock_root() -> Path | None:
    candidates = []
    if os.environ.get("PRIMOCK_ROOT"):
        candidates.append(Path(os.environ["PRIMOCK_ROOT"]))
    candidates.append(SCENARIO_ROOT.parents[1] / "primock57")  # sibling of eden-challenge
    candidates.append(Path("/data/primock57"))
    for c in candidates:
        if (c / "notes").is_dir():
            return c
    return None


PRIMOCK = _primock_root()
needs_data = pytest.mark.skipif(PRIMOCK is None, reason="PriMock57 dataset not found")


# --- dataset-independent logic ------------------------------------------- #
def test_preprocess_text_strips_tags_and_punctuation():
    assert primock_io.preprocess_text("<UNSURE>Hello,</UNSURE> world! <UNIN/>") == "hello world"
    assert primock_io.preprocess_text("3/7 hx of diarrhea") == " hx of diarrhea".strip()


def test_merge_transcript_orders_by_time():
    asr = {
        "channels": {
            "doctor": {"segments": [{"start": 0.0, "end": 2.0, "text": "Hello"}], "words": []},
            "patient": {"segments": [{"start": 2.5, "end": 4.0, "text": "Hi there"}], "words": []},
        }
    }
    merged = merge_transcript(asr)
    assert merged == "Doctor: Hello\nPatient: Hi there"


def test_wer_counts_math():
    c = werlib._counts("the cat sat", "the dog sat")  # 1 substitution
    assert c == {"hits": 2, "substitutions": 1, "insertions": 0, "deletions": 0, "ref_words": 3}
    assert werlib._wer(c) == pytest.approx(1 / 3)
    assert werlib._counts("", "anything") is None  # empty reference -> skipped


def test_schema_and_render():
    # Every field is required now (no defaults) so the structured-outputs grammar stays
    # linear; absent info is the empty string / empty list.
    note = ClinicalNote(
        presenting_complaint="diarrhoea",
        history_of_presenting_complaint="3 days, watery",
        associated_symptoms=["no fever"],
        past_medical_history=["asthma"],
        medications=["inhalers"],
        allergies=[],
        family_history=[],
        social_history=SocialHistory(
            smoking="", alcohol="", occupation="", living_situation="", other=[]
        ),
        examination_findings=[],
        impression=["gastroenteritis"],
        management_plan=["fluids", "safety net"],
        safety_netting="return if blood in stool",
        narrative_note="3/7 watery diarrhoea. PMH asthma. Imp: gastroenteritis.",
    )
    rendered = render_candidate(note.model_dump())
    assert "Presenting complaint: diarrhoea" in rendered
    assert "Narrative note:" in rendered


def test_rouge_identical_is_high():
    scores = rouge("3/7 watery diarrhoea no blood", "3/7 watery diarrhoea no blood")
    assert scores["rouge1"] == pytest.approx(1.0)
    assert scores["rougeL"] == pytest.approx(1.0)


# --- dataset-dependent logic --------------------------------------------- #
@needs_data
def test_consultation_ids_and_paths():
    ids = primock_io.consultation_ids(PRIMOCK)
    assert len(ids) == 57
    cid = ids[0]
    assert primock_io.audio_path(PRIMOCK, cid, "doctor").exists()
    assert primock_io.textgrid_path(PRIMOCK, cid, "patient").exists()
    assert primock_io.note_path(PRIMOCK, cid).exists()


@needs_data
def test_textgrid_and_ground_truth_transcript():
    cid = primock_io.consultation_ids(PRIMOCK)[0]
    utts = primock_io.get_utterances_textgrid(primock_io.textgrid_path(PRIMOCK, cid, "doctor"))
    assert utts and all({"text", "from", "to"} <= set(u) for u in utts)
    transcript = primock_io.ground_truth_transcript(PRIMOCK, cid)
    assert "Doctor:" in transcript and "Patient:" in transcript


@needs_data
def test_consultation_wer_empty_hypothesis_is_all_deletions():
    """With no ASR words, every reference word is a deletion -> WER == 1.0."""
    cid = primock_io.consultation_ids(PRIMOCK)[0]
    empty_asr = {"channels": {sp: {"segments": [], "words": []} for sp in primock_io.SPEAKERS}}
    res = werlib.consultation_wer(PRIMOCK, cid, empty_asr)
    assert res["combined"]["ref_words"] > 0
    assert res["combined"]["wer"] == pytest.approx(1.0)


# --- OpenAI audio chunking (>25 MB handling) ----------------------------- #
def _pcm(samples: list[int]) -> bytes:
    return array("h", samples).tobytes()


def test_chunk_spans_contiguous_and_within_limit():
    fr = 1000  # tiny synthetic rate keeps the test fast
    bytes_per_sec = fr * 2
    total_sec = 10.0
    frames = _pcm([0] * int(total_sec * fr))
    max_bytes = int(bytes_per_sec * 3 / 0.95)  # ~3 s of audio per chunk

    spans = chunk_spans(frames, fr, max_bytes=max_bytes, chunk_seconds=100, search_seconds=0.0)

    assert spans[0][0] == 0.0
    assert spans[-1][1] == pytest.approx(total_sec)
    for (a, b), (c, _d) in zip(spans, spans[1:]):  # contiguous
        assert b == pytest.approx(c)
    for a, b in spans:  # each chunk fits in one request
        assert (b - a) * bytes_per_sec <= max_bytes
    assert len(spans) >= 4  # 10 s split into ~3 s chunks


def test_quietest_point_finds_the_silent_gap():
    fr = 1000
    loud = [10000] * (4 * fr)
    for i in range(2 * fr, 2 * fr + fr // 2):  # silence in [2.0, 2.5] s
        loud[i] = 0
    t = quietest_point(_pcm(loud), fr, 0.0, 4.0, window_ms=100)
    assert 1.9 < t < 2.6


@needs_data
def test_openai_chunk_path_offsets_timestamps(monkeypatch):
    """Force chunking on a normal file; each chunk's local timestamps must be globally offset."""
    cid = primock_io.consultation_ids(PRIMOCK)[0]
    audio = primock_io.audio_path(PRIMOCK, cid, "doctor")

    backend = object.__new__(OpenAIWhisperBackend)  # bypass __init__ (no API key / openai client)
    backend.max_bytes = 2_000_000  # ~1 min/chunk -> several chunks for a multi-minute channel
    backend.chunk_seconds = 600

    # Each chunk "transcribes" to a single word at LOCAL time 0.5 s.
    def fake_transcribe_file(path):
        return {"segments": [{"start": 0.0, "end": 1.0, "text": "w"}],
                "words": [{"word": "w", "start": 0.5, "end": 0.9, "prob": None}]}

    monkeypatch.setattr(backend, "_transcribe_file", fake_transcribe_file)

    frames, fr = primock_io.read_wave(audio)
    n_chunks = len(chunk_spans(frames, fr, backend.max_bytes, backend.chunk_seconds))
    assert n_chunks >= 2  # the file really did get split

    result = backend.transcribe_channel(audio)
    assert len(result["words"]) == n_chunks            # one word per chunk
    starts = [w["start"] for w in result["words"]]
    assert starts == sorted(starts)                    # globally ordered
    assert starts[0] == pytest.approx(0.5)             # first chunk offset 0
    assert starts[-1] > 1.0                            # later chunks were offset into global time
