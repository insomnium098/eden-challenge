"""Whisper ASR over the dual-channel PriMock57 audio.

Each consultation has two mono 16 kHz channels (doctor / patient). We transcribe
them independently, which makes speaker attribution exact (no diarisation) and
yields per-channel word-level timestamps used downstream for WER alignment.

Two backends, selected by ``asr.backend`` (env: ``ASR_BACKEND``):

- ``faster-whisper`` (default): local Whisper ``large-v3`` via CTranslate2 — best
  WER, offline, no torch. Word timestamps + Silero VAD built in.
- ``openai``: OpenAI's hosted transcription API. Simplest setup, no local compute.
  Use ``whisper-1`` (the default) for word-level timestamps — the WER stage needs
  them; the ``gpt-4o-*-transcribe`` models do not return word timestamps.

Both return the same shape: ``{"segments": [...], "words": [...]}``.
"""
from __future__ import annotations

import tempfile
from array import array
from pathlib import Path
from typing import Protocol

from src import primock_io
from src.config import Config

# OpenAI hosted transcription accepts at most 25 MB per request.
OPENAI_DEFAULT_MAX_BYTES = 25 * 1024 * 1024
_CHUNK_SAFETY = 0.95          # leave headroom under the byte limit
_CHUNK_SEARCH_SECONDS = 15.0  # ± window to snap a cut onto silence
_ENERGY_WINDOW_MS = 100       # granularity of the silence search


def quietest_point(
    frames: bytes, framerate: int, lo_sec: float, hi_sec: float, window_ms: int = _ENERGY_WINDOW_MS
) -> float:
    """Time (sec) of the lowest-energy window within [lo_sec, hi_sec] — a good cut point."""
    if hi_sec <= lo_sec:
        return hi_sec
    win = max(1, int(framerate * window_ms / 1000))  # samples per window
    lo_s, hi_s = int(lo_sec * framerate), int(hi_sec * framerate)
    samples = array("h")
    samples.frombytes(frames[lo_s * 2:hi_s * 2])
    best_energy: float | None = None
    best_center = lo_s
    i = 0
    while i < len(samples):
        window = samples[i:i + win]
        if not window:
            break
        energy = sum(abs(x) for x in window) / len(window)
        if best_energy is None or energy < best_energy:
            best_energy = energy
            best_center = lo_s + i + len(window) // 2
        i += win
    return best_center / framerate


def chunk_spans(
    frames: bytes,
    framerate: int,
    max_bytes: int,
    chunk_seconds: float,
    search_seconds: float = _CHUNK_SEARCH_SECONDS,
    safety: float = _CHUNK_SAFETY,
) -> list[tuple[float, float]]:
    """Contiguous, silence-aware spans covering the whole channel, each under the byte limit."""
    bytes_per_sec = framerate * 2
    total_sec = len(frames) / bytes_per_sec
    max_by_bytes = (max_bytes * safety) / bytes_per_sec
    eff = min(chunk_seconds, max_by_bytes)
    if eff <= 0:
        raise RuntimeError("openai_max_bytes is too small to form a single chunk")

    spans: list[tuple[float, float]] = []
    start = 0.0
    while total_sec - start > eff:
        target = start + eff
        lo = max(start + eff * 0.5, target - search_seconds)         # never shorter than ~half eff
        hi = min(target + search_seconds, start + max_by_bytes, total_sec)  # never over the limit
        cut = quietest_point(frames, framerate, lo, hi)
        if cut <= start:  # safety: guarantee forward progress
            cut = hi
        spans.append((start, cut))
        start = cut
    spans.append((start, total_sec))

    for a, b in spans:  # invariant: every span fits in one request
        if (b - a) > max_by_bytes + 1e-6:
            raise RuntimeError(f"chunk span {a:.1f}-{b:.1f}s still exceeds the OpenAI size limit")
    return spans


class ASRBackend(Protocol):
    name: str

    def transcribe_channel(self, audio_file: str | Path) -> dict:
        ...


# --------------------------------------------------------------------------- #
# Local backend: faster-whisper (CTranslate2)
# --------------------------------------------------------------------------- #
class FasterWhisperBackend:
    def __init__(self, cfg: Config):
        from faster_whisper import WhisperModel  # lazy: only needed for this backend

        self.cfg = cfg
        asr = cfg.asr
        self.name = asr["model"]
        self.model = WhisperModel(
            asr["model"], device=asr["device"], compute_type=asr["compute_type"]
        )

    def transcribe_channel(self, audio_file: str | Path) -> dict:
        asr = self.cfg.asr
        segments_iter, _info = self.model.transcribe(
            str(audio_file),
            language=asr.get("language", "en"),
            beam_size=asr.get("beam_size", 5),
            vad_filter=asr.get("vad_filter", True),
            word_timestamps=True,
            initial_prompt=asr.get("initial_prompt"),
        )
        segments: list[dict] = []
        words: list[dict] = []
        for seg in segments_iter:  # generator — consuming it runs inference
            segments.append(
                {"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip()}
            )
            for w in seg.words or []:
                words.append(
                    {
                        "word": w.word.strip(),
                        "start": float(w.start),
                        "end": float(w.end),
                        "prob": float(w.probability),
                    }
                )
        return {"segments": segments, "words": words}


# --------------------------------------------------------------------------- #
# Hosted backend: OpenAI transcription API
# --------------------------------------------------------------------------- #
class OpenAIWhisperBackend:
    def __init__(self, cfg: Config):
        import openai  # lazy: only needed for this backend

        self.cfg = cfg
        self.model = cfg.asr.get("openai_model", "whisper-1")
        self.name = f"openai:{self.model}"
        self.max_bytes = int(cfg.asr.get("openai_max_bytes", OPENAI_DEFAULT_MAX_BYTES))
        self.chunk_seconds = float(cfg.asr.get("openai_chunk_seconds", 600))
        # Reads OPENAI_API_KEY from the environment.
        self.client = openai.OpenAI()
        self._word_ts = self.model == "whisper-1"
        if not self._word_ts:
            print(
                f"[asr] WARNING: model '{self.model}' does not return word timestamps; "
                "WER alignment will be empty. Use whisper-1 for the WER stage."
            )

    def _transcribe_file(self, path: str | Path) -> dict:
        """One OpenAI request → {segments, words} with timestamps local to this file."""
        asr = self.cfg.asr
        kwargs: dict = {
            "model": self.model,
            "language": asr.get("language", "en"),
            "response_format": "verbose_json",
        }
        if asr.get("initial_prompt"):
            kwargs["prompt"] = asr["initial_prompt"]
        if self._word_ts:
            kwargs["timestamp_granularities"] = ["word", "segment"]

        with open(path, "rb") as f:
            resp = self.client.audio.transcriptions.create(file=f, **kwargs)

        segments: list[dict] = []
        for seg in getattr(resp, "segments", None) or []:
            segments.append(
                {"start": float(seg.start), "end": float(seg.end), "text": seg.text.strip()}
            )
        words: list[dict] = []
        for w in getattr(resp, "words", None) or []:
            words.append(
                {"word": w.word.strip(), "start": float(w.start), "end": float(w.end), "prob": None}
            )
        # Models without segment timestamps still return full text — keep it for the
        # merged transcript even though WER alignment will be empty.
        if not segments and getattr(resp, "text", None):
            segments = [{"start": 0.0, "end": 0.0, "text": resp.text.strip()}]
        return {"segments": segments, "words": words}

    def transcribe_channel(self, audio_file: str | Path) -> dict:
        audio_file = Path(audio_file)
        # Small enough for a single request — keep the original fast path.
        if audio_file.stat().st_size <= self.max_bytes:
            return self._transcribe_file(audio_file)

        # Oversized: split into sub-limit, silence-aware chunks, transcribe each, and
        # offset every timestamp by the chunk's start so the merged stream is in global time.
        frames, framerate = primock_io.read_wave(audio_file)
        bytes_per_sec = framerate * 2
        spans = chunk_spans(frames, framerate, self.max_bytes, self.chunk_seconds)
        print(f"[asr] {audio_file.name}: {audio_file.stat().st_size / 1e6:.1f} MB "
              f"> limit; splitting into {len(spans)} chunks", flush=True)

        segments: list[dict] = []
        words: list[dict] = []
        with tempfile.TemporaryDirectory() as tmp:
            for idx, (c_start, c_end) in enumerate(spans):
                fb = (int(round(c_start * bytes_per_sec)) // 2) * 2  # whole 16-bit frames
                tb = (int(round(c_end * bytes_per_sec)) // 2) * 2
                chunk_path = Path(tmp) / f"chunk_{idx}.wav"
                primock_io.write_wave(chunk_path, frames[fb:tb])
                res = self._transcribe_file(chunk_path)
                for s in res["segments"]:
                    segments.append({"start": s["start"] + c_start,
                                     "end": s["end"] + c_start, "text": s["text"]})
                for w in res["words"]:
                    words.append({"word": w["word"], "start": w["start"] + c_start,
                                  "end": w["end"] + c_start, "prob": w.get("prob")})
        segments.sort(key=lambda s: s["start"])
        words.sort(key=lambda w: w["start"])
        return {"segments": segments, "words": words}


# --------------------------------------------------------------------------- #
# Selection
# --------------------------------------------------------------------------- #
def load_backend(cfg: Config) -> ASRBackend:
    backend = cfg.asr.get("backend", "faster-whisper")
    if backend == "openai":
        return OpenAIWhisperBackend(cfg)
    if backend in ("faster-whisper", "faster_whisper"):
        return FasterWhisperBackend(cfg)
    raise ValueError(f"unknown asr.backend: {backend!r} (expected 'faster-whisper' or 'openai')")


def transcribe_consultation(backend: ASRBackend, cfg: Config, cid: str) -> dict:
    channels: dict[str, dict] = {}
    for speaker in primock_io.SPEAKERS:
        audio_file = primock_io.audio_path(cfg.primock_root, cid, speaker)
        channels[speaker] = backend.transcribe_channel(audio_file)
    return {"cid": cid, "model": backend.name, "channels": channels}
