"""Merge per-channel ASR output into a single speaker-labelled transcript.

Mirrors ``primock57/scripts/textgrid_to_transcript.get_combined_transcript`` but
operates on ASR segments instead of TextGrid intervals: interleave the doctor and
patient utterances by start time and prefix each with its speaker. This transcript
is the input to the structured-extraction stage.
"""
from __future__ import annotations


def merge_transcript(asr_result: dict) -> str:
    rows: list[dict] = []
    for speaker, data in asr_result["channels"].items():
        for seg in data["segments"]:
            text = seg["text"].strip()
            if text:
                rows.append({"start": seg["start"], "speaker": speaker.capitalize(), "text": text})
    rows.sort(key=lambda r: r["start"])
    return "\n".join(f"{r['speaker']}: {r['text']}" for r in rows)
