"""Word Error Rate of scenario_1's ASR output against the TextGrid ground truth.

Ported from ``scenario_1/src/eval_asr/wer.py`` so scenario_2's eval stage can
(re)compute the WER report itself instead of depending on scenario_1 being run.

Protocol (the "window alignment" method): for each annotated reference utterance
``[from, to]`` we take the ASR words from the same channel whose timing overlaps
that window, concatenate them in time order, and score reference-vs-hypothesis
with ``jiwer``. Restricting the hypothesis to annotated-speech windows keeps the
comparison fair — it excludes silence and ``<UNIN/>`` gaps that the annotators
left blank but that Whisper might still transcribe.

Both sides are normalised with ``primock_io.preprocess_text`` — the exact
normalisation the dataset authors use for their own WER references.
"""
from __future__ import annotations

import json
from pathlib import Path

import jiwer

from src import primock_io


def _overlaps(word: dict, start: float, end: float) -> bool:
    return word["start"] < end and word["end"] > start


def _counts(reference: str, hypothesis: str) -> dict | None:
    """jiwer word-level counts for one (ref, hyp) pair; None if ref is empty."""
    if not reference:
        return None
    out = jiwer.process_words(reference, hypothesis if hypothesis else " ")
    return {
        "hits": out.hits,
        "substitutions": out.substitutions,
        "insertions": out.insertions,
        "deletions": out.deletions,
        "ref_words": out.hits + out.substitutions + out.deletions,
    }


def _wer(counts: dict) -> float:
    denom = counts["hits"] + counts["substitutions"] + counts["deletions"]
    if denom == 0:
        return 0.0
    return (counts["substitutions"] + counts["deletions"] + counts["insertions"]) / denom


def channel_counts(primock_root, cid: str, speaker: str, asr_words: list[dict]) -> dict | None:
    ref_utts = primock_io.get_utterances_textgrid(
        primock_io.textgrid_path(primock_root, cid, speaker)  # type: ignore[arg-type]
    )
    ref_parts: list[str] = []
    hyp_parts: list[str] = []
    for u in ref_utts:
        ref_clean = primock_io.preprocess_text(u["text"])
        if not ref_clean:
            continue
        ref_parts.append(ref_clean)
        selected = [w["word"] for w in asr_words if _overlaps(w, u["from"], u["to"])]
        hyp_parts.append(primock_io.preprocess_text(" ".join(selected)))
    return _counts(" ".join(ref_parts).strip(), " ".join(hyp_parts).strip())


def _sum_counts(items: list[dict]) -> dict:
    keys = ("hits", "substitutions", "insertions", "deletions", "ref_words")
    total = {k: sum(it[k] for it in items) for k in keys}
    total["wer"] = _wer(total)
    return total


def consultation_wer(primock_root, cid: str, asr_result: dict) -> dict:
    """Per-speaker + combined WER for one consultation."""
    per_speaker: dict[str, dict] = {}
    for speaker in primock_io.SPEAKERS:
        words = asr_result["channels"][speaker]["words"]
        c = channel_counts(primock_root, cid, speaker, words)
        if c is not None:
            c["wer"] = _wer(c)
            per_speaker[speaker] = c
    combined = _sum_counts(list(per_speaker.values())) if per_speaker else {
        "hits": 0, "substitutions": 0, "insertions": 0, "deletions": 0,
        "ref_words": 0, "wer": 0.0,
    }
    return {"cid": cid, "speakers": per_speaker, "combined": combined}


def corpus_summary(results: list[dict]) -> dict:
    """Micro-averaged corpus WER (sum counts) + per-speaker breakdown."""
    summary = {"combined": _sum_counts([r["combined"] for r in results])}
    for speaker in primock_io.SPEAKERS:
        items = [r["speakers"][speaker] for r in results if speaker in r["speakers"]]
        if items:
            summary[speaker] = _sum_counts(items)
    summary["n_consultations"] = len(results)
    return summary


def load_asr_result(transcripts_dir: Path, cid: str) -> dict:
    with open(transcripts_dir / f"{cid}.json") as f:
        return json.load(f)
