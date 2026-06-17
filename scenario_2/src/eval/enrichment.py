"""Deterministic, objective enrichment metrics (no LLM, no API key).

``nonstandard_terms`` counts the colloquial / abbreviated terms still present in a note by running
it through the same terminology engine the agent uses (``src/terminology/standardize.py``): every
substitution the engine *would* make is a non-standard term the note failed to standardise. Lower
is better. scenario_2 adopts the standard terms; scenario_1's plain extraction does not — so this
discriminates the two cheaply and reproducibly.
"""
from __future__ import annotations

from src.terminology.standardize import Standardizer


def nonstandard_terms(text: str, entries: list[dict]) -> int:
    """Number of colloquial/abbreviated terms still present in ``text`` (0 = fully standard)."""
    if not text:
        return 0
    return Standardizer(entries).standardize(text)["count"]
