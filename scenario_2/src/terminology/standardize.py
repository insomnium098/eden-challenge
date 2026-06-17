"""Deterministic terminology standardization engine (pure; no DB).

Given a list of mapping entries (static terms + regex patterns), ``Standardizer`` scans text
and replaces colloquial/abbreviated terms with their standard equivalents. The robustness lives
here, not in the dictionary:

- **Word-boundary aware** — anchored with ``(?<!\\w) ... (?!\\w)`` so "pee" is not matched
  inside "speech" and "MI" not inside "family". Works for terms containing non-word characters
  too (``N&V``, ``A&E``, ``O/E``, ``c/o``).
- **Longest-match-first** — at each position the longest competing match wins, so
  "shortness of breath on exertion" beats "shortness of breath" and multi-word lay phrases are
  handled.
- **Per-entry case sensitivity** — clinical abbreviations match case-sensitively (``SOB`` ≠
  "sob"); lay terms match any case.
- **Single left-to-right pass, non-overlapping** — each character is consumed once and the
  replacement text is never re-scanned, so an expansion can't trigger a cascade.
- **Pattern rules** — entries flagged ``is_pattern`` are regexes with a capture group;
  ``standard`` is a replacement template (``\\1 days``) applied with ``match.expand``.

``standardize`` returns the rewritten text *and* an auditable list of substitutions, so the
caller (the agent) can adopt standard terms while keeping judgment over ambiguous ones.
"""
from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass
class _Rule:
    regex: re.Pattern
    standard: str          # replacement (template with \1.. when is_pattern)
    category: str
    is_pattern: bool


def _make_rule(term: str, standard: str, category: str, is_pattern: bool, case_sensitive: bool) -> _Rule:
    flags = 0 if case_sensitive else re.IGNORECASE
    body = term if is_pattern else re.escape(term)
    # Lookarounds (not \b) so terms with non-word chars like "N&V" / "c/o" anchor correctly.
    regex = re.compile(rf"(?<!\w)(?:{body})(?!\w)", flags)
    return _Rule(regex=regex, standard=standard, category=category, is_pattern=is_pattern)


class Standardizer:
    def __init__(self, entries: list[dict]):
        self.rules = [
            _make_rule(
                e["term"],
                e["standard"],
                e.get("category") or "",
                bool(e.get("is_pattern")),
                bool(e.get("case_sensitive")),
            )
            for e in entries
        ]

    def _match_at(self, text: str, i: int):
        """Return (end, replacement, surface, category) for the longest rule matching at i."""
        best = None
        for rule in self.rules:
            m = rule.regex.match(text, i)
            if not m:
                continue
            if best is None or m.end() > best[0]:
                surface = m.group(0)
                replacement = m.expand(rule.standard) if rule.is_pattern else rule.standard
                best = (m.end(), replacement, surface, rule.category)
        return best

    def standardize(self, text: str) -> dict:
        """Rewrite ``text`` and report substitutions.

        Returns ``{standardized_text, substitutions: [{term, standard, category, count}],
        count}`` where ``substitutions`` is de-duplicated by (surface term, standard).
        """
        out: list[str] = []
        agg: dict[tuple[str, str], dict] = {}
        i, n = 0, len(text)
        while i < n:
            hit = self._match_at(text, i)
            if hit is None:
                out.append(text[i])
                i += 1
                continue
            end, replacement, surface, category = hit
            out.append(replacement)
            key = (surface, replacement)
            if key in agg:
                agg[key]["count"] += 1
            else:
                agg[key] = {"term": surface, "standard": replacement, "category": category, "count": 1}
            i = end

        return {
            "standardized_text": "".join(out),
            "substitutions": list(agg.values()),
            "count": sum(s["count"] for s in agg.values()),
        }
