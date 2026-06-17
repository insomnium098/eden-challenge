"""Evaluation of the agent's enriched note against scenario_1's plain extraction.

Scoring each note independently against the terse clinician reference note doesn't discriminate
(both saturate; ROUGE penalises the richer note), so a **pairwise judge** (``compare.py``) scores
both notes side by side 0-100 on coverage / completeness / enrichment / terminology / safety and a
weighted composite, backed by deterministic, key-free signals (``enrichment.py`` terminology
counts, ``lexical.py`` ROUGE). Orchestrated by ``evaluate.py``, persisted by ``store.py``.
"""
