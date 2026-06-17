"""Shared ChatAnthropic builder for scenario_2.

One place to construct the LLM so the agent graph and the patient-record extraction
share the same model config — and the same opus-4.8 quirk handling:

- ``temperature`` is **opt-in**: the Opus 4.x family (incl. the ``claude-opus-4-8`` default)
  rejects it ("temperature is deprecated for this model"), and ``ChatAnthropic`` omits it from
  the request when unset. Only pass it through for models that still accept it (e.g. Haiku 4.5).
- ``thinking: adaptive`` is forwarded as ``{"type": "adaptive"}``; anything else leaves thinking
  unset (kept off so tool-calling + structured output stay simple).
"""
from __future__ import annotations

from langchain_anthropic import ChatAnthropic


def make_llm(cfg, *, max_tokens: int | None = None) -> ChatAnthropic:
    kwargs: dict = {
        "model": cfg.llm["model"],
        "max_tokens": max_tokens or cfg.llm.get("max_tokens", 4000),
    }
    if cfg.llm.get("thinking") == "adaptive":
        kwargs["thinking"] = {"type": "adaptive"}
    else:
        temperature = cfg.llm.get("temperature")
        if temperature is not None:
            kwargs["temperature"] = temperature
    return ChatAnthropic(**kwargs)
