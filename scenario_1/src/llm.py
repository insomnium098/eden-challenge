"""Anthropic client helpers shared by extraction and evaluation.

Uses ``messages.parse`` with a Pydantic ``output_format`` so every call returns a
schema-validated object (structured outputs). The frozen system prompt is sent as
a cache-control block so the prefix is reused across the 57 consultations.
"""
from __future__ import annotations

from typing import Type, TypeVar

import anthropic
from pydantic import BaseModel

from src.config import Config

T = TypeVar("T", bound=BaseModel)


def get_client() -> anthropic.Anthropic:
    # Reads ANTHROPIC_API_KEY from the environment.
    return anthropic.Anthropic()


def thinking_param(cfg: Config) -> dict:
    mode = cfg.llm.get("thinking", "adaptive")
    return {"type": "adaptive"} if mode == "adaptive" else {"type": "disabled"}


def parse_structured(
    client: anthropic.Anthropic,
    *,
    model: str,
    system: str,
    user: str,
    output_format: Type[T],
    max_tokens: int,
    thinking: dict,
) -> T:
    """Single structured-output call returning a validated Pydantic instance."""
    response = client.messages.parse(
        model=model,
        max_tokens=max_tokens,
        thinking=thinking,
        system=[
            {
                "type": "text",
                "text": system,
                "cache_control": {"type": "ephemeral"},
            }
        ],
        messages=[{"role": "user", "content": user}],
        output_format=output_format,
    )
    parsed = response.parsed_output
    if parsed is None:
        raise RuntimeError(
            f"Structured parse failed (stop_reason={response.stop_reason}). "
            "Inspect the raw response; the model may have refused or hit max_tokens."
        )
    return parsed
