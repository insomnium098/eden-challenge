"""Configuration loading for scenario_1.

Loads ``config.yaml`` and applies environment-variable overrides. Nested keys are
addressed with a double underscore and an ``S1_`` prefix, e.g.::

    S1_ASR__MODEL=tiny           -> config["asr"]["model"]   = "tiny"
    S1_EXTRACTION__INPUT=ground_truth

Two top-level shortcuts are also honoured: ``PRIMOCK_ROOT`` and ``OUTPUT_DIR``.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

SCENARIO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = SCENARIO_ROOT / "config.yaml"


def _coerce(reference: Any, raw: str) -> Any:
    """Coerce an env-var string to the type of the existing config value."""
    if isinstance(reference, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(reference, int):
        return int(raw)
    if isinstance(reference, float):
        return float(raw)
    return raw


def _apply_env_overrides(cfg: dict) -> dict:
    for env_key, raw in os.environ.items():
        if not env_key.startswith("S1_"):
            continue
        path = env_key[len("S1_"):].lower().split("__")
        node = cfg
        for part in path[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        leaf = path[-1]
        node[leaf] = _coerce(node.get(leaf), raw)
    if os.environ.get("PRIMOCK_ROOT"):
        cfg["primock_root"] = os.environ["PRIMOCK_ROOT"]
    if os.environ.get("OUTPUT_DIR"):
        cfg["output_dir"] = os.environ["OUTPUT_DIR"]

    # Friendly .env shortcuts for model selection (take precedence over S1_* / yaml).
    cfg.setdefault("llm", {})
    cfg.setdefault("eval", {})
    model = os.environ.get("ANTHROPIC_MODEL")
    if model:
        cfg["llm"]["model"] = model
        cfg["eval"]["judge_model"] = model  # judge follows the extraction model by default
    judge_model = os.environ.get("ANTHROPIC_JUDGE_MODEL")
    if judge_model:
        cfg["eval"]["judge_model"] = judge_model  # decouple the judge if you want
    thinking = os.environ.get("ANTHROPIC_THINKING")
    if thinking:
        cfg["llm"]["thinking"] = thinking

    # Friendly .env shortcuts for the ASR backend.
    cfg.setdefault("asr", {})
    if os.environ.get("ASR_BACKEND"):
        cfg["asr"]["backend"] = os.environ["ASR_BACKEND"]
    if os.environ.get("OPENAI_ASR_MODEL"):
        cfg["asr"]["openai_model"] = os.environ["OPENAI_ASR_MODEL"]
    return cfg


class Config:
    """Thin attribute/dict accessor over the merged config."""

    def __init__(self, data: dict):
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def get(self, key: str, default: Any = None) -> Any:
        return self._data.get(key, default)

    @property
    def primock_root(self) -> Path:
        return Path(self._data["primock_root"])

    @property
    def output_dir(self) -> Path:
        return (SCENARIO_ROOT / self._data["output_dir"]) if not os.path.isabs(
            self._data["output_dir"]
        ) else Path(self._data["output_dir"])

    @property
    def asr(self) -> dict:
        return self._data["asr"]

    @property
    def llm(self) -> dict:
        return self._data["llm"]

    @property
    def extraction(self) -> dict:
        return self._data["extraction"]

    @property
    def eval(self) -> dict:
        return self._data["eval"]

    # Convenient output sub-directories ------------------------------------
    @property
    def transcripts_dir(self) -> Path:
        return self.output_dir / "transcripts_asr"

    @property
    def extractions_dir(self) -> Path:
        return self.output_dir / "extractions"

    @property
    def reports_dir(self) -> Path:
        return self.output_dir / "reports"

    def ensure_dirs(self) -> None:
        for d in (self.transcripts_dir, self.extractions_dir, self.reports_dir):
            d.mkdir(parents=True, exist_ok=True)


def load_config(path: str | os.PathLike | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path) as f:
        data = yaml.safe_load(f)
    data = _apply_env_overrides(data)
    return Config(data)
