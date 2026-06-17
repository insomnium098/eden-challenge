"""Configuration loading for scenario_2.

Loads ``config.yaml`` and applies environment-variable overrides. Nested keys use a
double underscore and an ``S2_`` prefix, e.g.::

    S2_AGENT__INPUT=ground_truth   -> config["agent"]["input"]  = "ground_truth"
    S2_LLM__MODEL=claude-sonnet-4-6

Friendly shortcuts (take precedence): PRIMOCK_ROOT, SCENARIO1_DATA, OUTPUT_DIR,
DATABASE_URL, ANTHROPIC_MODEL, ANTHROPIC_THINKING, INPUT_SOURCE.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

SCENARIO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = SCENARIO_ROOT / "config.yaml"


def _coerce(reference: Any, raw: str) -> Any:
    if isinstance(reference, bool):
        return raw.strip().lower() in {"1", "true", "yes", "on"}
    if isinstance(reference, int):
        return int(raw)
    if isinstance(reference, float):
        return float(raw)
    return raw


def _apply_env_overrides(cfg: dict) -> dict:
    for env_key, raw in os.environ.items():
        if not env_key.startswith("S2_"):
            continue
        path = env_key[len("S2_"):].lower().split("__")
        node = cfg
        for part in path[:-1]:
            if not isinstance(node.get(part), dict):
                node[part] = {}
            node = node[part]
        leaf = path[-1]
        node[leaf] = _coerce(node.get(leaf), raw)

    # Top-level shortcuts.
    if os.environ.get("PRIMOCK_ROOT"):
        cfg["primock_root"] = os.environ["PRIMOCK_ROOT"]
    if os.environ.get("SCENARIO1_DATA"):
        cfg["scenario1_data"] = os.environ["SCENARIO1_DATA"]
    if os.environ.get("OUTPUT_DIR"):
        cfg["output_dir"] = os.environ["OUTPUT_DIR"]
    if os.environ.get("DATABASE_URL"):
        cfg["database_url"] = os.environ["DATABASE_URL"]

    # LLM / agent shortcuts.
    cfg.setdefault("llm", {})
    cfg.setdefault("agent", {})
    if os.environ.get("ANTHROPIC_MODEL"):
        cfg["llm"]["model"] = os.environ["ANTHROPIC_MODEL"]
    if os.environ.get("ANTHROPIC_THINKING"):
        cfg["llm"]["thinking"] = os.environ["ANTHROPIC_THINKING"]
    if os.environ.get("INPUT_SOURCE"):
        cfg["agent"]["input"] = os.environ["INPUT_SOURCE"]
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
    def scenario1_data(self) -> Path:
        return Path(self._data["scenario1_data"])

    @property
    def database_url(self) -> str:
        return self._data["database_url"]

    @property
    def agent(self) -> dict:
        return self._data["agent"]

    @property
    def llm(self) -> dict:
        return self._data["llm"]

    @property
    def output_dir(self) -> Path:
        out = self._data["output_dir"]
        return Path(out) if os.path.isabs(out) else (SCENARIO_ROOT / out)

    @property
    def notes_dir(self) -> Path:
        return self.output_dir / "agent_notes"

    @property
    def reports_dir(self) -> Path:
        """Where eval writes report artifacts (e.g. the WER report the frontend reads)."""
        return self.output_dir / "reports"

    @property
    def patient_records_cache(self) -> Path:
        """JSON cache of the LLM-extracted mock patient records (so re-ingest is free)."""
        return self.output_dir / "patient_records.json"

    @property
    def terminology_file(self) -> Path:
        """The curated terminology mapping file ingested into terminology_map."""
        raw = self._data.get("terminology_file", "terminology.yaml")
        return Path(raw) if os.path.isabs(raw) else (SCENARIO_ROOT / raw)

    def ensure_dirs(self) -> None:
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.notes_dir.mkdir(parents=True, exist_ok=True)


def load_config(path: str | os.PathLike | None = None) -> Config:
    cfg_path = Path(path) if path else DEFAULT_CONFIG_PATH
    with open(cfg_path) as f:
        data = yaml.safe_load(f)
    return Config(_apply_env_overrides(data))
