#!/usr/bin/env python3
"""Stage 1: run the checklist-validated note agent over the consultations."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.agent.run import main  # noqa: E402

if __name__ == "__main__":
    main()
