"""Load pure-data configs from the repository's configs/ directory.

configs/ holds hand-editable YAML (commentable parameters; only YAML is
loaded here) plus machine-generated JSON snapshots such as initial-state
captures, which are not read by this loader.
"""
from __future__ import annotations

from pathlib import Path

import yaml


def load_config(name: str) -> dict:
    """Return the parsed contents of configs/<name>.yaml."""
    path = Path(__file__).resolve().parents[1] / "configs" / f"{name}.yaml"
    return yaml.safe_load(path.read_text())
