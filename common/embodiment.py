"""Accessor for the embodiment (hand) selection in configs/embodiment.json."""
from __future__ import annotations

from common.config import load_config


def default_embodiment() -> str:
    return load_config("embodiment")["default_embodiment"]
