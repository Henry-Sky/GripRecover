"""Hand (embodiment) implementations, one subpackage per hand codename.

- ``hands.<name>.spec``: native MuJoCo derivation and the hand's single
  source of shared constants (joints, masks, palm boxes, cube, asset dir).
  Importable on both macOS and Ubuntu (mujoco only).
- ``hands.<name>.entity``: mjlab ``EntityCfg`` binding. Linux/pod only —
  it imports the GPU stack and must never be imported on macOS.

Callers select a hand by codename (from configs or CLI); nothing outside
``hands/<name>/`` hardcodes a specific hand.
"""
from __future__ import annotations

import importlib


def spec_module(embodiment: str):
    """Import and return ``hands.<embodiment>.spec``."""
    return importlib.import_module(f"hands.{embodiment}.spec")


def entity_module(embodiment: str):
    """Import and return ``hands.<embodiment>.entity`` (Linux/pod only)."""
    return importlib.import_module(f"hands.{embodiment}.entity")
