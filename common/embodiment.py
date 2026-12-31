"""Read the embodiment (hand) selection from configs/embodiment.json.

configs/ is a plain data directory (JSON only, no Python); this loader is
the single accessor. The file is read from the repository root, so this
project runs from a checkout (editable install), consistent with the
other data paths under data/.
"""
from __future__ import annotations

import json
from pathlib import Path


def default_embodiment() -> str:
    path = Path(__file__).resolve().parents[1] / "configs" / "embodiment.json"
    return json.loads(path.read_text())["default_embodiment"]
