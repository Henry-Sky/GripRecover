"""Cross-platform utilities: entry runtime checks, task discovery, physics fingerprints.

Importable on macOS and Ubuntu without mjlab/torch (runtime.py imports torch
lazily inside its Linux-only code path).
"""
