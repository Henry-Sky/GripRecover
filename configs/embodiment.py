"""Embodiment (hand model) selection.

This module is the single place a hand codename is chosen for defaults.
Task registration files, preview and cache tooling read it; the hand's own
implementation lives under ``mac/hands/<name>/`` and ``pod/hands/<name>/``.
"""
DEFAULT_EMBODIMENT = "b2v4"
