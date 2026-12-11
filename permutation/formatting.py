"""Shared p-value formatting for the permutation stage figures and reports."""
from __future__ import annotations


def format_q_labeled(value: float) -> str:
    return "q<.001" if value < 0.001 else f"q={value:.3f}"


def format_q_plain(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"
