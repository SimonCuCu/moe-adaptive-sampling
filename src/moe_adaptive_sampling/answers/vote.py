"""Majority voting with deterministic tie-breaking (design 7.3)."""

from __future__ import annotations

from collections.abc import Sequence


def majority_vote(answers: Sequence[str | None]) -> str | None:
    """Most frequent non-None answer; ties go to the answer that appears first
    (lowest sample index). Returns None if every answer is None."""
    raise NotImplementedError("M2: majority vote")
