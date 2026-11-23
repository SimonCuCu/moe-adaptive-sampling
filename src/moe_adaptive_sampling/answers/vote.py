"""Majority voting with deterministic tie-breaking (design 7.3)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence


def majority_vote(answers: Sequence[str | None]) -> str | None:
    """Most frequent non-None answer; ties go to the answer that appears first
    (lowest sample index). Returns None if every answer is None."""
    answers = [a for a in answers if a is not None]
    if not answers:
        return None
    # Counter keeps first-seen order, so on a tie the earliest answer wins.
    return Counter(answers).most_common(1)[0][0]
