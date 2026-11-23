"""Answer extraction from generated text (M2)."""

from __future__ import annotations


def extract_answer(text: str, dataset: str) -> str | None:
    """Return the final answer string, or None if unparseable (design 7.3).

    GSM8K: last number / "The answer is"; MATH: last `\\boxed{}`; ARC: choice letter.
    """
    raise NotImplementedError("M2: answer extraction")


def normalize_answer(answer: str, dataset: str) -> str:
    """Canonical form used for both voting and grading (numbers, fractions, LaTeX)."""
    raise NotImplementedError("M2: answer normalization")
