"""Per-sample grading (M2). Grades are keyed by `sample_key`."""

from __future__ import annotations

from collections.abc import Sequence

from ..data.base import Question
from ..types import GenerationResult, GradedSample


def is_correct(pred: str | None, gold: str, dataset: str) -> bool:
    """`None` (unparseable) is always incorrect."""
    raise NotImplementedError("M2: answer equivalence")


def grade_samples(results: Sequence[GenerationResult], questions: Sequence[Question]) -> list[GradedSample]:
    raise NotImplementedError("M2: grading")
