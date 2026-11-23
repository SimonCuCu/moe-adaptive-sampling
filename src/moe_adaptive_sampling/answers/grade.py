"""Per-sample grading (M2). Grades are keyed by `sample_key`."""

from __future__ import annotations

from collections.abc import Sequence

from ..data.base import Question
from ..types import GenerationResult, GradedSample
from .extract import extract_answer, normalize_answer


def is_correct(pred: str | None, gold: str, dataset: str) -> bool:
    """`None` (unparseable) is always incorrect."""
    if pred is None:
        return False
    return normalize_answer(pred, dataset) == normalize_answer(gold, dataset)


def grade_samples(results: Sequence[GenerationResult], questions: Sequence[Question]) -> list[GradedSample]:
    """Pull out each sample's answer, clean it up, and compare it with the gold answer."""
    by_id = {q.question_id: q for q in questions}
    graded = []
    for r in results:
        q = by_id[r.question_id]
        for s in r.samples:
            answer = normalize_answer(extract_answer(s.text, q.dataset), q.dataset)
            graded.append(
                GradedSample(
                    sample_key=s.sample_key,
                    extracted_answer=answer,
                    is_correct=is_correct(answer, q.gold_answer, q.dataset),
                    num_tokens=s.num_tokens,
                )
            )
    return graded
