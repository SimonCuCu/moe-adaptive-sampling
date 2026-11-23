"""Early-Stopping Self-Consistency, ESC (Li et al., 2024), replayed from the pool."""

from __future__ import annotations

from collections.abc import Sequence

from ..types import GradedSample
from .self_consistency import _decisions, group_by_question, vote_result


def early_stopping_sc(graded_pool: Sequence[GradedSample], window_size: int = 5, max_samples: int = 20):
    """Draw windows of `window_size` samples; stop when a window is unanimous."""
    per_question = {}
    for qid, samples in group_by_question(graded_pool).items():
        max_k = min(max_samples, len(samples))
        used = rounds = 0
        while used < max_k:
            used = min(used + window_size, max_k)
            rounds += 1
            recent = [g.extracted_answer for g in samples[max(0, used - window_size) : used]]
            if recent[0] is not None and all(a == recent[0] for a in recent):
                break
        per_question[qid] = vote_result(samples, used, rounds)
    return per_question, _decisions(per_question)
