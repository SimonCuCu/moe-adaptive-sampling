"""Adaptive-Consistency (Aggarwal et al., 2023), replayed from the pool."""

from __future__ import annotations

from collections.abc import Sequence
from math import comb
from typing import Literal

from ..types import GradedSample
from .self_consistency import _decisions, group_by_question, vote_result


def _confident(answers: Sequence[str | None], confidence: float) -> bool:
    """Adaptive-Consistency's stopping test (the 'Beta' version).

    Question: given what we have seen, how sure are we that the leading answer
    would still be ahead if we kept sampling? With n1 votes for the leader and
    n2 for the runner-up, that probability is P(Beta(n1+1, n2+1) > 0.5).
    For whole numbers this equals a coin-flip binomial probability, so we can
    compute it exactly with no extra libraries.
    """
    counts: dict[str, int] = {}
    for a in answers:
        if a is not None:
            counts[a] = counts.get(a, 0) + 1
    if not counts:
        return False
    ranked = sorted(counts.values(), reverse=True)
    n1 = ranked[0]
    n2 = ranked[1] if len(ranked) > 1 else 0
    a, b = n1 + 1, n2 + 1
    n = a + b - 1
    prob = sum(comb(n, j) for j in range(a)) / 2**n  # P(Binomial(n, 0.5) <= a-1)
    return prob >= confidence


def adaptive_consistency(
    graded_pool: Sequence[GradedSample],
    stopping_criterion: Literal["beta", "dirichlet", "random", "majority", "entropy"] = "beta",
    threshold: float = 0.95,
    step_size: int = 1,
    max_samples: int = 20,
):
    """Sample in rounds of `step_size` until the stopping criterion fires.

    Returns per-question answer, samples used and rounds (final partial round counted).
    """
    if stopping_criterion != "beta":
        raise NotImplementedError(f"M5: Adaptive-Consistency stopping criterion {stopping_criterion!r}")
    per_question = {}
    for qid, samples in group_by_question(graded_pool).items():
        max_k = min(max_samples, len(samples))
        used = rounds = 0
        while used < max_k:
            used = min(used + step_size, max_k)
            rounds += 1
            if _confident([g.extracted_answer for g in samples[:used]], threshold):
                break
        per_question[qid] = vote_result(samples, used, rounds)
    return per_question, _decisions(per_question)
