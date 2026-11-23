"""Random allocation at the same mean k as the router policy (design 7.2)."""

from __future__ import annotations

import random
from collections.abc import Sequence

from ..types import GradedSample
from .self_consistency import _decisions, group_by_question, vote_result


def random_allocation(graded_pool: Sequence[GradedSample], k: int, mean_k: float, seed: int = 0):
    """Give k samples to a random subset of questions so that the mean k matches."""
    groups = group_by_question(graded_pool)
    # Same budget formula as the router threshold: mean = 1 + f * (k - 1)
    f = min(max((mean_k - 1) / (k - 1), 0.0), 1.0)
    qids = sorted(groups)
    chosen = set(random.Random(seed).sample(qids, round(f * len(qids))))
    per_question = {}
    for qid in qids:
        samples = groups[qid]
        n = min(k, len(samples)) if qid in chosen else 1
        per_question[qid] = vote_result(samples, n, rounds=1)
    return per_question, _decisions(per_question)
