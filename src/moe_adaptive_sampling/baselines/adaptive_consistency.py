"""Adaptive-Consistency (Aggarwal et al., 2023), replayed from the pool."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ..types import GradedSample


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
    raise NotImplementedError("M5: Adaptive-Consistency")
