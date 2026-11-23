"""Random allocation at the same mean k as the router policy (design 7.2)."""

from __future__ import annotations

from collections.abc import Sequence

from ..types import GradedSample


def random_allocation(graded_pool: Sequence[GradedSample], k: int, mean_k: float, seed: int = 0):
    """Give k samples to a random subset of questions so that the mean k matches."""
    raise NotImplementedError("M5: random allocation baseline")
