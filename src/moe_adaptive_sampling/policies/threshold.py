"""Score -> number of samples policies (M5).

The k=1 branch uses pool sample 0 by default (design 7.2); the greedy variant is a
simulation option, not a policy concern.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence


class Policy(ABC):
    @abstractmethod
    def decide(self, score: float) -> int:
        """Number of samples k to draw for a question with score `score`."""


class ThresholdPolicy(Policy):
    """Binary policy: k samples if score > tau, else 1."""

    def __init__(self, tau: float, k: int) -> None:
        self.tau = tau
        self.k = k

    def decide(self, score: float) -> int:
        raise NotImplementedError("M5: binary threshold policy")


class MultiLevelPolicy(Policy):
    """Increasing k with score (explored only if the binary policy works)."""

    def __init__(self, taus: Sequence[float], ks: Sequence[int]) -> None:
        self.taus = list(taus)
        self.ks = list(ks)

    def decide(self, score: float) -> int:
        raise NotImplementedError("M5: multi-level policy")
