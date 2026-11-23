"""Single-sample and fixed-k self-consistency (Wang et al., 2022)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ..types import GradedSample, PolicyDecision


def single_sample(graded_pool: Sequence[GradedSample], source: Literal["pool0", "greedy"] = "pool0"):
    """One answer per question: pool sample 0 or the greedy sample."""
    raise NotImplementedError("M5: single-sample baseline")


def fixed_self_consistency(graded_pool: Sequence[GradedSample], k: int) -> tuple[dict, list[PolicyDecision]]:
    """Majority vote over pool samples 0..k-1 for every question (k = 5, 10, 20)."""
    raise NotImplementedError("M5: fixed self-consistency")
