"""Threshold calibration on the calibration split only (design D11)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import torch


@dataclass
class TargetErrorRate:
    """Pick tau so questions above it cover a target share of calibration errors."""

    rate: float


@dataclass
class TargetAvgSamples:
    """Pick tau so the mean number of samples per question matches a budget."""

    avg_k: float
    k: int


def calibrate_threshold(
    scores: Sequence[float],
    errors: Sequence[bool],
    target: TargetErrorRate | TargetAvgSamples,
) -> float:
    if isinstance(target, TargetAvgSamples):
        # Share f of questions that get k samples so the mean is avg_k: 1 + f * (k - 1) = avg_k
        f = (target.avg_k - 1) / (target.k - 1)
        f = min(max(f, 0.0), 1.0)
        return float(torch.quantile(torch.tensor(scores, dtype=torch.float64), 1 - f))
    if isinstance(target, TargetErrorRate):
        # Scores of the questions the model got wrong, highest first.
        error_scores = sorted((s for s, e in zip(scores, errors) if e), reverse=True)
        if not error_scores:
            raise ValueError("no errors in the calibration set")
        needed = math.ceil(target.rate * len(error_scores))  # how many errors must be above tau
        if needed == 0:
            return math.inf  # nobody gets k samples
        cutoff = error_scores[needed - 1]  # the lowest-scoring error that must still be above tau
        # Highest tau that keeps that error strictly above it: the next score below the cutoff.
        below = [s for s in scores if s < cutoff]
        return max(below) if below else -math.inf
    raise TypeError(f"unknown target {target!r}")
