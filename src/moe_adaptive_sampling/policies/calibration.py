"""Threshold calibration on the calibration split only (design D11)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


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
    raise NotImplementedError("M5: threshold calibration")
