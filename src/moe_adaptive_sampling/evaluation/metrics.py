"""Accuracy, cost and error-prediction metrics (M4-M5)."""

from __future__ import annotations

from collections.abc import Sequence

from ..types import SimulationResult


def accuracy(result: SimulationResult) -> float:
    raise NotImplementedError("M5: accuracy")


def average_tokens(result: SimulationResult) -> float:
    raise NotImplementedError("M5: average tokens per question")


def mean_rounds(result: SimulationResult) -> float:
    raise NotImplementedError("M5: mean sampling rounds")


def auroc(scores: Sequence[float], errors: Sequence[bool]) -> float:
    """AUROC of `scores` for predicting `errors` (C1)."""
    raise NotImplementedError("M4: AUROC")


def paired_gain(correct_k1: Sequence[bool], correct_k: Sequence[bool], group: Sequence[bool]) -> dict[str, float]:
    """Paired accuracy gain from 1 to k samples inside / outside a score group (C2)."""
    raise NotImplementedError("M5: paired accuracy gain")
