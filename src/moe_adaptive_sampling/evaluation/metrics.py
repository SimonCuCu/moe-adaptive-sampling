"""Accuracy, cost and error-prediction metrics (M4-M5)."""

from __future__ import annotations

from collections.abc import Sequence

import torch

from ..types import SimulationResult


def _mean(result: SimulationResult, key: str) -> float:
    values = [float(r[key]) for r in result.per_question.values()]
    if not values:
        raise ValueError(f"{result.method}: no questions")
    return sum(values) / len(values)


def accuracy(result: SimulationResult) -> float:
    return _mean(result, "correct")


def average_tokens(result: SimulationResult) -> float:
    return _mean(result, "tokens")


def mean_rounds(result: SimulationResult) -> float:
    return _mean(result, "rounds")


def auroc(scores: Sequence[float], errors: Sequence[bool]) -> float:
    """AUROC of `scores` for predicting `errors` (C1).

    Chance that a random WRONG question has a higher score than a random RIGHT one.
    0.5 = score is useless (coin flip), 1.0 = perfect, below 0.5 = backwards.
    Ties count as half.
    """
    scores = torch.tensor(scores, dtype=torch.float64)
    errors = torch.tensor(errors, dtype=torch.bool)
    pos, neg = scores[errors], scores[~errors]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    diff = pos[:, None] - neg[None, :]  # every wrong-vs-right pair
    return float(((diff > 0).sum() + 0.5 * (diff == 0).sum()) / diff.numel())


def paired_gain(correct_k1: Sequence[bool], correct_k: Sequence[bool], group: Sequence[bool]) -> dict[str, float]:
    """Paired accuracy gain from 1 to k samples inside / outside a score group (C2).

    All three lists are per question, in the same order. `group[i]` is True for questions
    in the group (e.g. high score). Gain = accuracy with k samples - accuracy with 1,
    on the same questions.
    """
    if not len(correct_k1) == len(correct_k) == len(group):
        raise ValueError("correct_k1, correct_k and group must have the same length")

    def gain(members: list[int]) -> float:
        if not members:
            return float("nan")
        return sum(float(correct_k[i]) - float(correct_k1[i]) for i in members) / len(members)

    inside = [i for i, g in enumerate(group) if g]
    outside = [i for i, g in enumerate(group) if not g]
    return {"in_group": gain(inside), "out_group": gain(outside), "n_in": float(len(inside)), "n_out": float(len(outside))}
