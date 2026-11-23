"""Replay a method over the shared pool: samples 0..k-1 per question (design 7.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..baselines import (
    adaptive_consistency,
    early_stopping_sc,
    fixed_self_consistency,
    random_allocation,
    single_sample,
)
from ..baselines.self_consistency import group_by_question, vote_result
from ..policies import ThresholdPolicy
from ..types import GradedSample, SimulationResult


@dataclass
class MethodSpec:
    name: str
    # e.g. "router_threshold", "fixed_sc", "adaptive_consistency", "esc", "random", "single"
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


def _router_threshold(graded_pool: Sequence[GradedSample], scores: Mapping[str, float], tau: float, k: int) -> dict:
    """If the score is above the threshold tau, use k answers. Otherwise use one.

    The decision is made before any answer is written, so it is always 1 round.
    """
    policy = ThresholdPolicy(tau, k)
    per_question = {}
    for qid, samples in group_by_question(graded_pool).items():
        n = min(policy.decide(scores[qid]), len(samples))
        per_question[qid] = vote_result(samples, n, rounds=1)
    return per_question


def simulate(
    method: MethodSpec,
    graded_pool: Sequence[GradedSample],
    scores: Mapping[str, float] | None = None,
    graded_greedy: Sequence[GradedSample] | None = None,
) -> SimulationResult:
    """Per-question answer, correctness, tokens used, rounds, and latency components.

    Latency components are added in M6; for now each question has answer, correct,
    tokens, rounds and k.
    """
    p = method.params
    if method.kind == "router_threshold":
        if scores is None:
            raise ValueError("router_threshold needs scores")
        per_question = _router_threshold(graded_pool, scores, p["tau"], p["k"])
    elif method.kind == "single":
        if p.get("source", "pool0") == "greedy":
            if graded_greedy is None:
                raise ValueError("single with source='greedy' needs graded_greedy")
            per_question, _ = single_sample(graded_greedy, "greedy")
        else:
            per_question, _ = single_sample(graded_pool, "pool0")
    elif method.kind == "fixed_sc":
        per_question, _ = fixed_self_consistency(graded_pool, p["k"])
    elif method.kind == "adaptive_consistency":
        per_question, _ = adaptive_consistency(graded_pool, **p)
    elif method.kind == "esc":
        per_question, _ = early_stopping_sc(graded_pool, **p)
    elif method.kind == "random":
        per_question, _ = random_allocation(graded_pool, **p)
    else:
        raise ValueError(f"unknown method kind {method.kind!r}")
    return SimulationResult(method=method.name, per_question=per_question, config={"kind": method.kind, **p})
