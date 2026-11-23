"""Replay a method over the shared pool: samples 0..k-1 per question (design 7.2)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from ..types import GradedSample, SimulationResult


@dataclass
class MethodSpec:
    name: str
    # e.g. "router_threshold", "fixed_sc", "adaptive_consistency", "esc", "random", "single"
    kind: str
    params: dict[str, Any] = field(default_factory=dict)


def simulate(
    method: MethodSpec,
    graded_pool: Sequence[GradedSample],
    scores: Mapping[str, float] | None = None,
    graded_greedy: Sequence[GradedSample] | None = None,
) -> SimulationResult:
    """Per-question answer, correctness, tokens used, rounds, and latency components."""
    raise NotImplementedError("M5: simulator")
