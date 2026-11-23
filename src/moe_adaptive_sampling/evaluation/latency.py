"""Question-level latency (design 7.4). Percentiles are taken over question totals."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..types import PolicyDecision, QuestionTiming


def question_timing_estimate(
    decision: PolicyDecision,
    measured: Mapping[str, object],
    include_router_prefill: bool = True,
) -> QuestionTiming:
    """Combine measured components at the actual chosen k / round sizes into a
    per-question total. Marked as an estimate (`measured_end_to_end=False`)."""
    raise NotImplementedError("M6: latency estimate")


def latency_summary(timings: Sequence[QuestionTiming], percentiles: Sequence[float] = (50, 95)) -> dict[str, float]:
    raise NotImplementedError("M6: latency summary")
