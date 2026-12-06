"""Metrics, latency summaries and artifact validation (M3-M6). Interfaces only in M1."""

from .bootstrap import (
    BootstrapCI,
    bootstrap_auroc,
    bootstrap_auroc_diff,
    bootstrap_mean,
    compare_group_gain,
    compare_to_random,
    compare_to_random_at_equal_tokens,
)
from .latency import latency_summary, load_component_timings, method_latency, question_timing_estimate, round_sizes
from .metrics import accuracy, auroc, average_tokens, mean_rounds, paired_gain
from .validation import ValidationReport, validate_artifacts

__all__ = [
    "BootstrapCI",
    "bootstrap_auroc",
    "bootstrap_auroc_diff",
    "bootstrap_mean",
    "compare_group_gain",
    "compare_to_random",
    "compare_to_random_at_equal_tokens",
    "accuracy",
    "auroc",
    "average_tokens",
    "mean_rounds",
    "paired_gain",
    "latency_summary",
    "load_component_timings",
    "method_latency",
    "round_sizes",
    "question_timing_estimate",
    "ValidationReport",
    "validate_artifacts",
]
