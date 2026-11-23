"""Sample-allocation policies and threshold calibration (M5). Interfaces only in M1."""

from .calibration import TargetAvgSamples, TargetErrorRate, calibrate_threshold
from .threshold import MultiLevelPolicy, Policy, ThresholdPolicy

__all__ = [
    "MultiLevelPolicy",
    "Policy",
    "ThresholdPolicy",
    "TargetAvgSamples",
    "TargetErrorRate",
    "calibrate_threshold",
]
