"""Baselines replayed from the shared sample pool (M5). Interfaces only in M1."""

from .adaptive_consistency import adaptive_consistency
from .early_stopping import early_stopping_sc
from .random_allocation import random_allocation
from .self_consistency import fixed_self_consistency, single_sample

__all__ = [
    "adaptive_consistency",
    "early_stopping_sc",
    "fixed_self_consistency",
    "random_allocation",
    "single_sample",
]
