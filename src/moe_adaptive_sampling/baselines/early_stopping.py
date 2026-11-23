"""Early-Stopping Self-Consistency, ESC (Li et al., 2024), replayed from the pool."""

from __future__ import annotations

from collections.abc import Sequence

from ..types import GradedSample


def early_stopping_sc(graded_pool: Sequence[GradedSample], window_size: int = 5, max_samples: int = 20):
    """Draw windows of `window_size` samples; stop when a window is unanimous."""
    raise NotImplementedError("M5: ESC")
