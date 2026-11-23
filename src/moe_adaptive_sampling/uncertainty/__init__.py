"""Router-entropy scores S(q) and the LM-uncertainty baseline (M4). Interfaces only in M1."""

from .entropy import (
    RouterScoreConfig,
    aggregate_tokens,
    normalized_entropy,
    router_uncertainty_score,
    select_layers,
    token_mask,
)
from .lm_baseline import LMScoreConfig, lm_uncertainty_score

__all__ = [
    "RouterScoreConfig",
    "aggregate_tokens",
    "normalized_entropy",
    "router_uncertainty_score",
    "select_layers",
    "token_mask",
    "LMScoreConfig",
    "lm_uncertainty_score",
]
