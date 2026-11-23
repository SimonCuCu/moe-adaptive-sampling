"""Router uncertainty score S(q) (M4).

    H_norm(p) = -(1 / log E) * sum_i p_i log p_i,   p = softmax(router_logits) over all E experts
    S(q)      = aggregate over selected layers and tokens of H_norm
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from ..types import RouterTrace

LayerSpec = Literal["early", "late", "all"] | list[int]
TokenSpan = Literal["prompt", "question", "response"]


@dataclass
class RouterScoreConfig:
    layers: LayerSpec = "all"
    token_aggregation: Literal["mean", "max"] = "mean"
    layer_aggregation: Literal["mean", "max"] = "mean"
    span: TokenSpan = "prompt"


def normalized_entropy(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Entropy of `probs` along `dim`, divided by log(E). Values in [0, 1]."""
    raise NotImplementedError("M4: normalized entropy")


def select_layers(trace: RouterTrace, spec: LayerSpec) -> torch.Tensor:
    """Return router logits [L_sel, T, E] for the requested MoE layers."""
    raise NotImplementedError("M4: layer selection")


def token_mask(trace: RouterTrace, span: TokenSpan) -> torch.Tensor:
    """Boolean mask [T] for prompt tokens, question-only tokens, or response tokens."""
    raise NotImplementedError("M4: token span selection")


def aggregate_tokens(values: torch.Tensor, how: Literal["mean", "max"]) -> float:
    raise NotImplementedError("M4: token aggregation")


def router_uncertainty_score(trace: RouterTrace, cfg: RouterScoreConfig) -> float:
    """S(q) for one trace."""
    raise NotImplementedError("M4: S(q)")
