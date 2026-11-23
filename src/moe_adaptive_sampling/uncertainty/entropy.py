"""Router uncertainty score S(q) (M4).

    H_norm(p) = -(1 / log E) * sum_i p_i log p_i,   p = softmax(router_logits) over all E experts
    S(q)      = aggregate over selected layers and tokens of H_norm
"""

from __future__ import annotations

import math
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
    # Ignore this many tokens at the start (the fixed chat-template prefix). Your n_prefix.
    skip_leading_tokens: int = 0


def normalized_entropy(probs: torch.Tensor, dim: int = -1) -> torch.Tensor:
    """Entropy of `probs` along `dim`, divided by log(E). Values in [0, 1]."""
    probs = probs.float()
    logp = probs.clamp_min(1e-38).log()
    return -(probs * logp).sum(dim=dim) / math.log(probs.shape[dim])


def select_layers(trace: RouterTrace, spec: LayerSpec) -> torch.Tensor:
    """Return router logits [L_sel, T, E] for the requested MoE layers."""
    L = len(trace.moe_layer_indices)
    if spec == "all":
        rows = list(range(L))
    elif spec == "early":
        rows = list(range(L // 2))  # first half of the MoE layers
    elif spec == "late":
        rows = list(range(L // 2, L))  # second half
    else:
        # a list of decoder layer indices, e.g. [0, 5, 15]
        rows = [trace.moe_layer_indices.index(layer) for layer in spec]
    return trace.router_logits[rows]


def token_mask(trace: RouterTrace, span: TokenSpan) -> torch.Tensor:
    """Boolean mask [T] for prompt tokens, question-only tokens, or response tokens."""
    mask = torch.zeros(trace.seq_len, dtype=torch.bool)
    if span == "prompt":
        mask[: trace.prompt_len] = True
    elif span == "response":
        mask[trace.prompt_len :] = True
    else:
        raise NotImplementedError("M4: question-only span needs token offsets for the question")
    return mask


def aggregate_tokens(values: torch.Tensor, how: Literal["mean", "max"]) -> float:
    return values.mean().item() if how == "mean" else values.max().item()


def router_uncertainty_score(trace: RouterTrace, cfg: RouterScoreConfig) -> float:
    """S(q) for one trace."""
    probs = torch.softmax(select_layers(trace, cfg.layers).float(), dim=-1)
    H = normalized_entropy(probs)  # [L_sel, T]
    mask = token_mask(trace, cfg.span)
    mask[: cfg.skip_leading_tokens] = False
    H = H[:, mask]
    if H.shape[1] == 0:
        raise ValueError(f"{trace.trace_key}: no tokens left after skipping {cfg.skip_leading_tokens}")
    # combine layers for each token, then combine tokens
    per_token = H.mean(dim=0) if cfg.layer_aggregation == "mean" else H.max(dim=0).values
    return aggregate_tokens(per_token, cfg.token_aggregation)
