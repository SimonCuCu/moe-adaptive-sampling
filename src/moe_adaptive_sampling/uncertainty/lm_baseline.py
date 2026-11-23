"""Word-prediction uncertainty baseline on the prompt (M4).

Uses `RouterTrace.lm_token_logprobs` / `lm_entropy`, computed during extraction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from ..types import RouterTrace


@dataclass
class LMScoreConfig:
    statistic: Literal["mean_nll", "mean_entropy", "max_entropy"] = "mean_nll"
    span: Literal["prompt", "question"] = "prompt"
    # Ignore this many tokens at the start (the fixed chat-template prefix). Your n_prefix.
    skip_leading_tokens: int = 0


def lm_uncertainty_score(trace: RouterTrace, cfg: LMScoreConfig) -> float:
    """mean_nll = log(perplexity) of the prompt tokens, so exp(mean_nll) is your ppl."""
    if trace.lm_token_logprobs is None:
        raise ValueError(f"{trace.trace_key}: no LM stats; extract with router.lm_stats=true")
    if cfg.span != "prompt":
        raise NotImplementedError("M4: question-only span needs token offsets for the question")
    # Score tokens j in [first, prompt_len). Token j is predicted by entry j-1; token 0 has none.
    first = max(cfg.skip_leading_tokens, 1)
    if first >= trace.prompt_len:
        raise ValueError(f"{trace.trace_key}: no tokens left after skipping {cfg.skip_leading_tokens}")
    if cfg.statistic == "mean_nll":
        return -trace.lm_token_logprobs[first - 1 : trace.prompt_len - 1].float().mean().item()
    entropy = trace.lm_entropy[first - 1 : trace.prompt_len - 1].float()
    return entropy.mean().item() if cfg.statistic == "mean_entropy" else entropy.max().item()
