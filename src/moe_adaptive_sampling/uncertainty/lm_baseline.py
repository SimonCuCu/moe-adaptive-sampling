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


def lm_uncertainty_score(trace: RouterTrace, cfg: LMScoreConfig) -> float:
    raise NotImplementedError("M4: LM-uncertainty baseline")
