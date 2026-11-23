"""Backend-agnostic sampling interface (design D7)."""

from __future__ import annotations

import dataclasses
from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any

from ...config import SamplingParams
from ...keys import SAMPLE_SOURCES, stable_seed
from ...types import GenerationResult, TokenizedPrompt

__all__ = ["SamplingBackend", "SamplingParams", "request_seed", "check_source"]


def request_seed(params: SamplingParams, question_id: str) -> int | None:
    """Per-question seed: reproducible and independent of batch composition or order."""
    return stable_seed(params.seed, question_id)


def check_source(params: SamplingParams, source: str) -> None:
    if source not in SAMPLE_SOURCES:
        raise ValueError(f"unknown sample source {source!r}")
    if source == "greedy" and not params.is_greedy:
        raise ValueError("source='greedy' requires temperature=0")
    if source == "pool" and params.is_greedy:
        raise ValueError("source='pool' requires temperature > 0")


class SamplingBackend(ABC):
    """Generates samples from pre-tokenized prompts.

    Implementations must condition on `prompt.prompt_token_ids` exactly (no
    re-tokenization, no extra BOS/EOS) and return results in input order.
    """

    name: str = "abstract"

    @abstractmethod
    def generate(
        self,
        prompts: Sequence[TokenizedPrompt],
        params: SamplingParams,
        source: str,
    ) -> list[GenerationResult]: ...

    @property
    @abstractmethod
    def provenance(self) -> dict[str, Any]: ...

    def close(self) -> None:  # noqa: B027 - optional hook
        """Release engine resources (GPU memory)."""

    @staticmethod
    def params_dict(params: SamplingParams, seed: int | None) -> dict[str, Any]:
        d = dataclasses.asdict(params)
        d["request_seed"] = seed
        return d
