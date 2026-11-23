"""Data contracts shared across stages (design section 4.2).

JSONL-backed records expose `to_dict` / `from_dict`. `RouterTrace` holds tensors and
is serialized by `io.TraceShardWriter` into ragged safetensors shards.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import torch

from .keys import ids_sha1, make_sample_key, parse_trace_key


class _JsonRecord:
    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, data: dict[str, Any]):
        return cls(**data)  # type: ignore[call-arg]


# --------------------------------------------------------------------------- #
# Prompts
# --------------------------------------------------------------------------- #


@dataclass
class PromptRecord(_JsonRecord):
    """A fully formatted prompt produced by the prompting module (M2)."""

    question_id: str
    prompt: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class TokenizerInfo(_JsonRecord):
    name_or_path: str
    revision: str | None
    add_special_tokens: bool
    chat_template_applied: bool
    chat_template_sha1: str | None


@dataclass
class TokenizedPrompt(_JsonRecord):
    """The single source of prompt token ids for every later stage (design D2).

    Invariant: `prompt_token_ids` are exactly what the template produced; no later
    stage adds BOS/EOS or re-tokenizes `prompt_text`.
    """

    question_id: str
    prompt_text: str
    prompt_token_ids: list[int]
    prompt_ids_sha1: str
    tokenizer: TokenizerInfo
    template: dict[str, Any] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if isinstance(self.tokenizer, dict):
            self.tokenizer = TokenizerInfo(**self.tokenizer)

    def verify(self) -> None:
        if ids_sha1(self.prompt_token_ids) != self.prompt_ids_sha1:
            raise ValueError(f"{self.question_id}: prompt_ids_sha1 does not match prompt_token_ids")


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #


@dataclass
class SampleRecord(_JsonRecord):
    sample_key: str
    prompt_ids_sha1: str
    text: str
    # Exact generated ids, including a terminating EOS if one was produced.
    token_ids: list[int]
    num_tokens: int
    finish_reason: str | None
    cumulative_logprob: float | None = None

    @property
    def question_id(self) -> str:
        return self.sample_key.rsplit("#", 2)[0]


@dataclass
class GenerationResult(_JsonRecord):
    question_id: str
    source: str
    prompt_ids_sha1: str
    samples: list[SampleRecord]
    sampling_params: dict[str, Any]
    timing: dict[str, Any]
    # Checkpoint / tokenizer / backend identity, carried on every record so artifacts
    # can be cross-checked in M3 even if files are moved or merged.
    provenance: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.samples = [SampleRecord(**s) if isinstance(s, dict) else s for s in self.samples]

    def sample(self, sample_index: int) -> SampleRecord:
        key = make_sample_key(self.question_id, self.source, sample_index)  # type: ignore[arg-type]
        for s in self.samples:
            if s.sample_key == key:
                return s
        raise KeyError(key)


# --------------------------------------------------------------------------- #
# Router traces
# --------------------------------------------------------------------------- #


@dataclass
class RouterTrace:
    """Raw router logits for one (prompt [+ response]) sequence.

    Shapes: `input_ids` [T], `router_logits` [L_moe, T, E] over *all* routed experts,
    `lm_token_logprobs` [T-1] where entry t = log p(input_ids[t+1] | input_ids[:t+1]),
    `lm_entropy` [T] where entry t = entropy of p(. | input_ids[:t+1]).
    Positions [0, prompt_len) are prompt tokens, [prompt_len, T) are response tokens.
    """

    trace_key: str
    model_key: str
    prompt_ids_sha1: str
    input_ids: torch.Tensor
    prompt_len: int
    moe_layer_indices: list[int]
    router_logits: torch.Tensor
    num_experts: int
    top_k: int
    lm_token_logprobs: torch.Tensor | None = None
    lm_entropy: torch.Tensor | None = None
    timing: dict[str, Any] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)

    @property
    def question_id(self) -> str:
        return parse_trace_key(self.trace_key)[0]

    @property
    def kind(self) -> str:
        return parse_trace_key(self.trace_key)[1]

    @property
    def seq_len(self) -> int:
        return int(self.input_ids.shape[0])

    def validate(self) -> None:
        T = self.seq_len
        L = len(self.moe_layer_indices)
        if tuple(self.router_logits.shape) != (L, T, self.num_experts):
            raise ValueError(
                f"{self.trace_key}: router_logits shape {tuple(self.router_logits.shape)} != {(L, T, self.num_experts)}"
            )
        if not 0 < self.prompt_len <= T:
            raise ValueError(f"{self.trace_key}: prompt_len {self.prompt_len} out of range for T={T}")
        if self.kind == "prompt" and self.prompt_len != T:
            raise ValueError(f"{self.trace_key}: prompt-only trace must have prompt_len == T")
        if ids_sha1(self.input_ids[: self.prompt_len].tolist()) != self.prompt_ids_sha1:
            raise ValueError(f"{self.trace_key}: prompt ids do not match prompt_ids_sha1")
        if self.lm_token_logprobs is not None and self.lm_token_logprobs.shape != (T - 1,):
            raise ValueError(f"{self.trace_key}: lm_token_logprobs must have shape ({T - 1},)")
        if self.lm_entropy is not None and self.lm_entropy.shape != (T,):
            raise ValueError(f"{self.trace_key}: lm_entropy must have shape ({T},)")


# --------------------------------------------------------------------------- #
# Downstream records (populated from M2 onward)
# --------------------------------------------------------------------------- #


@dataclass
class ScoredQuestion(_JsonRecord):
    question_id: str
    scores: dict[str, float]


@dataclass
class GradedSample(_JsonRecord):
    sample_key: str
    extracted_answer: str | None
    is_correct: bool
    # Length of the sample in tokens, copied from SampleRecord so the simulator can count cost.
    num_tokens: int = 0


@dataclass
class PolicyDecision(_JsonRecord):
    question_id: str
    k: int
    rounds: int


@dataclass
class QuestionTiming(_JsonRecord):
    """Question-level latency components (design 7.4). Percentiles are computed over
    `total_seconds`, never by adding component percentiles."""

    question_id: str
    method: str
    components: dict[str, Any]
    total_seconds: float
    measured_end_to_end: bool = False


@dataclass
class SimulationResult(_JsonRecord):
    method: str
    per_question: dict[str, dict[str, Any]]
    config: dict[str, Any] = field(default_factory=dict)
