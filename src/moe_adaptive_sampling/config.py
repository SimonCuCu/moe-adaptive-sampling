"""Typed configuration objects and YAML loading.

Every config is a plain dataclass so it can be serialized into run manifests
(`dataclasses.asdict`) and reconstructed from YAML with strict key checking.
"""

from __future__ import annotations

import dataclasses
import types
import typing
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

DeviceName = Literal["auto", "cuda", "cpu", "mps"]
DTypeName = Literal["auto", "bfloat16", "float16", "float32"]


@dataclass
class ModelConfig:
    """Which checkpoint to load and where to put it.

    `key` is a registry key (see `models/registry.py`), e.g. `olmoe-1b-7b`,
    `qwen1.5-moe-a2.7b`, or a tiny synthetic model such as `tiny-olmoe`.
    """

    key: str
    # Overrides the registry HF id (e.g. to use a base instead of an instruct checkpoint).
    hf_id: str | None = None
    # Load weights/tokenizer from a local directory instead of the Hub
    # (also used for materialized tiny models served by vLLM).
    local_path: str | None = None
    # Pin to a commit SHA before M3 so artifacts are bound to immutable weights.
    revision: str | None = None
    tokenizer_revision: str | None = None
    device: DeviceName = "auto"
    dtype: DTypeName = "auto"
    # Passed to `from_pretrained(device_map=...)`; when set, `device` is only used
    # to place input tensors.
    device_map: str | dict[str, Any] | None = None
    attn_implementation: str | None = None
    trust_remote_code: bool = False


@dataclass
class TokenizeConfig:
    """How formatted prompt text becomes token ids (done once per run, design D2)."""

    apply_chat_template: bool = False
    # Only honored when `apply_chat_template` is False. Chat templates already
    # contain any BOS they need, so special tokens are never added on top of them.
    add_special_tokens: bool = False
    system_prompt: str | None = None


@dataclass
class RouterExtractionConfig:
    batch_size: int = 8
    # Word-prediction baseline statistics (design D6). Must be on for M3 runs.
    lm_stats: bool = False
    # Number of positions projected through the LM head at a time, so the full
    # [B, T, V] logits tensor is never materialized.
    lm_stats_chunk_size: int = 256
    storage_dtype: Literal["float16", "bfloat16", "float32"] = "float16"
    # Number of traces per safetensors shard.
    shard_size: int = 256


@dataclass
class SamplingParams:
    """Backend-agnostic sampling parameters for one generation request."""

    n: int = 1
    temperature: float = 0.0
    top_p: float = 1.0
    # <= 0 disables top-k filtering.
    top_k: int = 0
    max_tokens: int = 512
    # Base seed; the per-question seed is derived from it (see `keys.stable_seed`).
    seed: int | None = 0
    stop: list[str] = field(default_factory=list)
    # When set, backends report `cumulative_logprob` for each sample.
    logprobs: int | None = None

    @property
    def is_greedy(self) -> bool:
        return self.temperature == 0.0

    def validate(self) -> None:
        if self.n < 1:
            raise ValueError(f"n must be >= 1, got {self.n}")
        if self.temperature < 0:
            raise ValueError(f"temperature must be >= 0, got {self.temperature}")
        if self.is_greedy and self.n != 1:
            raise ValueError("greedy decoding (temperature=0) requires n=1")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {self.top_p}")
        if self.max_tokens < 1:
            raise ValueError(f"max_tokens must be >= 1, got {self.max_tokens}")


@dataclass
class VLLMConfig:
    tensor_parallel_size: int = 1
    # Kept below 1.0 so an HF model can be co-resident on the same GPU (design 7.4).
    gpu_memory_utilization: float = 0.6
    max_model_len: int | None = None
    # Disabled for the main latency numbers so repeated prompts get no free prefill.
    enable_prefix_caching: bool = False
    enforce_eager: bool = False
    seed: int = 0
    # Extra keyword arguments forwarded verbatim to `vllm.LLM(...)`.
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class SamplingBackendConfig:
    backend: Literal["vllm", "hf"] = "vllm"
    vllm: VLLMConfig = field(default_factory=VLLMConfig)


@dataclass
class ExperimentConfig:
    run_dir: str
    model: ModelConfig
    tokenize: TokenizeConfig = field(default_factory=TokenizeConfig)
    router: RouterExtractionConfig = field(default_factory=RouterExtractionConfig)
    sampling_backend: SamplingBackendConfig = field(default_factory=SamplingBackendConfig)
    pool: SamplingParams = field(
        default_factory=lambda: SamplingParams(n=20, temperature=0.7, top_p=0.95, max_tokens=512, seed=1234)
    )
    greedy: SamplingParams = field(default_factory=lambda: SamplingParams(n=1, temperature=0.0, max_tokens=512))
    # Number of prompts handed to a backend / extractor per write-out step.
    chunk_size: int = 64

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


# --------------------------------------------------------------------------- #
# Strict dict -> dataclass conversion
# --------------------------------------------------------------------------- #


def _is_dataclass_type(tp: Any) -> bool:
    return isinstance(tp, type) and dataclasses.is_dataclass(tp)


def _dataclass_in_union(tp: Any) -> type | None:
    origin = typing.get_origin(tp)
    if origin is typing.Union or origin is types.UnionType:
        for arg in typing.get_args(tp):
            if _is_dataclass_type(arg):
                return arg
    return None


def from_dict(cls: type, data: dict[str, Any]) -> Any:
    """Build dataclass `cls` from `data`, recursing into nested dataclasses.

    Unknown keys raise `ValueError` so typos in YAML configs fail loudly.
    """
    if not isinstance(data, dict):
        raise TypeError(f"expected a mapping for {cls.__name__}, got {type(data).__name__}")
    hints = typing.get_type_hints(cls)
    known = {f.name for f in dataclasses.fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown keys for {cls.__name__}: {sorted(unknown)}")
    kwargs = {}
    for name, value in data.items():
        tp = hints[name]
        nested = tp if _is_dataclass_type(tp) else _dataclass_in_union(tp)
        if nested is not None and isinstance(value, dict):
            value = from_dict(nested, value)
        kwargs[name] = value
    return cls(**kwargs)


def load_yaml(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: top-level YAML must be a mapping")
    return data


def load_experiment_config(path: str | Path, overrides: dict[str, Any] | None = None) -> ExperimentConfig:
    """Load an experiment config from YAML, applying shallow top-level overrides."""
    data = load_yaml(path)
    if overrides:
        data.update(overrides)
    cfg = from_dict(ExperimentConfig, data)
    cfg.pool.validate()
    cfg.greedy.validate()
    return cfg
