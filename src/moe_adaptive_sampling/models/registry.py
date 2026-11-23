"""Canonical model entry points (design D8).

Real checkpoints match the proposal: OLMoE-1B-7B (primary) and Qwen1.5-MoE-A2.7B
(secondary). Tiny synthetic models share the same architecture classes so every code
path can be exercised on CPU without network access.

The expected architecture numbers are checked against the loaded HF config at load
time, so a wrong checkpoint fails loudly instead of silently changing `E`.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelSpec:
    key: str
    hf_id: str
    # HF `model_type`: "olmoe" or "qwen2_moe".
    architecture: str
    num_layers: int
    # Number of *routed* experts E; shared experts are not part of the distribution.
    num_experts: int
    top_k: int
    num_shared_experts: int = 0
    synthetic: bool = False
    notes: str = ""


_SPECS = [
    # --- Proposal models (GPU) ------------------------------------------------ #
    ModelSpec(
        key="olmoe-1b-7b",
        hf_id="allenai/OLMoE-1B-7B-0924-Instruct",
        architecture="olmoe",
        num_layers=16,
        num_experts=64,
        top_k=8,
        notes="Primary model (instruct). Single GPU.",
    ),
    ModelSpec(
        key="olmoe-1b-7b-base",
        hf_id="allenai/OLMoE-1B-7B-0924",
        architecture="olmoe",
        num_layers=16,
        num_experts=64,
        top_k=8,
        notes="Base checkpoint for few-shot CoT (open question 1).",
    ),
    ModelSpec(
        key="qwen1.5-moe-a2.7b",
        hf_id="Qwen/Qwen1.5-MoE-A2.7B-Chat",
        architecture="qwen2_moe",
        num_layers=24,
        num_experts=60,
        top_k=4,
        num_shared_experts=4,
        notes="Second model (chat). Shared experts are fused and gated by a sigmoid, outside the router.",
    ),
    ModelSpec(
        key="qwen1.5-moe-a2.7b-base",
        hf_id="Qwen/Qwen1.5-MoE-A2.7B",
        architecture="qwen2_moe",
        num_layers=24,
        num_experts=60,
        top_k=4,
        num_shared_experts=4,
        notes="Base checkpoint for few-shot CoT (open question 1).",
    ),
    # --- Tiny synthetic models (CPU tests) ------------------------------------ #
    # Bump the "-vN" suffix of hf_id whenever tiny.py changes the architecture or
    # weights: it is recorded as model_source, so artifacts from older tiny models
    # fail the provenance binding check instead of being reused under the same key.
    # This covers in-memory tiny models only: a materialized tiny model is identified by
    # its local_path, so regenerate saved checkpoints into a new version-specific directory.
    # v2: head_dim 64 (hidden 128, 2 heads) so vLLM can use FlashAttention.
    ModelSpec(
        key="tiny-olmoe",
        hf_id="synthetic/tiny-olmoe-v2",
        architecture="olmoe",
        num_layers=2,
        num_experts=8,
        top_k=2,
        synthetic=True,
        notes="Random weights, char-level tokenizer; built offline by models/tiny.py.",
    ),
    ModelSpec(
        key="tiny-qwen2-moe",
        hf_id="synthetic/tiny-qwen2-moe-v2",
        architecture="qwen2_moe",
        num_layers=3,
        num_experts=6,
        top_k=2,
        num_shared_experts=1,
        synthetic=True,
        notes="Layer 1 is dense (mlp_only_layers=[1]) to exercise MoE layer index mapping.",
    ),
]

MODEL_REGISTRY: dict[str, ModelSpec] = {s.key: s for s in _SPECS}


def get_model_spec(key: str) -> ModelSpec:
    try:
        return MODEL_REGISTRY[key]
    except KeyError:
        raise KeyError(f"unknown model key {key!r}; known: {sorted(MODEL_REGISTRY)}") from None


def list_models(include_synthetic: bool = True) -> list[str]:
    return [k for k, s in MODEL_REGISTRY.items() if include_synthetic or not s.synthetic]


def moe_layer_indices(hf_config) -> list[int]:
    """Decoder layer indices that contain a routed MoE block, in forward order."""
    model_type = getattr(hf_config, "model_type", None)
    n_layers = hf_config.num_hidden_layers
    if model_type == "olmoe":
        return list(range(n_layers))
    if model_type == "qwen2_moe":
        mlp_only = set(getattr(hf_config, "mlp_only_layers", None) or [])
        step = getattr(hf_config, "decoder_sparse_step", 1) or 1
        num_experts = getattr(hf_config, "num_experts", 0)
        return [i for i in range(n_layers) if i not in mlp_only and num_experts > 0 and (i + 1) % step == 0]
    raise NotImplementedError(f"MoE layer mapping not implemented for model_type={model_type!r}")


def num_routed_experts(hf_config) -> int:
    return int(hf_config.num_experts)


def router_top_k(hf_config) -> int:
    return int(hf_config.num_experts_per_tok)


def check_spec_matches_config(spec: ModelSpec, hf_config) -> None:
    """Fail loudly if the loaded checkpoint does not match the registry entry."""
    actual = {
        "architecture": getattr(hf_config, "model_type", None),
        "num_layers": hf_config.num_hidden_layers,
        "num_experts": num_routed_experts(hf_config),
        "top_k": router_top_k(hf_config),
    }
    expected = {k: getattr(spec, k) for k in actual}
    if actual != expected:
        raise ValueError(f"checkpoint for {spec.key!r} does not match registry: expected {expected}, got {actual}")
