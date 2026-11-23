"""Hugging Face model and tokenizer loading with provenance tracking."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field
from typing import Any

import torch
import transformers

from ..config import ModelConfig
from .device import dtype_name, resolve_device, resolve_dtype
from .registry import ModelSpec, check_spec_matches_config, get_model_spec
from .tiny import build_tiny_model


@dataclass
class LoadedModel:
    model: Any
    tokenizer: Any
    spec: ModelSpec
    device: torch.device
    dtype: torch.dtype
    provenance: dict[str, Any] = field(default_factory=dict)


def model_source(model_config: ModelConfig) -> str:
    """Path or Hub id that weights and tokenizer are loaded from."""
    if model_config.local_path:
        return model_config.local_path
    return model_config.hf_id or get_model_spec(model_config.key).hf_id


def _uses_in_memory_tiny(model_config: ModelConfig, spec: ModelSpec) -> bool:
    return spec.synthetic and not model_config.local_path


@functools.lru_cache(maxsize=4)
def _cached_tiny(key: str):
    return build_tiny_model(key)


def base_provenance(model_config: ModelConfig) -> dict[str, Any]:
    """Identity fields shared by every artifact produced with this model config."""
    spec = get_model_spec(model_config.key)
    return {
        "model_key": spec.key,
        "model_source": model_source(model_config),
        "model_revision": model_config.revision,
        "tokenizer_revision": model_config.tokenizer_revision or model_config.revision,
        "synthetic": spec.synthetic,
    }


def load_tokenizer(model_config: ModelConfig):
    spec = get_model_spec(model_config.key)
    if _uses_in_memory_tiny(model_config, spec):
        return _cached_tiny(spec.key)[1]
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_source(model_config),
        revision=model_config.tokenizer_revision or model_config.revision,
        trust_remote_code=model_config.trust_remote_code,
    )
    if tokenizer.pad_token_id is None:
        # Only used for batching; padded positions are always masked out.
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_hf_model(model_config: ModelConfig) -> LoadedModel:
    """Load an HF causal LM in eval mode on the configured device/dtype."""
    spec = get_model_spec(model_config.key)
    device = resolve_device(model_config.device)
    dtype = resolve_dtype(model_config.dtype, device)

    if _uses_in_memory_tiny(model_config, spec):
        model, tokenizer = _cached_tiny(spec.key)
        model = model.to(device=device, dtype=dtype)
    else:
        tokenizer = load_tokenizer(model_config)
        kwargs: dict[str, Any] = dict(
            revision=model_config.revision,
            dtype=dtype,
            trust_remote_code=model_config.trust_remote_code,
        )
        if model_config.device_map is not None:
            kwargs["device_map"] = model_config.device_map
        if model_config.attn_implementation is not None:
            kwargs["attn_implementation"] = model_config.attn_implementation
        model = transformers.AutoModelForCausalLM.from_pretrained(model_source(model_config), **kwargs)
        if model_config.device_map is None:
            model = model.to(device)
    model.eval()
    check_spec_matches_config(spec, model.config)

    provenance = base_provenance(model_config)
    provenance.update(
        {
            # Resolved Hub commit when available; None for local or synthetic models.
            "resolved_commit": getattr(model.config, "_commit_hash", None),
            "dtype": dtype_name(dtype),
            "device": str(device),
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
        }
    )
    return LoadedModel(model=model, tokenizer=tokenizer, spec=spec, device=device, dtype=dtype, provenance=provenance)


def input_device(loaded: LoadedModel) -> torch.device:
    """Device for input tensors (the embedding device when `device_map` shards the model)."""
    try:
        return loaded.model.get_input_embeddings().weight.device
    except AttributeError:
        return loaded.device
