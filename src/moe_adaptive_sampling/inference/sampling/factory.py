"""Backend selection from config."""

from __future__ import annotations

from ...config import ModelConfig, SamplingBackendConfig
from ...models.loading import LoadedModel
from .base import SamplingBackend


def build_sampling_backend(
    model_config: ModelConfig,
    cfg: SamplingBackendConfig,
    loaded: LoadedModel | None = None,
) -> SamplingBackend:
    """Build the configured backend. `loaded` lets the HF backend reuse a loaded model."""
    if cfg.backend == "vllm":
        from .vllm_backend import VLLMSamplingBackend

        return VLLMSamplingBackend(model_config, cfg.vllm)
    if cfg.backend == "hf":
        from .hf_backend import HFSamplingBackend

        return HFSamplingBackend(model_config, loaded=loaded)
    raise ValueError(f"unknown sampling backend {cfg.backend!r}")
