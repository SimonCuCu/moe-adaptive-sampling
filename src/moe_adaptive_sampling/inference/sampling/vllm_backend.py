"""vLLM sampling backend for GPU pool generation and latency measurement.

`vllm` is imported lazily, so this module can be imported (and tested with a fake
engine) on machines without vLLM or CUDA. Prompts are passed as token ids
(`{"prompt_token_ids": [...]}`, i.e. vLLM's `TokensPrompt`), so vLLM never re-tokenizes
and never loads an HF model on our side.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Sequence
from typing import Any

from ...config import ModelConfig, SamplingParams, VLLMConfig
from ...models.loading import base_provenance, model_source
from ...models.registry import get_model_spec
from ...keys import make_sample_key
from ...types import GenerationResult, SampleRecord, TokenizedPrompt
from .base import SamplingBackend, check_source, request_seed


def vllm_available() -> bool:
    try:
        import vllm  # noqa: F401
    except ImportError:
        return False
    return True


# `vllm.LLM` arguments derived from ModelConfig / VLLMConfig. `VLLMConfig.extra` must not
# set them: provenance is recorded from the configs, so an override would make the
# manifest describe a different model, tokenizer or cache policy than the one served.
MANAGED_ENGINE_KWARGS = frozenset(
    {
        "model",
        "tokenizer",
        "revision",
        "tokenizer_revision",
        "dtype",
        "tensor_parallel_size",
        "gpu_memory_utilization",
        "enable_prefix_caching",
        "enforce_eager",
        "seed",
        "trust_remote_code",
        "max_model_len",
    }
)


def vllm_engine_kwargs(model_config: ModelConfig, cfg: VLLMConfig) -> dict[str, Any]:
    """Keyword arguments for `vllm.LLM(...)`; rejects `extra` keys that collide with managed ones."""
    collisions = sorted(MANAGED_ENGINE_KWARGS & set(cfg.extra))
    if collisions:
        raise ValueError(
            f"VLLMConfig.extra must not set managed engine arguments {collisions}; "
            "set them through ModelConfig / VLLMConfig fields instead"
        )
    spec = get_model_spec(model_config.key)
    if spec.synthetic and not model_config.local_path:
        raise ValueError(
            f"{spec.key} is synthetic; materialize it with models.tiny.materialize_tiny_model() "
            "and set model.local_path to serve it with vLLM"
        )
    kwargs: dict[str, Any] = dict(
        model=model_source(model_config),
        tokenizer=model_source(model_config),
        revision=model_config.revision,
        tokenizer_revision=model_config.tokenizer_revision or model_config.revision,
        dtype="auto" if model_config.dtype == "auto" else model_config.dtype,
        tensor_parallel_size=cfg.tensor_parallel_size,
        gpu_memory_utilization=cfg.gpu_memory_utilization,
        enable_prefix_caching=cfg.enable_prefix_caching,
        enforce_eager=cfg.enforce_eager,
        seed=cfg.seed,
        trust_remote_code=model_config.trust_remote_code,
    )
    if cfg.max_model_len is not None:
        kwargs["max_model_len"] = cfg.max_model_len
    kwargs.update(cfg.extra)
    return kwargs


def build_vllm_engine(model_config: ModelConfig, cfg: VLLMConfig):
    """Construct `vllm.LLM` with the GPU settings from the config."""
    kwargs = vllm_engine_kwargs(model_config, cfg)
    try:
        from vllm import LLM
    except ImportError as e:
        raise ImportError("vLLM is not installed; install with `pip install -e .[gpu]` on a CUDA machine") from e
    _default_to_spawn()
    return LLM(**kwargs)


def _default_to_spawn() -> None:
    """Make vLLM start its engine-core process with `spawn` unless the user chose a method.

    vLLM forks by default, and a forked child cannot use CUDA once the parent has
    touched the driver: HF router extraction in the same process, or even
    `torch.cuda.is_available()` (which calls cuInit without marking torch as
    initialized). Entry points must therefore be guarded by `if __name__ == "__main__"`.
    """
    import os

    os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def _default_sampling_params_cls():
    from vllm import SamplingParams as VSamplingParams

    return VSamplingParams


class VLLMSamplingBackend(SamplingBackend):
    name = "vllm"

    def __init__(
        self,
        model_config: ModelConfig,
        cfg: VLLMConfig | None = None,
        engine: Any | None = None,
        sampling_params_cls: Callable[..., Any] | None = None,
    ) -> None:
        """`engine` / `sampling_params_cls` can be injected (e.g. fakes in CPU tests)."""
        self.model_config = model_config
        self.cfg = cfg or VLLMConfig()
        self.engine = engine if engine is not None else build_vllm_engine(model_config, self.cfg)
        self._sp_cls = sampling_params_cls or _default_sampling_params_cls()

    @property
    def provenance(self) -> dict[str, Any]:
        prov = base_provenance(self.model_config)
        try:
            import vllm

            prov["vllm_version"] = vllm.__version__
        except ImportError:
            prov["vllm_version"] = None
        prov.update(
            backend=self.name,
            dtype=self.model_config.dtype,
            enable_prefix_caching=self.cfg.enable_prefix_caching,
            tensor_parallel_size=self.cfg.tensor_parallel_size,
        )
        return prov

    def _to_vllm_params(self, params: SamplingParams, seed: int | None):
        kwargs: dict[str, Any] = dict(
            n=params.n,
            temperature=params.temperature,
            top_p=params.top_p,
            # -1 disables top-k in every vLLM version.
            top_k=params.top_k if params.top_k > 0 else -1,
            max_tokens=params.max_tokens,
            seed=seed,
        )
        if params.stop:
            kwargs["stop"] = list(params.stop)
        if params.logprobs is not None:
            kwargs["logprobs"] = params.logprobs
        return self._sp_cls(**kwargs)

    def generate(
        self,
        prompts: Sequence[TokenizedPrompt],
        params: SamplingParams,
        source: str,
    ) -> list[GenerationResult]:
        params.validate()
        check_source(params, source)
        for p in prompts:
            p.verify()
        seeds = [request_seed(params, p.question_id) for p in prompts]
        requests = [{"prompt_token_ids": list(p.prompt_token_ids)} for p in prompts]
        sp_list = [self._to_vllm_params(params, s) for s in seeds]

        t0 = time.perf_counter()
        outputs = self.engine.generate(requests, sp_list, use_tqdm=False)
        wall = time.perf_counter() - t0
        if len(outputs) != len(prompts):
            raise RuntimeError(f"vLLM returned {len(outputs)} outputs for {len(prompts)} prompts")

        results = []
        for p, seed, out in zip(prompts, seeds, outputs):
            got_ids = list(getattr(out, "prompt_token_ids", None) or [])
            if got_ids != list(p.prompt_token_ids):
                raise RuntimeError(f"{p.question_id}: vLLM prompt ids differ from the tokenized prompt")
            completions = sorted(out.outputs, key=lambda c: c.index)
            if len(completions) != params.n:
                raise RuntimeError(f"{p.question_id}: expected {params.n} completions, got {len(completions)}")
            samples = [
                SampleRecord(
                    sample_key=make_sample_key(p.question_id, source, i),  # type: ignore[arg-type]
                    prompt_ids_sha1=p.prompt_ids_sha1,
                    text=c.text,
                    token_ids=[int(t) for t in c.token_ids],
                    num_tokens=len(c.token_ids),
                    finish_reason=c.finish_reason,
                    cumulative_logprob=(None if c.cumulative_logprob is None else float(c.cumulative_logprob)),
                )
                for i, c in enumerate(completions)
            ]
            results.append(
                GenerationResult(
                    question_id=p.question_id,
                    source=source,
                    prompt_ids_sha1=p.prompt_ids_sha1,
                    samples=samples,
                    sampling_params=self.params_dict(params, seed),
                    # One engine call for the whole batch; question-level latency is
                    # measured separately with batch_size=1 (design 7.4).
                    timing={"wall_seconds": wall, "batch_size": len(prompts), "backend": self.name},
                    provenance=self.provenance,
                )
            )
        return results

    def close(self) -> None:
        self.engine = None
