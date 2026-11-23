"""vLLM backend: argument/result mapping against a fake engine (CPU)."""

from __future__ import annotations

from dataclasses import dataclass

import pytest
import torch

from moe_adaptive_sampling.config import ModelConfig, SamplingParams, VLLMConfig
from moe_adaptive_sampling.inference.sampling.base import request_seed
from moe_adaptive_sampling.inference.sampling.vllm_backend import VLLMSamplingBackend


class FakeSamplingParams:
    def __init__(self, **kwargs):
        self.kwargs = kwargs


@dataclass
class FakeCompletion:
    index: int
    text: str
    token_ids: list[int]
    finish_reason: str
    cumulative_logprob: float | None = None


@dataclass
class FakeRequestOutput:
    prompt_token_ids: list[int]
    outputs: list[FakeCompletion]


class FakeEngine:
    def __init__(self, corrupt_prompt: bool = False):
        self.calls = []
        self.corrupt_prompt = corrupt_prompt

    def generate(self, requests, sampling_params, use_tqdm=False):
        self.calls.append((requests, sampling_params))
        outs = []
        for req, sp in zip(requests, sampling_params):
            n = sp.kwargs["n"]
            # Completions deliberately returned in reverse index order.
            comps = [FakeCompletion(i, f"s{i}", [100 + i, 2], "stop", -1.5 * i) for i in reversed(range(n))]
            ids = list(req["prompt_token_ids"]) + ([0] if self.corrupt_prompt else [])
            outs.append(FakeRequestOutput(ids, comps))
        return outs


def _backend(engine):
    return VLLMSamplingBackend(
        ModelConfig(key="olmoe-1b-7b"), VLLMConfig(), engine=engine, sampling_params_cls=FakeSamplingParams
    )


def test_requests_use_exact_token_ids_and_per_question_params(olmoe_tokenized):
    engine = FakeEngine()
    params = SamplingParams(n=4, temperature=0.7, top_p=0.95, top_k=0, max_tokens=32, seed=11, stop=["\n\n"])
    results = _backend(engine).generate(olmoe_tokenized, params, source="pool")

    (requests, sps), = engine.calls
    assert [r["prompt_token_ids"] for r in requests] == [p.prompt_token_ids for p in olmoe_tokenized]
    for p, sp in zip(olmoe_tokenized, sps):
        assert sp.kwargs == dict(
            n=4, temperature=0.7, top_p=0.95, top_k=-1, max_tokens=32,
            seed=request_seed(params, p.question_id), stop=["\n\n"],
        )
    for p, r in zip(olmoe_tokenized, results):
        assert r.prompt_ids_sha1 == p.prompt_ids_sha1
        assert [s.sample_key for s in r.samples] == [f"{p.question_id}#pool#{i}" for i in range(4)]
        assert [s.token_ids for s in r.samples] == [[100 + i, 2] for i in range(4)]
        assert [s.text for s in r.samples] == [f"s{i}" for i in range(4)]
        assert r.samples[3].cumulative_logprob == -4.5 and r.samples[0].num_tokens == 2
        assert r.timing["backend"] == "vllm" and r.provenance["model_key"] == "olmoe-1b-7b"
        assert r.provenance["model_source"] == "allenai/OLMoE-1B-7B-0924-Instruct"


def test_greedy_mapping(olmoe_tokenized):
    engine = FakeEngine()
    results = _backend(engine).generate(olmoe_tokenized[:1], SamplingParams(n=1, temperature=0.0, top_k=5, logprobs=1), "greedy")
    sp = engine.calls[0][1][0]
    assert sp.kwargs["temperature"] == 0.0 and sp.kwargs["n"] == 1 and sp.kwargs["top_k"] == 5
    assert sp.kwargs["logprobs"] == 1 and sp.kwargs["seed"] == request_seed(SamplingParams(), "toy/test/0")
    assert results[0].samples[0].sample_key == "toy/test/0#greedy#0"


def test_prompt_id_mismatch_is_detected(olmoe_tokenized):
    with pytest.raises(RuntimeError, match="prompt ids differ"):
        _backend(FakeEngine(corrupt_prompt=True)).generate(olmoe_tokenized, SamplingParams(n=2, temperature=1.0), "pool")


def test_synthetic_model_needs_local_path_for_vllm():
    from moe_adaptive_sampling.inference.sampling.vllm_backend import build_vllm_engine

    # Config validation runs before vLLM is imported, with or without vLLM installed.
    with pytest.raises(ValueError, match="local_path"):
        build_vllm_engine(ModelConfig(key="tiny-olmoe"), VLLMConfig())


@pytest.mark.parametrize(
    "extra",
    [{"revision": "B"}, {"model": "other/model"}, {"tokenizer_revision": "B"},
     {"enable_prefix_caching": True}, {"max_model_len": 8192}],
)
def test_extra_cannot_override_managed_engine_kwargs(extra):
    from moe_adaptive_sampling.inference.sampling.vllm_backend import build_vllm_engine

    with pytest.raises(ValueError, match="managed engine arguments"):
        build_vllm_engine(ModelConfig(key="olmoe-1b-7b", revision="A"), VLLMConfig(extra=extra))


def test_unrelated_extra_is_passed_and_managed_fields_come_from_config(monkeypatch):
    import sys
    import types

    from moe_adaptive_sampling.inference.sampling.vllm_backend import build_vllm_engine

    captured = {}

    class FakeLLM:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=FakeLLM))
    # setenv + delenv makes monkeypatch restore the original environment afterwards.
    monkeypatch.setenv("VLLM_WORKER_MULTIPROC_METHOD", "unset")
    monkeypatch.delenv("VLLM_WORKER_MULTIPROC_METHOD")
    build_vllm_engine(
        ModelConfig(key="olmoe-1b-7b", revision="A", tokenizer_revision="T"),
        VLLMConfig(max_model_len=4096, extra={"swap_space": 8}),
    )
    assert captured["swap_space"] == 8
    assert captured["revision"] == "A" and captured["tokenizer_revision"] == "T"
    assert captured["model"] == captured["tokenizer"] == "allenai/OLMoE-1B-7B-0924-Instruct"
    assert captured["max_model_len"] == 4096 and captured["enable_prefix_caching"] is False
    import os

    assert os.environ["VLLM_WORKER_MULTIPROC_METHOD"] == "spawn"


# The real-engine GPU smoke tests live in tests/test_gpu.py.
