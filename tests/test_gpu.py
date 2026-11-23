"""GPU tests (marker `gpu`): real vLLM engine and HF on CUDA, using tiny models.

Skipped unless CUDA and vLLM are available. Run with `pytest -m gpu`.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch

from moe_adaptive_sampling.config import (
    ExperimentConfig,
    ModelConfig,
    RouterExtractionConfig,
    SamplingBackendConfig,
    SamplingParams,
    TokenizeConfig,
    VLLMConfig,
)
from moe_adaptive_sampling.inference import pipeline
from moe_adaptive_sampling.inference.router_extractor import HFRouterExtractor
from moe_adaptive_sampling.inference.sampling.vllm_backend import VLLMSamplingBackend, vllm_available
from moe_adaptive_sampling.inference.tokenize import tokenize_prompts
from moe_adaptive_sampling.io import iter_traces, read_jsonl, write_jsonl
from moe_adaptive_sampling.keys import ids_sha1
from moe_adaptive_sampling.models.loading import load_hf_model
from moe_adaptive_sampling.models.tiny import build_char_tokenizer, materialize_tiny_model
from moe_adaptive_sampling.types import GenerationResult

from conftest import PROMPTS, TINY_KEYS

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(not (torch.cuda.is_available() and vllm_available()), reason="needs CUDA and vLLM"),
]

# Small share per engine; engines from earlier tests may still hold memory.
VLLM_CFG = VLLMConfig(gpu_memory_utilization=0.15, max_model_len=512, enforce_eager=True)


@pytest.fixture(scope="module", params=TINY_KEYS)
def tiny_dir(request, tmp_path_factory):
    key = request.param
    return key, materialize_tiny_model(key, tmp_path_factory.mktemp(key))


@pytest.fixture(scope="module")
def vllm_backend(tiny_dir):
    key, path = tiny_dir
    backend = VLLMSamplingBackend(ModelConfig(key=key, local_path=str(path), dtype="float16"), VLLM_CFG)
    yield backend
    backend.close()


def _prompts():
    return tokenize_prompts(PROMPTS, build_char_tokenizer(), TokenizeConfig())


def test_vllm_pool_and_greedy(vllm_backend):
    prompts = _prompts()
    pool_params = SamplingParams(n=3, temperature=0.8, max_tokens=8, seed=1)
    pool = vllm_backend.generate(prompts, pool_params, "pool")
    for p, r in zip(prompts, pool):
        assert r.prompt_ids_sha1 == p.prompt_ids_sha1 == ids_sha1(p.prompt_token_ids)
        assert [s.sample_key for s in r.samples] == [f"{p.question_id}#pool#{i}" for i in range(3)]
        assert all(1 <= s.num_tokens == len(s.token_ids) <= 8 for s in r.samples)
    # Per-question seeds: same output regardless of batch composition.
    again = vllm_backend.generate(prompts[1:], pool_params, "pool")
    assert [s.token_ids for s in again[0].samples] == [s.token_ids for s in pool[1].samples]

    greedy_params = SamplingParams(n=1, temperature=0.0, max_tokens=8)
    g1 = vllm_backend.generate(prompts, greedy_params, "greedy")
    g2 = vllm_backend.generate(prompts, greedy_params, "greedy")
    assert [r.samples[0].token_ids for r in g1] == [r.samples[0].token_ids for r in g2]
    assert g1[0].samples[0].sample_key == f"{prompts[0].question_id}#greedy#0"


@pytest.mark.parametrize("key", TINY_KEYS)
def test_hf_router_extraction_on_cuda_matches_cpu(key):
    prompts = _prompts()
    cfg = RouterExtractionConfig(batch_size=3, lm_stats=True, lm_stats_chunk_size=4)
    gpu = HFRouterExtractor(ModelConfig(key=key, device="cuda", dtype="float32"), cfg)
    assert gpu.loaded.device.type == "cuda"
    gpu_traces = gpu.extract(prompts)
    # Copy the cached tiny model back to CPU for the reference.
    cpu_loaded = load_hf_model(ModelConfig(key=key, device="cpu", dtype="float32"))
    cpu_traces = HFRouterExtractor(ModelConfig(key=key, device="cpu"), cfg, loaded=cpu_loaded).extract(prompts)
    for g, c in zip(gpu_traces, cpu_traces):
        assert g.timing["device"].startswith("cuda")
        assert torch.allclose(g.router_logits, c.router_logits, atol=1e-3)
        assert torch.allclose(g.lm_entropy, c.lm_entropy, atol=1e-3)
        assert torch.allclose(g.lm_token_logprobs, c.lm_token_logprobs, atol=1e-3)


def test_pipeline_end_to_end_with_vllm(tmp_path, tiny_dir):
    key, path = tiny_dir
    cfg = ExperimentConfig(
        run_dir=str(tmp_path / "run"),
        model=ModelConfig(key=key, local_path=str(path), device="cuda", dtype="float16"),
        tokenize=TokenizeConfig(apply_chat_template=True),
        router=RouterExtractionConfig(batch_size=2, lm_stats=True, shard_size=2),
        sampling_backend=SamplingBackendConfig(backend="vllm", vllm=VLLM_CFG),
        pool=SamplingParams(n=4, temperature=0.8, top_p=0.95, max_tokens=8, seed=5),
        greedy=SamplingParams(n=1, temperature=0.0, max_tokens=8),
        chunk_size=2,
    )
    prompts_file = tmp_path / "prompts.jsonl"
    write_jsonl(prompts_file, PROMPTS)
    pipeline.run_tokenize(cfg, prompts_file)
    trace_dir = pipeline.run_router_extraction(cfg)
    backend = VLLMSamplingBackend(cfg.model, cfg.sampling_backend.vllm)
    pool_path = pipeline.run_sampling(cfg, "pool", backend=backend)
    pipeline.run_sampling(cfg, "greedy", backend=backend)
    backend.close()
    resp_dir = pipeline.run_router_extraction(cfg, responses_path=pool_path)

    pipeline.verify_trace_dir(trace_dir, cfg)
    pipeline.verify_trace_dir(resp_dir, cfg)
    pool = pipeline.load_generation_results(cfg, pool_path)
    tokenized = {p.question_id: p for p in pipeline.load_tokenized_prompts(cfg)}
    assert all(r.prompt_ids_sha1 == tokenized[r.question_id].prompt_ids_sha1 for r in pool)
    assert all(r.provenance["backend"] == "vllm" for r in pool)
    assert len(list(iter_traces(resp_dir))) == 4 * len(PROMPTS)
