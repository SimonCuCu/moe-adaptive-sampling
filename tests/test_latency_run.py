"""The two timing stages and the combiner on a tiny CPU model (no GPU needed; numbers are not meaningful)."""

from __future__ import annotations

import pytest

from moe_adaptive_sampling.config import (
    ExperimentConfig,
    ModelConfig,
    RouterExtractionConfig,
    SamplingBackendConfig,
    SamplingParams,
    TokenizeConfig,
)
from moe_adaptive_sampling.evaluation.latency import LATENCY_DIR, load_component_timings, method_latency
from moe_adaptive_sampling.evaluation.latency_measure import run_latency_stage
from moe_adaptive_sampling.inference import pipeline
from moe_adaptive_sampling.io import write_jsonl
from moe_adaptive_sampling.types import PolicyDecision

from conftest import PROMPTS


@pytest.fixture()
def cfg(tmp_path):
    return ExperimentConfig(
        run_dir=str(tmp_path / "run"),
        model=ModelConfig(key="tiny-olmoe", device="cpu", dtype="float32"),
        tokenize=TokenizeConfig(apply_chat_template=True),
        router=RouterExtractionConfig(batch_size=2, lm_stats=True, lm_stats_chunk_size=8, shard_size=2),
        sampling_backend=SamplingBackendConfig(backend="hf"),
        pool=SamplingParams(n=3, temperature=0.8, top_p=0.95, max_tokens=6, seed=5),
        greedy=SamplingParams(n=1, temperature=0.0, max_tokens=6),
        chunk_size=2,
    )


@pytest.fixture()
def tokenized_cfg(cfg, tmp_path):
    prompts_file = tmp_path / "prompts.jsonl"
    write_jsonl(prompts_file, PROMPTS)
    pipeline.run_tokenize(cfg, prompts_file)
    return cfg


def test_both_stages_then_combine(tokenized_cfg):
    cfg = tokenized_cfg
    router = run_latency_stage(cfg, "router", limit=3, warmup=1, repeats=2)
    sampling = run_latency_stage(cfg, "vllm", limit=3, warmup=1, repeats=1, batch_sizes=(1, 2))
    assert router.parent.name == sampling.parent.name == LATENCY_DIR
    assert router.with_suffix(".meta.json").exists() and sampling.with_suffix(".meta.json").exists()

    measured = load_component_timings(cfg.run_dir)
    assert set(measured) == {p.question_id for p in PROMPTS}
    for m in measured.values():
        assert m["router_prefill"] > 0 and m["scoring"] >= 0 and set(m["vllm"]) == {1, 2}

    decisions = {q: PolicyDecision(q, 2, 1) for q in measured}
    out = method_latency(decisions, measured, method="gate", uses_router=True)
    assert out["n_questions"] == len(PROMPTS)
    assert out["sequential"]["p50"] > out["ideal"]["p50"] > 0


def test_stage_refuses_to_overwrite_and_validates_stage(tokenized_cfg):
    run_latency_stage(tokenized_cfg, "router", limit=2, warmup=0, repeats=1)
    with pytest.raises(FileExistsError):
        run_latency_stage(tokenized_cfg, "router", limit=2, warmup=0, repeats=1)
    run_latency_stage(tokenized_cfg, "router", limit=2, warmup=0, repeats=1, overwrite=True)
    with pytest.raises(ValueError, match="stage"):
        run_latency_stage(tokenized_cfg, "both")


def test_vllm_stage_rejects_prefix_caching(tokenized_cfg):
    tokenized_cfg.sampling_backend.backend = "vllm"
    tokenized_cfg.sampling_backend.vllm.enable_prefix_caching = True
    with pytest.raises(ValueError, match="prefix caching"):
        run_latency_stage(tokenized_cfg, "vllm", limit=1)
