import dataclasses

import pytest

from moe_adaptive_sampling.config import ModelConfig, SamplingParams
from moe_adaptive_sampling.inference.sampling.hf_backend import HFSamplingBackend

POOL = SamplingParams(n=3, temperature=0.9, top_p=0.95, max_tokens=8, seed=7)
GREEDY = SamplingParams(n=1, temperature=0.0, max_tokens=8)


@pytest.fixture()
def backend(loaded):
    return HFSamplingBackend(ModelConfig(key=loaded.spec.key, device="cpu"), loaded=loaded)


def test_pool_shape_keys_and_prompt_binding(backend, tokenized):
    results = backend.generate(tokenized, POOL, source="pool")
    assert [r.question_id for r in results] == [p.question_id for p in tokenized]
    for p, r in zip(tokenized, results):
        assert r.prompt_ids_sha1 == p.prompt_ids_sha1 and r.source == "pool"
        assert [s.sample_key for s in r.samples] == [f"{p.question_id}#pool#{i}" for i in range(3)]
        for s in r.samples:
            assert s.prompt_ids_sha1 == p.prompt_ids_sha1
            assert 1 <= s.num_tokens == len(s.token_ids) <= POOL.max_tokens
            assert s.finish_reason in ("stop", "length")
        assert r.provenance["model_key"] == backend.loaded.spec.key
        assert r.sampling_params["request_seed"] is not None


def test_seed_reproducible_and_batch_independent(backend, tokenized):
    a = backend.generate(tokenized, POOL, source="pool")
    b = backend.generate(tokenized[1:], POOL, source="pool")
    assert [s.token_ids for s in a[1].samples] == [s.token_ids for s in b[0].samples]
    c = backend.generate(tokenized, dataclasses.replace(POOL, seed=8), source="pool")
    assert any(x.token_ids != y.token_ids for r1, r2 in zip(a, c) for x, y in zip(r1.samples, r2.samples))


def test_greedy_deterministic_and_keyed_separately(backend, tokenized):
    g1 = backend.generate(tokenized, GREEDY, source="greedy")
    g2 = backend.generate(tokenized, GREEDY, source="greedy")
    assert [r.samples[0].token_ids for r in g1] == [r.samples[0].token_ids for r in g2]
    pool = backend.generate(tokenized[:1], POOL, source="pool")
    assert g1[0].samples[0].sample_key != pool[0].samples[0].sample_key


def test_cumulative_logprob_when_requested(backend, tokenized):
    r = backend.generate(tokenized[:1], dataclasses.replace(POOL, logprobs=0), source="pool")[0]
    assert all(s.cumulative_logprob is not None and s.cumulative_logprob <= 0 for s in r.samples)
    r = backend.generate(tokenized[:1], POOL, source="pool")[0]
    assert all(s.cumulative_logprob is None for s in r.samples)


def test_invalid_params(backend, tokenized):
    with pytest.raises(ValueError, match="n=1"):
        backend.generate(tokenized, SamplingParams(n=2, temperature=0.0), source="greedy")
    with pytest.raises(ValueError, match="temperature"):
        backend.generate(tokenized, POOL, source="greedy")
    with pytest.raises(ValueError, match="temperature"):
        backend.generate(tokenized, GREEDY, source="pool")
