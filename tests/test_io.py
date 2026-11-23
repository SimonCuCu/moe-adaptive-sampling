import pytest
import torch

from moe_adaptive_sampling.io import (
    TraceShardWriter,
    iter_traces,
    load_trace,
    load_trace_index,
    read_jsonl,
    write_jsonl,
    write_manifest,
)
from moe_adaptive_sampling.keys import ids_sha1, make_sample_key, make_trace_key
from moe_adaptive_sampling.types import GenerationResult, RouterTrace, SampleRecord


def _trace(qid: str, prompt_ids: list[int], response_ids: list[int] | None = None, L=2, E=4, lm=True) -> RouterTrace:
    ids = prompt_ids + (response_ids or [])
    T = len(ids)
    key = (
        make_trace_key(qid, "prompt")
        if response_ids is None
        else make_trace_key(qid, "prompt_response", make_sample_key(qid, "pool", 0))
    )
    return RouterTrace(
        trace_key=key,
        model_key="tiny-olmoe",
        prompt_ids_sha1=ids_sha1(prompt_ids),
        input_ids=torch.tensor(ids),
        prompt_len=len(prompt_ids),
        moe_layer_indices=list(range(L)),
        router_logits=torch.randn(L, T, E),
        num_experts=E,
        top_k=2,
        lm_token_logprobs=-torch.rand(T - 1) if lm else None,
        lm_entropy=torch.rand(T) if lm else None,
        timing={"prefill_seconds": 0.1, "batch_size": 1},
        provenance={"model_key": "tiny-olmoe"},
    )


def test_ragged_round_trip_mixed_lengths_and_kinds(tmp_path):
    a_prompt = _trace("toy/test/0", [1, 2, 3])
    a_resp = _trace("toy/test/0", [1, 2, 3], [7, 8, 9, 10])
    b_prompt = _trace("toy/test/1", [4, 5], lm=False)
    with TraceShardWriter(tmp_path, shard_size=2, storage_dtype="float32") as w:
        for t in (a_prompt, a_resp, b_prompt):
            w.add(t)
    assert sorted(p.name for p in tmp_path.glob("shard_*")) == ["shard_00000.safetensors", "shard_00001.safetensors"]
    index = load_trace_index(tmp_path)
    assert len(index) == 3
    for orig in (a_prompt, a_resp, b_prompt):
        got = load_trace(tmp_path, orig.trace_key, index)
        assert got.trace_key == orig.trace_key
        assert torch.equal(got.input_ids, orig.input_ids)
        assert got.prompt_len == orig.prompt_len
        assert torch.equal(got.router_logits, orig.router_logits)
        if orig.lm_entropy is None:
            assert got.lm_entropy is None and got.lm_token_logprobs is None
        else:
            assert torch.equal(got.lm_entropy, orig.lm_entropy)
            assert torch.equal(got.lm_token_logprobs, orig.lm_token_logprobs)
    assert {t.trace_key for t in iter_traces(tmp_path)} == set(index)
    assert a_prompt.trace_key != a_resp.trace_key


def test_float16_storage(tmp_path):
    t = _trace("toy/test/0", [1, 2, 3])
    with TraceShardWriter(tmp_path, storage_dtype="float16") as w:
        w.add(t)
    got = load_trace(tmp_path, t.trace_key)
    assert got.router_logits.dtype == torch.float16
    assert torch.allclose(got.router_logits.float(), t.router_logits, atol=1e-2)


def test_duplicate_trace_key_rejected(tmp_path):
    t = _trace("toy/test/0", [1, 2, 3])
    w = TraceShardWriter(tmp_path)
    w.add(t)
    with pytest.raises(ValueError, match="duplicate"):
        w.add(t)


def test_existing_traces_are_not_overwritten(tmp_path):
    with TraceShardWriter(tmp_path) as w:
        w.add(_trace("toy/test/0", [1, 2]))
    with pytest.raises(FileExistsError):
        TraceShardWriter(tmp_path)
    with TraceShardWriter(tmp_path, overwrite=True) as w:
        w.add(_trace("toy/test/1", [1, 2]))
    assert list(load_trace_index(tmp_path)) == ["toy/test/1#prompt#-"]


def test_invalid_trace_rejected_on_write(tmp_path):
    t = _trace("toy/test/0", [1, 2, 3])
    t.prompt_ids_sha1 = ids_sha1([9, 9, 9])
    with pytest.raises(ValueError, match="prompt_ids_sha1"):
        TraceShardWriter(tmp_path).add(t)


def test_generation_result_jsonl_round_trip(tmp_path):
    qid = "toy/test/0"
    sha = ids_sha1([1, 2])
    pool = GenerationResult(
        qid, "pool", sha, [SampleRecord(make_sample_key(qid, "pool", 0), sha, "a", [5, 2], 2, "stop")], {}, {}
    )
    greedy = GenerationResult(
        qid, "greedy", sha, [SampleRecord(make_sample_key(qid, "greedy", 0), sha, "b", [6], 1, "length")], {}, {}
    )
    write_jsonl(tmp_path / "s.jsonl", [pool, greedy])
    back = read_jsonl(tmp_path / "s.jsonl", GenerationResult)
    assert back == [pool, greedy]
    assert back[0].sample(0).sample_key != back[1].sample(0).sample_key


def test_manifest_is_immutable(tmp_path):
    write_manifest(tmp_path / "m.json", {"a": 1})
    with pytest.raises(FileExistsError):
        write_manifest(tmp_path / "m.json", {"a": 2})
    write_manifest(tmp_path / "m.json", {"a": 2}, overwrite=True)
