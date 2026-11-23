import torch
import torch.nn.functional as F

from moe_adaptive_sampling.config import ModelConfig, RouterExtractionConfig
from moe_adaptive_sampling.inference.router_extractor import HFRouterExtractor
from moe_adaptive_sampling.keys import make_sample_key
from moe_adaptive_sampling.models.registry import get_model_spec
from moe_adaptive_sampling.types import SampleRecord

EXPECTED_MOE_LAYERS = {"tiny-olmoe": [0, 1], "tiny-qwen2-moe": [0, 2]}


def _extractor(loaded, **kw):
    return HFRouterExtractor(ModelConfig(key=loaded.spec.key, device="cpu"), RouterExtractionConfig(**kw), loaded=loaded)


def test_shapes_layers_and_all_experts(loaded, tokenized):
    spec = get_model_spec(loaded.spec.key)
    traces = _extractor(loaded, batch_size=3).extract(tokenized)
    assert [t.trace_key for t in traces] == [f"{p.question_id}#prompt#-" for p in tokenized]
    for p, t in zip(tokenized, traces):
        t.validate()
        assert t.moe_layer_indices == EXPECTED_MOE_LAYERS[spec.key]
        assert t.num_experts == spec.num_experts and t.top_k == spec.top_k
        assert tuple(t.router_logits.shape) == (len(t.moe_layer_indices), len(p.prompt_token_ids), spec.num_experts)
        assert t.input_ids.tolist() == p.prompt_token_ids
        assert t.prompt_len == len(p.prompt_token_ids)
        assert torch.isfinite(t.router_logits).all()
        probs = t.router_logits.softmax(-1)
        assert torch.allclose(probs.sum(-1), torch.ones(probs.shape[:-1]), atol=1e-5)


def test_padding_invariance(loaded, tokenized):
    ex = _extractor(loaded, batch_size=3)
    batched = ex.extract(tokenized)
    singles = [ex.extract([p])[0] for p in tokenized]
    for b, s in zip(batched, singles):
        assert torch.allclose(b.router_logits, s.router_logits, atol=1e-4)  # float32 noise from different batch shapes


def test_matches_reference_causal_lm_router_logits(loaded, tokenized):
    trace = _extractor(loaded).extract(tokenized[:1])[0]
    ids = torch.tensor([tokenized[0].prompt_token_ids])
    with torch.inference_mode():
        ref = loaded.model(input_ids=ids, output_router_logits=True).router_logits
    ref = torch.stack([r.float() for r in ref])  # (L, T, E) for batch size 1
    assert torch.allclose(trace.router_logits, ref, atol=1e-5)


def test_lm_stats_match_full_logits_reference(loaded, tokenized):
    # Small chunk size exercises the chunk boundaries; batch includes padded rows.
    traces = _extractor(loaded, batch_size=3, lm_stats=True, lm_stats_chunk_size=4).extract(tokenized)
    for p, t in zip(tokenized, traces):
        ids = torch.tensor([p.prompt_token_ids])
        with torch.inference_mode():
            logp = F.log_softmax(loaded.model(input_ids=ids).logits[0].float(), dim=-1)
        n = len(p.prompt_token_ids)
        ref_lp = logp[torch.arange(n - 1), ids[0, 1:]]  # position t predicts token t+1
        ref_ent = -(logp.exp() * logp).sum(-1)
        assert t.lm_token_logprobs.shape == (n - 1,) and t.lm_entropy.shape == (n,)
        assert torch.allclose(t.lm_token_logprobs, ref_lp, atol=1e-4)
        assert torch.allclose(t.lm_entropy, ref_ent, atol=1e-4)


def test_lm_stats_off_by_default(loaded, tokenized):
    t = _extractor(loaded).extract(tokenized[:1])[0]
    assert t.lm_token_logprobs is None and t.lm_entropy is None


def test_prompt_response_trace_uses_exact_ids_and_boundary(loaded, tokenized):
    ex = _extractor(loaded, batch_size=2, lm_stats=True)
    p = tokenized[0]
    responses = [
        SampleRecord(make_sample_key(p.question_id, "pool", 0), p.prompt_ids_sha1, "x", [20, 21, 22], 3, "length"),
        SampleRecord(make_sample_key(p.question_id, "greedy", 0), p.prompt_ids_sha1, "y", [30], 1, "length"),
    ]
    prompt_trace = ex.extract([p])[0]
    resp_traces = ex.extract(tokenized, responses=responses)
    assert len({t.trace_key for t in resp_traces}) == 2
    for r, t in zip(responses, resp_traces):
        t.validate()
        assert t.kind == "prompt_response"
        assert t.trace_key.endswith(r.sample_key)
        assert t.input_ids.tolist() == p.prompt_token_ids + r.token_ids
        assert t.prompt_len == len(p.prompt_token_ids)
        # Causal attention: the prompt prefix is unchanged by appending a response.
        assert torch.allclose(t.router_logits[:, : t.prompt_len], prompt_trace.router_logits, atol=1e-4)
        assert torch.allclose(t.lm_entropy[: t.prompt_len], prompt_trace.lm_entropy, atol=1e-4)


def test_response_from_other_prompt_is_rejected(loaded, tokenized):
    import pytest

    p = tokenized[0]
    bad = SampleRecord(make_sample_key(p.question_id, "pool", 0), "0" * 40, "x", [20], 1, "length")
    with pytest.raises(ValueError, match="different prompt"):
        _extractor(loaded).extract(tokenized, responses=[bad])
