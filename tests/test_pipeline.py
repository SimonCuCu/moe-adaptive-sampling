"""End-to-end CPU pipeline: tokenize -> traces -> pool/greedy -> response traces."""

import dataclasses
import json

import pytest

from moe_adaptive_sampling.config import ExperimentConfig, ModelConfig, RouterExtractionConfig, SamplingBackendConfig, SamplingParams, TokenizeConfig
from moe_adaptive_sampling.inference import pipeline
from moe_adaptive_sampling.io import iter_traces, read_jsonl, write_jsonl
from moe_adaptive_sampling.types import GenerationResult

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
def prompts_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    write_jsonl(path, PROMPTS)
    return path


def test_end_to_end_ids_are_consistent(cfg, prompts_file):
    pipeline.run_tokenize(cfg, prompts_file)
    tokenized = {p.question_id: p for p in pipeline.load_tokenized_prompts(cfg)}
    trace_dir = pipeline.run_router_extraction(cfg)
    pool_path = pipeline.run_sampling(cfg, "pool")
    greedy_path = pipeline.run_sampling(cfg, "greedy")
    resp_dir = pipeline.run_router_extraction(cfg, responses_path=pool_path)

    traces = list(iter_traces(trace_dir))
    assert sorted(t.question_id for t in traces) == sorted(tokenized)
    for t in traces:
        assert t.input_ids.tolist() == tokenized[t.question_id].prompt_token_ids
        assert t.lm_entropy is not None and t.provenance["model_key"] == "tiny-olmoe"

    pool = read_jsonl(pool_path, GenerationResult)
    greedy = read_jsonl(greedy_path, GenerationResult)
    assert len(pool) == len(greedy) == len(PROMPTS)
    for r in pool + greedy:
        assert r.prompt_ids_sha1 == tokenized[r.question_id].prompt_ids_sha1
        assert r.provenance["model_source"] == "synthetic/tiny-olmoe-v2"
    assert all(len(r.samples) == 3 for r in pool) and all(len(r.samples) == 1 for r in greedy)

    resp = list(iter_traces(resp_dir))
    assert len(resp) == 3 * len(PROMPTS)
    assert len({t.trace_key for t in resp}) == len(resp)

    manifest = json.loads((pool_path.parent / "pool.manifest.json").read_text())
    assert manifest["backend_provenance"]["backend"] == "hf"
    assert manifest["config"]["pool"]["n"] == 3


def test_existing_artifacts_are_protected(cfg, prompts_file):
    pipeline.run_tokenize(cfg, prompts_file)
    with pytest.raises(FileExistsError):
        pipeline.run_tokenize(cfg, prompts_file)
    pipeline.run_tokenize(cfg, prompts_file, overwrite=True)


def test_model_mismatch_is_rejected(cfg, prompts_file):
    pipeline.run_tokenize(cfg, prompts_file)
    other = dataclasses.replace(cfg, model=ModelConfig(key="tiny-qwen2-moe", device="cpu"))
    with pytest.raises(ValueError, match="different model"):
        pipeline.load_tokenized_prompts(other)


def test_tampered_tokenized_prompts_are_rejected(cfg, prompts_file):
    out = pipeline.run_tokenize(cfg, prompts_file)
    out.write_text(out.read_text().replace("toy/test/0", "toy/test/9"))
    with pytest.raises(ValueError, match="modified"):
        pipeline.load_tokenized_prompts(cfg)


# --------------------------------------------------------------------------- #
# Provenance of response inputs (Codex M1 review)
# --------------------------------------------------------------------------- #


def _qwen_cfg(cfg, tmp_path):
    return dataclasses.replace(
        cfg, run_dir=str(tmp_path / "qwen_run"), model=ModelConfig(key="tiny-qwen2-moe", device="cpu", dtype="float32")
    )


def test_pool_from_another_model_is_rejected_before_writing(cfg, prompts_file, tmp_path):
    # Both tiny models share a tokenizer, so question ids and prompt hashes are identical.
    qwen = _qwen_cfg(cfg, tmp_path)
    pipeline.run_tokenize(cfg, prompts_file)
    pipeline.run_tokenize(qwen, prompts_file)
    assert [p.prompt_ids_sha1 for p in pipeline.load_tokenized_prompts(cfg)] == [
        p.prompt_ids_sha1 for p in pipeline.load_tokenized_prompts(qwen)
    ]
    qwen_pool = pipeline.run_sampling(qwen, "pool")
    with pytest.raises(ValueError, match="different model"):
        pipeline.run_router_extraction(cfg, responses_path=qwen_pool)
    assert not (pipeline.Path(cfg.run_dir) / pipeline.RESPONSE_TRACE_DIR).exists()


def test_tampered_pool_is_rejected(cfg, prompts_file):
    pipeline.run_tokenize(cfg, prompts_file)
    pool = pipeline.run_sampling(cfg, "pool")
    pool.write_text(pool.read_text().replace('"text": "', '"text": "X', 1))
    with pytest.raises(ValueError, match="modified"):
        pipeline.run_router_extraction(cfg, responses_path=pool)


def _rewrite_pool(pool, mutate):
    """Mutate records and re-sign the manifest, so only record-level checks can catch it."""
    rows = read_jsonl(pool)
    mutate(rows)
    write_jsonl(pool, rows)
    manifest_path = pool.with_name("pool.manifest.json")
    m = json.loads(manifest_path.read_text())
    m["output"]["sha1"] = pipeline.file_sha1(pool)
    manifest_path.write_text(json.dumps(m))


@pytest.mark.parametrize(
    "mutate, match",
    [
        (lambda rows: rows[0]["provenance"].update(model_key="tiny-qwen2-moe"), "different model"),
        (lambda rows: rows[0]["samples"][1].update(sample_key=rows[0]["samples"][0]["sample_key"]), "sample key"),
        (lambda rows: rows[0]["samples"][0].update(prompt_ids_sha1="0" * 40), "prompt hash"),
        (lambda rows: rows[1].update(question_id=rows[0]["question_id"]), "duplicate|prompt hash|sample key"),
    ],
)
def test_record_level_pool_checks(cfg, prompts_file, mutate, match):
    pipeline.run_tokenize(cfg, prompts_file)
    pool = pipeline.run_sampling(cfg, "pool")
    _rewrite_pool(pool, mutate)
    with pytest.raises(ValueError, match=match):
        pipeline.run_router_extraction(cfg, responses_path=pool)


def test_pool_without_manifest_is_rejected(cfg, prompts_file):
    pipeline.run_tokenize(cfg, prompts_file)
    pool = pipeline.run_sampling(cfg, "pool")
    pool.with_name("pool.manifest.json").unlink()
    with pytest.raises(FileNotFoundError, match="did not complete"):
        pipeline.run_router_extraction(cfg, responses_path=pool)


def test_pool_from_other_tokenization_is_rejected(cfg, prompts_file, tmp_path):
    pipeline.run_tokenize(cfg, prompts_file)
    pool = pipeline.run_sampling(cfg, "pool")
    other = tmp_path / "other_prompts.jsonl"
    write_jsonl(other, PROMPTS[:2])
    pipeline.run_tokenize(cfg, other, overwrite=True)
    with pytest.raises(ValueError, match="different tokenized prompts"):
        pipeline.run_router_extraction(cfg, responses_path=pool)


# --------------------------------------------------------------------------- #
# Interrupted --overwrite (Codex M1 review)
# --------------------------------------------------------------------------- #


class _Boom(RuntimeError):
    pass


class _FailingExtractor:
    """Delegates to a real extractor and fails on the second chunk."""

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    @property
    def provenance(self):
        return self.inner.provenance

    def extract(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 2:
            raise _Boom("interrupted")
        return self.inner.extract(*args, **kwargs)


def test_interrupted_trace_overwrite_keeps_old_complete_artifact(cfg, prompts_file):
    from moe_adaptive_sampling.inference.router_extractor import HFRouterExtractor

    pipeline.run_tokenize(cfg, prompts_file)
    trace_dir = pipeline.run_router_extraction(cfg)
    before = pipeline.verify_trace_dir(trace_dir, cfg)["output"]["files"]

    failing = _FailingExtractor(HFRouterExtractor(cfg.model, cfg.router))
    with pytest.raises(_Boom):
        pipeline.run_router_extraction(cfg, overwrite=True, extractor=failing)
    assert pipeline.verify_trace_dir(trace_dir, cfg)["output"]["files"] == before
    leftovers = [p.name for p in trace_dir.parent.iterdir() if p.name.startswith(".")]
    assert leftovers == []


def test_trace_dir_tampering_detected(cfg, prompts_file):
    pipeline.run_tokenize(cfg, prompts_file)
    trace_dir = pipeline.run_router_extraction(cfg)
    shard = sorted(trace_dir.glob("shard_*.safetensors"))[-1]
    shard.unlink()
    with pytest.raises(ValueError, match="differ from manifest"):
        pipeline.verify_trace_dir(trace_dir)


class _FailingBackend:
    name = "hf"

    def __init__(self, inner):
        self.inner, self.calls = inner, 0

    @property
    def provenance(self):
        return self.inner.provenance

    def generate(self, *args, **kwargs):
        self.calls += 1
        if self.calls == 2:
            raise _Boom("interrupted")
        return self.inner.generate(*args, **kwargs)


def test_interrupted_sampling_overwrite_keeps_old_complete_artifact(cfg, prompts_file):
    from moe_adaptive_sampling.inference.sampling.hf_backend import HFSamplingBackend

    pipeline.run_tokenize(cfg, prompts_file)
    pool = pipeline.run_sampling(cfg, "pool")
    old = pool.read_text()
    with pytest.raises(_Boom):
        pipeline.run_sampling(cfg, "pool", overwrite=True, backend=_FailingBackend(HFSamplingBackend(cfg.model)))
    assert pool.read_text() == old
    assert len(pipeline.load_generation_results(cfg, pool)) == len(PROMPTS)
    assert [p.name for p in pool.parent.iterdir() if p.name.startswith(".")] == []


# --------------------------------------------------------------------------- #
# Inputs replaced while a stage runs (Codex M1 re-review)
# --------------------------------------------------------------------------- #


class _Interleaved:
    """Wraps an extractor/backend and runs `hook` once, right before the first call,
    i.e. after the stage has loaded its inputs."""

    def __init__(self, inner, hook, method):
        self.inner, self.hook, self.fired, self.name = inner, hook, False, getattr(inner, "name", "hf")
        setattr(self, method, self._call(getattr(inner, method)))

    @property
    def provenance(self):
        return self.inner.provenance

    def _call(self, fn):
        def wrapped(*args, **kwargs):
            if not self.fired:
                self.fired = True
                self.hook()
            return fn(*args, **kwargs)

        return wrapped


@pytest.fixture()
def ab_prompts(tmp_path):
    """Two one-record prompt files with the same question id and different text."""
    from moe_adaptive_sampling.types import PromptRecord

    a, b = tmp_path / "a.jsonl", tmp_path / "b.jsonl"
    write_jsonl(a, [PromptRecord("toy/test/0", "one")])
    write_jsonl(b, [PromptRecord("toy/test/0", "two")])
    return a, b


def test_tokenize_overwrite_during_extraction_is_attributed_to_original_input(cfg, ab_prompts):
    from moe_adaptive_sampling.inference.router_extractor import HFRouterExtractor

    a, b = ab_prompts
    pipeline.run_tokenize(cfg, a)
    prompts_a, sha_a = pipeline.load_tokenized_prompts_verified(cfg)
    ex = _Interleaved(HFRouterExtractor(cfg.model, cfg.router), lambda: pipeline.run_tokenize(cfg, b, overwrite=True), "extract")
    trace_dir = pipeline.run_router_extraction(cfg, extractor=ex)

    manifest = pipeline.verify_trace_dir(trace_dir)  # internally consistent
    assert manifest["tokenized_prompts_sha1"] == sha_a
    assert [t.prompt_ids_sha1 for t in iter_traces(trace_dir)] == [prompts_a[0].prompt_ids_sha1]
    _, sha_b = pipeline.load_tokenized_prompts_verified(cfg)
    assert sha_b != sha_a
    with pytest.raises(ValueError, match="stale"):
        pipeline.verify_trace_dir(trace_dir, cfg)


def test_tokenize_overwrite_during_sampling_is_attributed_to_original_input(cfg, ab_prompts):
    from moe_adaptive_sampling.inference.sampling.hf_backend import HFSamplingBackend

    a, b = ab_prompts
    pipeline.run_tokenize(cfg, a)
    prompts_a, sha_a = pipeline.load_tokenized_prompts_verified(cfg)
    be = _Interleaved(HFSamplingBackend(cfg.model), lambda: pipeline.run_tokenize(cfg, b, overwrite=True), "generate")
    pool = pipeline.run_sampling(cfg, "pool", backend=be)

    manifest = json.loads(pool.with_name("pool.manifest.json").read_text())
    assert manifest["tokenized_prompts_sha1"] == sha_a
    assert read_jsonl(pool, GenerationResult)[0].prompt_ids_sha1 == prompts_a[0].prompt_ids_sha1
    with pytest.raises(ValueError, match="different tokenized prompts"):
        pipeline.load_generation_results(cfg, pool)


def test_pool_overwrite_during_response_extraction_is_attributed_to_original_pool(cfg, prompts_file):
    from moe_adaptive_sampling.inference.router_extractor import HFRouterExtractor

    pipeline.run_tokenize(cfg, prompts_file)
    pool = pipeline.run_sampling(cfg, "pool")
    _, pool_sha = pipeline.load_generation_results_verified(cfg, pool)
    reseeded = dataclasses.replace(cfg, pool=dataclasses.replace(cfg.pool, seed=99))
    ex = _Interleaved(
        HFRouterExtractor(cfg.model, cfg.router), lambda: pipeline.run_sampling(reseeded, "pool", overwrite=True), "extract"
    )
    resp_dir = pipeline.run_router_extraction(cfg, responses_path=pool, extractor=ex)

    manifest = pipeline.verify_trace_dir(resp_dir)
    assert manifest["responses"]["sha1"] == pool_sha
    assert pipeline.load_generation_results_verified(cfg, pool)[1] != pool_sha
    with pytest.raises(ValueError, match="stale"):
        pipeline.verify_trace_dir(resp_dir, cfg)
