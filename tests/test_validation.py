"""validate_artifacts: passes on a complete tiny run, and reports each kind of damage."""

import dataclasses
import json

import pytest

from moe_adaptive_sampling import cli
from moe_adaptive_sampling.config import ExperimentConfig, ModelConfig, RouterExtractionConfig, SamplingBackendConfig, SamplingParams, TokenizeConfig
from moe_adaptive_sampling.evaluation import validate_artifacts
from moe_adaptive_sampling.inference import pipeline
from moe_adaptive_sampling.inference.router_extractor import HFRouterExtractor
from moe_adaptive_sampling.io import write_jsonl

from conftest import PROMPTS

POOL = 3


@pytest.fixture()
def cfg(tmp_path):
    return ExperimentConfig(
        run_dir=str(tmp_path / "run"),
        model=ModelConfig(key="tiny-olmoe", device="cpu", dtype="float32"),
        tokenize=TokenizeConfig(apply_chat_template=True),
        router=RouterExtractionConfig(batch_size=2, lm_stats=True, lm_stats_chunk_size=8, shard_size=2),
        sampling_backend=SamplingBackendConfig(backend="hf"),
        pool=SamplingParams(n=POOL, temperature=0.8, top_p=0.95, max_tokens=6, seed=5),
        greedy=SamplingParams(n=1, temperature=0.0, max_tokens=6),
        chunk_size=2,
    )


@pytest.fixture()
def prompts_file(tmp_path):
    path = tmp_path / "prompts.jsonl"
    write_jsonl(path, PROMPTS)
    return path


def build_run(cfg, prompts_file, extractor=None, responses=False):
    pipeline.run_tokenize(cfg, prompts_file)
    pipeline.run_router_extraction(cfg, extractor=extractor)
    pool = pipeline.run_sampling(cfg, "pool")
    pipeline.run_sampling(cfg, "greedy")
    if responses:
        pipeline.run_router_extraction(cfg, responses_path=pool)
    return pipeline.Path(cfg.run_dir)


@pytest.fixture()
def run(cfg, prompts_file):
    return build_run(cfg, prompts_file)


def check(run_dir, **kwargs):
    return validate_artifacts(run_dir, pool_size=kwargs.pop("pool_size", POOL), **kwargs)


def assert_failed_with(report, text):
    assert not report.ok
    assert any(text in e for e in report.errors), report.errors


def test_complete_run_passes(run):
    report = check(run)
    assert report.ok, report.errors
    assert report.errors == []
    assert report.stats["questions"] == len(PROMPTS)
    assert report.stats["pool_samples"] == POOL * len(PROMPTS)
    assert report.stats["greedy_samples"] == len(PROMPTS)
    assert report.stats["traces_read"] == len(PROMPTS)


def test_run_with_response_traces_passes(cfg, prompts_file):
    report = check(build_run(cfg, prompts_file, responses=True))
    assert report.ok, report.errors
    assert report.stats["response_traces"] == POOL * len(PROMPTS)


def test_missing_folder_fails(tmp_path):
    assert_failed_with(check(tmp_path / "nope"), "not a folder")


def test_wrong_pool_size_fails(run):
    assert_failed_with(check(run, pool_size=20), "expected 20")


def test_missing_greedy_fails(run):
    (run / "samples" / "greedy.jsonl").unlink()
    assert_failed_with(check(run), "greedy")


def test_missing_manifest_fails(run):
    (run / "samples" / "pool.manifest.json").unlink()
    assert_failed_with(check(run), "pool sampling did not complete")


def test_tampered_pool_is_reported(run):
    pool = run / "samples" / "pool.jsonl"
    pool.write_text(pool.read_text().replace('"text": "', '"text": "X', 1))
    assert_failed_with(check(run), "modified after sampling")


def test_dropped_question_reports_several_problems(run):
    pool = run / "samples" / "pool.jsonl"
    lines = pool.read_text().splitlines()
    pool.write_text("\n".join(lines[:-1]) + "\n")
    report = check(run)
    assert_failed_with(report, "modified after sampling")
    assert any("no pool record" in e for e in report.errors)  # not just the first problem


def test_tampered_trace_shard_is_reported(run):
    shard = next((run / "router_traces").glob("shard_*.safetensors"))
    shard.write_bytes(shard.read_bytes() + b"x")
    assert_failed_with(check(run), "modified after extraction")


def test_different_model_in_manifest_is_reported(run):
    path = run / "samples" / "pool.manifest.json"
    manifest = json.loads(path.read_text())
    manifest["backend_provenance"]["model_source"] = "someone/else"
    path.write_text(json.dumps(manifest))
    assert_failed_with(check(run), "model_source")


def test_non_finite_router_logits_are_reported(cfg, prompts_file):
    class InfExtractor:
        """Real extractor, but one router logit is infinite."""

        def __init__(self, inner):
            self.inner, self.provenance = inner, inner.provenance

        def extract(self, prompts, responses=None):
            traces = self.inner.extract(prompts, responses=responses)
            traces[0].router_logits[0, 0, 0] = float("inf")
            return traces

    run_dir = build_run(cfg, prompts_file, extractor=InfExtractor(HFRouterExtractor(cfg.model, cfg.router)))
    assert_failed_with(check(run_dir), "not finite")
    assert check(run_dir, check_tensors=False).ok  # the fast mode does not read tensors


def test_missing_lm_stats(cfg, prompts_file):
    no_lm = dataclasses.replace(cfg, router=dataclasses.replace(cfg.router, lm_stats=False))
    run_dir = build_run(no_lm, prompts_file)
    assert_failed_with(check(run_dir), "LM stats")
    assert check(run_dir, require_lm_stats=False).ok


def test_questions_file_must_match(run, tmp_path):
    ids = [p.question_id for p in PROMPTS]
    good = tmp_path / "questions.jsonl"
    write_jsonl(good, [{"question_id": q} for q in ids])
    assert check(run, questions_path=good).ok
    extra = tmp_path / "more_questions.jsonl"
    write_jsonl(extra, [{"question_id": q} for q in ids + ["toy/test/99"]])
    assert_failed_with(check(run, questions_path=extra), "never tokenized")


def test_command_line_exit_codes(run, capsys):
    with pytest.raises(SystemExit) as ok:
        cli.validate_main(["--run-dir", str(run), "--pool-size", str(POOL)])
    assert ok.value.code == 0 and "PASS" in capsys.readouterr().out
    with pytest.raises(SystemExit) as bad:
        cli.validate_main(["--run-dir", str(run)])  # default pool size 20, but the run has 3
    assert bad.value.code == 1 and "FAIL" in capsys.readouterr().out
