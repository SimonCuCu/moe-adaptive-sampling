"""GPU pilot runner (`scripts/run_pilot.py`), exercised on CPU with the tiny model and HF backend."""

import dataclasses
import json
import os
import shutil
import sys
from pathlib import Path

import pytest

from moe_adaptive_sampling import pilot
from moe_adaptive_sampling.cli import pilot_main, prepare_main
from moe_adaptive_sampling.data.base import Question
from moe_adaptive_sampling.io import write_jsonl
from moe_adaptive_sampling.pilot import (
    PilotDataError,
    StageMetrics,
    _vllm_start_warning,
    check_pilot_data,
    disk_bytes,
    render_markdown,
    run_pilot,
    run_stage,
    sample_stats,
)
from moe_adaptive_sampling.types import GenerationResult, PromptRecord, SampleRecord

from conftest import PROMPTS

TINY_CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiments" / "tiny_cpu_smoke.yaml"
FAST = dict(backend="hf", interval=0.2, full_sizes={"toy": 30}, skip_leading_tokens=2, measure_install=False)


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #


def _write_data(out_dir, prompts=PROMPTS, dataset="toy"):
    data = out_dir / "data" / dataset
    questions = [Question(p.question_id, "gsm8k", p.prompt, "5") for p in prompts]
    write_jsonl(data / "questions.jsonl", [dataclasses.asdict(q) for q in questions])
    write_jsonl(data / "prompts.jsonl", prompts)
    return data


def _scripts_dir(tmp_path, monkeypatch, overrides: dict[str, str], stub_all: bool = False) -> None:
    """Point the pilot at a scripts folder: real wrappers (or exit-0 stubs) plus overrides."""
    d = tmp_path / "scripts"
    d.mkdir()
    for src in pilot.SCRIPTS_DIR.glob("*.py"):
        if stub_all:
            (d / src.name).write_text("raise SystemExit(0)\n")
        else:
            shutil.copy(src, d / src.name)
    for name, body in overrides.items():
        (d / name).write_text(body)
    monkeypatch.setattr(pilot, "SCRIPTS_DIR", d)


# --------------------------------------------------------------------------- #
# units
# --------------------------------------------------------------------------- #


def test_run_stage_logs_output_and_exit_code(tmp_path):
    ok = run_stage("ok", [sys.executable, "-c", "print('hello')"], tmp_path / "ok.log", interval=0.05)
    assert ok.returncode == 0 and ok.seconds > 0
    assert "hello" in Path(ok.log).read_text()
    bad = run_stage("bad", [sys.executable, "-c", "raise SystemExit(3)"], tmp_path / "bad.log", interval=0.05)
    assert bad.returncode == 3


def _result(qid, texts, finish, wall, batch):
    samples = [
        SampleRecord(f"{qid}#pool#{i}", "h", t, list(range(n)), n, f)
        for i, (t, n, f) in enumerate(zip(texts, [10, 20], finish))
    ]
    return GenerationResult(qid, "pool", "h", samples, {}, {"wall_seconds": wall, "batch_size": batch})


def test_sample_stats_counts_truncation_missing_answers_and_compute():
    questions = [Question("d/t/0", "gsm8k", "q0", "4"), Question("d/t/1", "gsm8k", "q1", "7")]
    results = [
        _result("d/t/0", ["so \\boxed{4}", "no answer"], ["stop", "length"], wall=2.0, batch=2),
        _result("d/t/1", ["\\boxed{8}", "\\boxed{7}"], ["stop", "stop"], wall=2.0, batch=2),
    ]
    s = sample_stats(results, questions)
    assert s["num_samples"] == 4
    assert s["mean_tokens"] == 15 and s["output_tokens"] == 60
    assert s["truncated_fraction"] == 0.25
    assert s["no_answer_fraction"] == 0.25
    assert s["accuracy"] == 0.5
    # One engine call of 2 s shared by a batch of two questions is counted once.
    assert s["compute_seconds"] == pytest.approx(2.0)
    assert s["tokens_per_second"] == pytest.approx(30.0)


def test_disk_bytes_skips_symlinks_and_counts_hard_links_once(tmp_path):
    blobs, snap = tmp_path / "blobs", tmp_path / "snapshots"
    blobs.mkdir(), snap.mkdir()
    (blobs / "w").write_bytes(b"x" * 1000)
    os.symlink(blobs / "w", snap / "model.safetensors")  # HF cache layout
    os.link(blobs / "w", tmp_path / "hard")
    assert disk_bytes(tmp_path) == 1000


def test_check_pilot_data(tmp_path):
    data = _write_data(tmp_path)
    q, p = data / "questions.jsonl", data / "prompts.jsonl"
    assert check_pilot_data(q, p, limit=3) == {"num_questions": 3, "notes": []}
    assert check_pilot_data(q, p, limit=5)["notes"]  # fewer than requested: allowed, noted
    with pytest.raises(PilotDataError, match="more than --limit 2"):
        check_pilot_data(q, p, limit=2)  # e.g. a cached full dataset
    write_jsonl(p, PROMPTS[:2] + [PromptRecord("toy/test/9", "x")])
    with pytest.raises(PilotDataError, match="do not pair up"):
        check_pilot_data(q, p, limit=3)


def test_vllm_start_warning_needs_utilization_times_total_free():
    busy = StageMetrics("pool", 1.0, 0, "", start_gpu_mib=4000, gpu_total_mib=23034)
    idle = StageMetrics("pool", 1.0, 0, "", start_gpu_mib=0, gpu_total_mib=23034)
    assert "another process" in _vllm_start_warning(busy, 0.9)
    assert _vllm_start_warning(idle, 0.9) is None


def test_limit_must_be_positive(tmp_path):
    with pytest.raises(ValueError, match="positive"):
        run_pilot([("toy", TINY_CONFIG)], tmp_path / "p", limit=0)
    for main in (pilot_main, prepare_main):
        with pytest.raises(SystemExit) as e:
            main(["--limit", "-1", "--out-dir", str(tmp_path / "x")])
        assert e.value.code == 2  # argparse rejects it before any work


# --------------------------------------------------------------------------- #
# end to end
# --------------------------------------------------------------------------- #


def test_pilot_end_to_end_on_cpu(tmp_path):
    out = tmp_path / "pilot"
    _write_data(out)  # reused: no dataset download
    report = run_pilot([("toy", TINY_CONFIG)], out, limit=3, **FAST)
    assert report["ok"]
    run = report["runs"]["toy"]
    assert run["status"] == "ok"
    stages = {s["name"]: s for s in run["stages"]}
    assert stages["prepare"]["skipped"]
    assert list(stages) == ["prepare", "tokenize", "extract", "pool", "greedy", "extract_response", "validate", "score"]
    assert all(s["returncode"] == 0 for s in stages.values())
    assert run["num_questions"] == 3 and run["scale"] == pytest.approx(10.0)
    for name, st in stages.items():
        if name == "prepare":
            continue
        timed = min(st["compute_seconds"] or 0.0, st["seconds"])
        assert st["estimated_full_seconds_low"] == pytest.approx(st["seconds"] - timed + 10 * timed)
        assert st["estimated_full_seconds_high"] == pytest.approx(10 * st["seconds"])
        assert st["estimated_full_seconds_low"] <= st["estimated_full_seconds_high"] + 1e-9
    assert stages["pool"]["compute_seconds"] > 0
    assert run["samples"]["pool"]["num_samples"] == 3 * 4  # tiny config: n=4
    assert run["samples"]["greedy"]["num_samples"] == 3
    assert run["artifact_bytes"]["router_traces"] > 0 and run["artifact_bytes"]["router_traces_response"] > 0
    assert run["estimate"]["artifact_bytes"] == pytest.approx(10 * sum(run["artifact_bytes"].values()))
    assert report["disk_after"]["pilot_output_bytes"] > report["disk_before"]["pilot_output_bytes"]
    saved = json.loads((out / "pilot_report.json").read_text())
    assert saved["ok"] and saved["runs"]["toy"]["num_questions"] == 3
    md = (out / "pilot_report.md").read_text()
    assert "## toy: ok" in md and "Estimated full-run time" in md and "Assumption:" in md
    assert md == render_markdown(report)

    # A second run must not clobber the first without --overwrite.
    with pytest.raises(SystemExit, match="--overwrite"):
        run_pilot([("toy", TINY_CONFIG)], out, limit=3, backend="hf")


def test_failed_validation_keeps_diagnostics_but_withholds_estimates(tmp_path, monkeypatch):
    _scripts_dir(tmp_path, monkeypatch, {"validate_artifacts.py": "raise SystemExit(1)\n"})
    out = tmp_path / "pilot"
    _write_data(out)
    report = run_pilot([("toy", TINY_CONFIG)], out, limit=3, response_traces=False, **FAST)
    run = report["runs"]["toy"]
    assert not report["ok"] and run["status"] == "invalid"
    stages = {s["name"]: s for s in run["stages"]}
    assert stages["validate"]["returncode"] == 1 and stages["score"]["returncode"] == 0  # diagnostics continued
    assert run["estimate"] is None and run["samples"]["pool"]["num_samples"] == 12
    md = (out / "pilot_report.md").read_text()
    assert "## toy: invalid" in md and "Estimates withheld" in md and "Withheld: not every run is ok" in md
    assert "Estimated full-run time" not in md


def test_cli_exits_nonzero_when_a_run_is_not_ok(tmp_path, monkeypatch):
    _scripts_dir(tmp_path, monkeypatch, {"extract_router_traces.py": "raise SystemExit(1)\n"}, stub_all=True)
    out = tmp_path / "pilot"
    _write_data(out)
    with pytest.raises(SystemExit, match="not every run is ok"):
        pilot_main(["--runs", f"toy={TINY_CONFIG}", "--limit", "3", "--out-dir", str(out), "--backend", "hf", "--no-install-size"])
    saved = json.loads((out / "pilot_report.json").read_text())
    run = saved["runs"]["toy"]
    assert run["status"] == "failed" and "extract" in run["status_detail"]
    assert [s["name"] for s in run["stages"]] == ["prepare", "tokenize", "extract"]  # stopped there


def test_unreadable_artifacts_still_leave_a_report(tmp_path, monkeypatch):
    _scripts_dir(tmp_path, monkeypatch, {}, stub_all=True)  # every stage "succeeds" but writes nothing
    out = tmp_path / "pilot"
    _write_data(out)
    report = run_pilot([("toy", TINY_CONFIG)], out, limit=3, **FAST)
    run = report["runs"]["toy"]
    assert not report["ok"] and run["status"] == "summary_error"
    assert "could not read the artifacts back" in run["status_detail"]
    assert "## toy: summary_error" in (out / "pilot_report.md").read_text()


def test_oversize_cached_data_is_rejected_before_gpu_work(tmp_path, monkeypatch):
    _scripts_dir(tmp_path, monkeypatch, {}, stub_all=True)
    out = tmp_path / "pilot"
    _write_data(out)  # 3 cached questions
    report = run_pilot([("toy", TINY_CONFIG)], out, limit=2, **FAST)
    run = report["runs"]["toy"]
    assert run["status"] == "failed" and "more than --limit 2" in run["status_detail"]
    assert [s["name"] for s in run["stages"]] == ["prepare"]  # nothing after the data check ran
    assert not (out / "toy").exists()


def test_vllm_start_warning_is_kept_when_the_stage_fails(tmp_path, monkeypatch):
    _scripts_dir(tmp_path, monkeypatch, {"generate_samples.py": "raise SystemExit(1)\n"}, stub_all=True)
    monkeypatch.setattr(pilot, "gpu_memory_mib", lambda: (12000, 23034))  # card already busy (tiny config: utilization 0.6)
    out = tmp_path / "pilot"
    _write_data(out)
    # backend left at the config's "hf" would skip the check; pretend the config asks for vLLM.
    report = run_pilot([("toy", TINY_CONFIG)], out, limit=3, **{**FAST, "backend": "vllm"})
    run = report["runs"]["toy"]
    assert run["status"] == "failed" and "pool" in run["status_detail"]
    pool = [s for s in run["stages"] if s["name"] == "pool"][0]
    assert "another process" in pool["warning"]
    assert "another process" in (out / "pilot_report.md").read_text()


def test_overwrite_without_response_traces_refuses_stale_response_dir(tmp_path):
    out = tmp_path / "pilot"
    stale = out / "toy" / "router_traces_response"
    stale.mkdir(parents=True)
    (stale / "index.jsonl").write_text("{}\n")
    with pytest.raises(SystemExit, match="fresh --out-dir"):
        run_pilot([("toy", TINY_CONFIG)], out, limit=3, overwrite=True, response_traces=False, backend="hf")
