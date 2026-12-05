"""One-command GPU pilot before M3 bulk generation (`scripts/run_pilot.py`).

For each (dataset, experiment config) pair, the pilot runs every M3 stage on the first
`limit` questions, each stage in its own process exactly as in bulk generation:

    prepare_questions -> (check data) -> tokenize -> router traces -> pool -> greedy
    -> response traces (greedy answers, ablation 5) -> validate_artifacts -> score

While a stage runs, a background thread samples GPU memory (`nvidia-smi`) and host RAM.
Afterwards the pilot reads the artifacts and writes `pilot_report.json` and
`pilot_report.md`: per-stage time and memory peaks, answer statistics (truncation,
missing `\\boxed{}`, accuracy), artifact sizes, disk use, and time and disk extrapolated to
the full datasets.

Run status. Every dataset ends as `ok`, `invalid` (validation failed; the later stages still
ran for diagnostics), `failed` (a stage failed; the rest of that dataset was skipped) or
`summary_error` (the artifacts could not be read back). Estimates are reported only for
`ok` runs, and the total only when every run is `ok`. `scripts/run_pilot.py` exits non-zero
otherwise.

Extrapolation. Time is reported as a range per stage:
  low  = (wall - timed compute) + timed compute x scale   (untimed part treated as fixed)
  high = wall x scale                                     (everything grows with volume)
where scale = full size / pilot size and timed compute comes from the timings stored in the
artifacts (HF prefill + LM stats, vLLM engine calls). The untimed part holds fixed costs
(process start, model load, engine warm-up) but also volume-dependent work (device-to-host
copies, trace writes and hashing, tokenization, validation, scoring), so the truth lies in
between. Both bounds assume cost grows linearly with the number of questions and that the
first `limit` questions have the length mix of the full set; batching, padding and KV-cache
preemption at full scale can move throughput either way. Disk is scaled linearly.
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
import json
import os
import platform
import shutil
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from .answers import grade_samples
from .config import ExperimentConfig, load_experiment_config
from .data.base import Question
from .inference import pipeline
from .io import load_trace_index, read_jsonl
from .types import GenerationResult, PromptRecord, TokenizedPrompt

# Full evaluation sets (design section 2). Used to extrapolate from the pilot.
FULL_DATASET_SIZES = {"gsm8k": 1319, "math500": 500}

# Repository `scripts/` folder (editable install: src/moe_adaptive_sampling/pilot.py).
SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"

# Stages with timed compute stored in their artifacts.
_TIMED_STAGES = ("extract", "pool", "greedy", "extract_response")
_VLLM_STAGES = ("pool", "greedy")

# Thresholds for warnings in the report.
_WARN_TRUNCATED = 0.05
_WARN_NO_BOXED = 0.10

ASSUMPTION = (
    "Linear in the number of questions; the first N questions are assumed to have the length "
    "mix of the full set. Low bound: untimed work (model load, I/O, hashing) counted once. "
    "High bound: all wall time scaled. Batching, padding and KV-cache preemption at full "
    "scale can move throughput either way."
)


# --------------------------------------------------------------------------- #
# GPU / host measurements
# --------------------------------------------------------------------------- #


def _nvidia_smi(fields: str) -> list[list[str]] | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return None
    rows = [[v.strip() for v in line.split(",")] for line in out.strip().splitlines() if line.strip()]
    return rows or None


def gpu_memory_mib() -> tuple[int, int] | None:
    """(used, total) GPU memory in MiB, summed over all GPUs, or None without `nvidia-smi`."""
    rows = _nvidia_smi("memory.used,memory.total")
    if rows is None:
        return None
    try:
        return sum(int(float(r[0])) for r in rows), sum(int(float(r[1])) for r in rows)
    except (ValueError, IndexError):
        return None


def host_ram_used_mib() -> int | None:
    """System-wide host RAM in use (MiB): MemTotal - MemAvailable on Linux, else psutil."""
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        fields = {}
        for line in meminfo.read_text().splitlines():
            key, _, rest = line.partition(":")
            if rest.split():
                fields[key] = int(rest.split()[0])  # kB
        if "MemTotal" in fields and "MemAvailable" in fields:
            return (fields["MemTotal"] - fields["MemAvailable"]) // 1024
    try:
        import psutil
    except ImportError:
        return None
    vm = psutil.virtual_memory()
    return (vm.total - vm.available) // (1024 * 1024)


class ResourceSampler:
    """Samples GPU memory and host RAM in a background thread; keeps start values and peaks."""

    def __init__(self, interval: float = 1.0) -> None:
        self.interval = interval
        self.peak_gpu_mib: int | None = None
        self.peak_ram_mib: int | None = None
        # Taken before the stage starts: peaks are compared with these.
        self.start_gpu_mib: int | None = None
        self.gpu_total_mib: int | None = None
        self.start_ram_mib: int | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _sample(self) -> None:
        gpu, ram = gpu_memory_mib(), host_ram_used_mib()
        if gpu is not None:
            self.peak_gpu_mib = max(gpu[0], self.peak_gpu_mib or 0)
        if ram is not None:
            self.peak_ram_mib = max(ram, self.peak_ram_mib or 0)

    def _run(self) -> None:
        while not self._stop.is_set():
            self._sample()
            self._stop.wait(self.interval)

    def __enter__(self) -> ResourceSampler:
        gpu = gpu_memory_mib()
        if gpu is not None:
            self.start_gpu_mib, self.gpu_total_mib = gpu
        self.start_ram_mib = host_ram_used_mib()
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join()
        self._sample()


@dataclasses.dataclass
class StageMetrics:
    name: str
    seconds: float
    returncode: int
    log: str
    peak_gpu_mib: int | None = None
    peak_ram_mib: int | None = None
    start_gpu_mib: int | None = None
    gpu_total_mib: int | None = None
    start_ram_mib: int | None = None
    skipped: bool = False
    # Set when the stage returns, so a stage that fails to start still carries it.
    warning: str | None = None


def run_stage(name: str, argv: Sequence[str], log_path: Path, interval: float = 1.0) -> StageMetrics:
    """Run one stage in its own process, logging its output and sampling resources."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as log, ResourceSampler(interval) as sampler:
        log.write("$ " + " ".join(map(str, argv)) + "\n")
        if sampler.start_gpu_mib is not None:
            log.write(f"# GPU memory at start: {sampler.start_gpu_mib} MiB used of {sampler.gpu_total_mib} MiB\n")
        log.flush()
        t0 = time.perf_counter()
        returncode = subprocess.run(list(map(str, argv)), stdout=log, stderr=subprocess.STDOUT).returncode
        seconds = time.perf_counter() - t0
    return StageMetrics(
        name=name,
        seconds=seconds,
        returncode=returncode,
        log=str(log_path),
        peak_gpu_mib=sampler.peak_gpu_mib,
        peak_ram_mib=sampler.peak_ram_mib,
        start_gpu_mib=sampler.start_gpu_mib,
        gpu_total_mib=sampler.gpu_total_mib,
        start_ram_mib=sampler.start_ram_mib,
    )


# --------------------------------------------------------------------------- #
# Disk
# --------------------------------------------------------------------------- #


def disk_bytes(path: str | Path) -> int:
    """Physical bytes under `path`: symlinks are not followed and hard links count once.

    The HF cache keeps every file once under `blobs/` and links to it from `snapshots/`,
    so following links would count the weights twice.
    """
    path = Path(path)
    if path.is_symlink():
        return 0
    if path.is_file():
        return path.stat().st_size
    if not path.is_dir():
        return 0
    seen: set[tuple[int, int]] = set()
    total = 0
    for root, _dirs, files in os.walk(path, followlinks=False):
        for name in files:
            try:
                st = os.lstat(os.path.join(root, name))
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or (st.st_dev, st.st_ino) in seen:
                continue
            seen.add((st.st_dev, st.st_ino))
            total += st.st_size
    return total


def _hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    return Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub"


def disk_snapshot(out_dir: Path, measure_cache: bool = True) -> dict[str, Any]:
    """Free disk and cache sizes; taken before and after the pilot to show what it added."""
    usage = shutil.disk_usage(out_dir)
    return {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "disk_total_bytes": usage.total,
        "disk_free_bytes": usage.free,
        "hf_cache": str(_hf_cache_dir()),
        "hf_cache_bytes": disk_bytes(_hf_cache_dir()) if measure_cache else None,
        "pilot_output_bytes": disk_bytes(out_dir),
    }


# --------------------------------------------------------------------------- #
# Pilot input checks
# --------------------------------------------------------------------------- #


class PilotDataError(ValueError):
    pass


def check_pilot_data(questions_path: Path, prompts_path: Path, limit: int) -> dict[str, Any]:
    """Check the pilot input before any GPU work; return the question count and notes.

    Refuses inputs with more than `limit` questions (e.g. a cached full dataset), with
    duplicate ids, or whose questions and prompts do not pair up one to one.
    """
    questions = read_jsonl(questions_path)
    prompts = read_jsonl(prompts_path, PromptRecord)
    q_ids = [q["question_id"] for q in questions]
    p_ids = [p.question_id for p in prompts]
    for what, ids in (("questions", q_ids), ("prompts", p_ids)):
        if len(set(ids)) != len(ids):
            raise PilotDataError(f"{what} file has duplicate question ids")
    if set(q_ids) != set(p_ids):
        missing = sorted(set(q_ids) ^ set(p_ids))[:5]
        raise PilotDataError(f"{questions_path} and {prompts_path} do not pair up (e.g. {missing})")
    if len(q_ids) == 0:
        raise PilotDataError(f"{questions_path} is empty")
    if len(q_ids) > limit:
        raise PilotDataError(
            f"{questions_path} holds {len(q_ids)} questions, more than --limit {limit}; "
            "pass --overwrite to re-prepare the pilot data or raise --limit"
        )
    notes = []
    if len(q_ids) < limit:
        notes.append(f"{len(q_ids)} questions available, fewer than --limit {limit}")
    return {"num_questions": len(q_ids), "notes": notes}


# --------------------------------------------------------------------------- #
# Reading the artifacts
# --------------------------------------------------------------------------- #


def sample_stats(results: Sequence[GenerationResult], questions: Sequence[Question]) -> dict[str, Any]:
    """Length, truncation, missing-answer rate, accuracy and generation compute of one source.

    `compute_seconds` divides each engine call's wall time by its batch size, so a call
    shared by several questions is counted once.
    """
    samples = [s for r in results for s in r.samples]
    graded = grade_samples(results, questions)
    lengths = sorted(s.num_tokens for s in samples)
    n = len(samples)
    compute = sum(r.timing["wall_seconds"] / max(1, r.timing.get("batch_size", 1)) for r in results)
    out_tokens = sum(lengths)
    return {
        "num_samples": n,
        "mean_tokens": out_tokens / n if n else 0.0,
        "p95_tokens": lengths[min(n - 1, int(0.95 * n))] if n else 0,
        "max_tokens_seen": lengths[-1] if n else 0,
        "truncated_fraction": sum(s.finish_reason == "length" for s in samples) / n if n else 0.0,
        "no_answer_fraction": sum(g.extracted_answer is None for g in graded) / n if n else 0.0,
        "accuracy": sum(g.is_correct for g in graded) / n if n else 0.0,
        "output_tokens": out_tokens,
        "compute_seconds": compute,
        "tokens_per_second": out_tokens / compute if compute > 0 else None,
    }


def _trace_compute_seconds(trace_dir: Path) -> float:
    """HF prefill + LM-stats seconds, from the per-batch timings stored with each trace."""
    total = 0.0
    for row in load_trace_index(trace_dir).values():
        t = row.get("timing", {})
        total += ((t.get("prefill_seconds") or 0.0) + (t.get("lm_stats_seconds") or 0.0)) / max(1, t.get("batch_size", 1))
    return total


def _vllm_start_warning(st: StageMetrics, utilization: float) -> str | None:
    """vLLM (0.10.1.1, V1 worker) refuses to start unless free memory >= utilization x total."""
    if st.start_gpu_mib is None or not st.gpu_total_mib:
        return None
    free = st.gpu_total_mib - st.start_gpu_mib
    need = utilization * st.gpu_total_mib
    if free < need:
        return (
            f"{st.name}: only {free} MiB of {st.gpu_total_mib} MiB GPU memory was free at start, but "
            f"gpu_memory_utilization={utilization} needs {need:.0f} MiB free; another process held the GPU"
        )
    return None


def summarize_run(
    run_dir: str | Path,
    questions_path: str | Path,
    cfg: ExperimentConfig,
    stages: Sequence[StageMetrics],
    full_size: int | None,
    vllm_used: bool = True,
) -> dict[str, Any]:
    """Statistics of one pilot run and their extrapolation to `full_size` questions.

    `vllm_used` is kept for callers that build `stages` themselves: vLLM start-up warnings
    are attached to the stages by `run_pilot` (`StageMetrics.warning`).
    """
    run_dir = Path(run_dir)
    questions = [Question(**q) for q in read_jsonl(questions_path)]
    n_q = len(questions)
    scale = (full_size / n_q) if (full_size and n_q) else None

    prompts = read_jsonl(run_dir / pipeline.TOKENIZED_PROMPTS, TokenizedPrompt)
    prompt_lens = [len(p.prompt_token_ids) for p in prompts]
    max_new = max(cfg.pool.max_tokens, cfg.greedy.max_tokens)
    max_model_len = cfg.sampling_backend.vllm.max_model_len

    samples = {}
    for source in ("pool", "greedy"):
        path = run_dir / pipeline.SAMPLES_DIR / f"{source}.jsonl"
        if path.exists():
            samples[source] = sample_stats(read_jsonl(path, GenerationResult), questions)

    compute = {}
    if (run_dir / pipeline.PROMPT_TRACE_DIR / "index.jsonl").exists():
        compute["extract"] = _trace_compute_seconds(run_dir / pipeline.PROMPT_TRACE_DIR)
    if (run_dir / pipeline.RESPONSE_TRACE_DIR / "index.jsonl").exists():
        compute["extract_response"] = _trace_compute_seconds(run_dir / pipeline.RESPONSE_TRACE_DIR)
    for source, stats in samples.items():
        compute[source] = stats["compute_seconds"]

    stage_rows = []
    for st in stages:
        row = dataclasses.asdict(st)
        row["compute_seconds"] = compute.get(st.name) if st.name in _TIMED_STAGES else None
        if scale is None or st.skipped:
            low = high = None if scale is None else 0.0
        elif st.name == "prepare":
            low = high = st.seconds  # downloads and parses the whole dataset either way
        else:
            timed = min(row["compute_seconds"] or 0.0, st.seconds)
            low = (st.seconds - timed) + timed * scale
            high = st.seconds * scale
        row["estimated_full_seconds_low"], row["estimated_full_seconds_high"] = low, high
        stage_rows.append(row)

    artifacts = {
        "tokenized_prompts": disk_bytes(run_dir / pipeline.TOKENIZED_PROMPTS)
        + disk_bytes(run_dir / pipeline.TOKENIZED_MANIFEST),
        "router_traces": disk_bytes(run_dir / pipeline.PROMPT_TRACE_DIR),
        "router_traces_response": disk_bytes(run_dir / pipeline.RESPONSE_TRACE_DIR),
        "samples": disk_bytes(run_dir / pipeline.SAMPLES_DIR),
        "scores": disk_bytes(run_dir / "scores"),
    }
    total_bytes = sum(artifacts.values())

    warnings = []
    for source, stats in samples.items():
        if stats["truncated_fraction"] > _WARN_TRUNCATED:
            warnings.append(
                f"{source}: {stats['truncated_fraction']:.1%} of samples hit max_tokens={max_new}; "
                "consider raising max_tokens"
            )
        if stats["no_answer_fraction"] > _WARN_NO_BOXED:
            warnings.append(
                f"{source}: {stats['no_answer_fraction']:.1%} of samples have no \\boxed{{}} answer; "
                "check the prompt or the extraction"
            )
    if max_model_len is not None and prompt_lens and max(prompt_lens) + max_new > max_model_len:
        warnings.append(
            f"longest prompt ({max(prompt_lens)} tokens) + max_tokens ({max_new}) exceeds max_model_len ({max_model_len})"
        )
    for st in stages:
        w = st.warning
        if w is None and vllm_used and st.name in _VLLM_STAGES:
            w = _vllm_start_warning(st, cfg.sampling_backend.vllm.gpu_memory_utilization)
        if w:
            warnings.append(w)
    failed = [st.name for st in stages if st.returncode != 0]
    if failed:
        warnings.append(f"stages failed: {', '.join(failed)} (see their logs)")

    return {
        "run_dir": str(run_dir),
        "num_questions": n_q,
        "full_size": full_size,
        "scale": scale,
        "prompt_tokens": {
            "mean": sum(prompt_lens) / len(prompt_lens) if prompt_lens else 0.0,
            "max": max(prompt_lens, default=0),
            "max_plus_max_tokens": max(prompt_lens, default=0) + max_new,
            "max_model_len": max_model_len,
        },
        "samples": samples,
        "stages": stage_rows,
        "artifact_bytes": artifacts,
        "artifact_bytes_per_question": total_bytes / n_q if n_q else 0.0,
        "estimate": None
        if scale is None
        else {
            "seconds_low": sum(r["estimated_full_seconds_low"] or 0.0 for r in stage_rows),
            "seconds_high": sum(r["estimated_full_seconds_high"] or 0.0 for r in stage_rows),
            "artifact_bytes": total_bytes * scale,
        },
        "warnings": warnings,
    }


# --------------------------------------------------------------------------- #
# Environment
# --------------------------------------------------------------------------- #


def _version(pkg: str) -> str | None:
    try:
        return importlib.metadata.version(pkg)
    except importlib.metadata.PackageNotFoundError:
        return None


def _ram_total_mib() -> int | None:
    meminfo = Path("/proc/meminfo")
    if meminfo.exists():
        for line in meminfo.read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024
    return None


def environment_info(measure_install: bool = True) -> dict[str, Any]:
    gpus = _nvidia_smi("name,memory.total,memory.used,driver_version")
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "host_ram_total_mib": _ram_total_mib(),
        "gpus": [", ".join(r) for r in gpus] if gpus else None,
        "packages": {p: _version(p) for p in ("torch", "transformers", "vllm", "datasets", "moe-adaptive-sampling")},
        "python_env": sys.prefix,
        "python_env_bytes": disk_bytes(sys.prefix) if measure_install else None,
    }


# --------------------------------------------------------------------------- #
# Pilot driver
# --------------------------------------------------------------------------- #


def _script(name: str) -> str:
    path = SCRIPTS_DIR / name
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run the pilot from a source checkout (pip install -e .)")
    return str(path)


def run_pilot(
    runs: Sequence[tuple[str, str | Path]],
    out_dir: str | Path,
    limit: int = 25,
    overwrite: bool = False,
    backend: str | None = None,
    response_traces: bool = True,
    skip_leading_tokens: int = 0,
    interval: float = 1.0,
    full_sizes: dict[str, int] | None = None,
    measure_install: bool = True,
) -> dict[str, Any]:
    """Run the pilot for each `(dataset, config_path)` pair and write the reports.

    Layout under `out_dir`: `data/<dataset>/{questions,prompts}.jsonl`, `<dataset>/` (the
    run folder), `logs/<dataset>_<stage>.log`, `pilot_report.{json,md}`.
    If `data/<dataset>/` already holds both files and `overwrite` is off, the prepare stage
    is skipped and those files are reused after `check_pilot_data`. `measure_install` sizes
    the Python environment and the HF cache (slow on large installs; tests turn it off).
    Returns the report; `report["ok"]` is False unless every run ended `ok`.
    """
    if limit < 1:
        raise ValueError(f"limit must be a positive number of questions, got {limit}")
    out_dir = Path(out_dir)
    full_sizes = {**FULL_DATASET_SIZES, **(full_sizes or {})}
    if not overwrite:
        existing = [str(out_dir / d) for d, _ in runs if (out_dir / d).exists() and any((out_dir / d).iterdir())]
        if existing:
            raise SystemExit(f"[pilot] {', '.join(existing)} already hold pilot artifacts; pass --overwrite to redo them")
    if overwrite and not response_traces:
        # --overwrite replaces only what this pilot writes; old response traces would stay
        # behind and still be validated and counted.
        stale = [
            str(out_dir / d / pipeline.RESPONSE_TRACE_DIR)
            for d, _ in runs
            if (out_dir / d / pipeline.RESPONSE_TRACE_DIR).exists() and any((out_dir / d / pipeline.RESPONSE_TRACE_DIR).iterdir())
        ]
        if stale:
            raise SystemExit(
                f"[pilot] {', '.join(stale)} hold response traces from an earlier pilot; --no-response-traces would "
                "leave them behind. Use a fresh --out-dir, or drop --no-response-traces"
            )
    out_dir.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    ow = ["--overwrite"] if overwrite else []
    report: dict[str, Any] = {
        "created": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "limit": limit,
        "assumption": ASSUMPTION,
        "environment": environment_info(measure_install),
        "disk_before": disk_snapshot(out_dir, measure_install),
        "disk_after": None,
        "runs": {},
        "ok": False,
    }

    for dataset, config_path in runs:
        data_dir = out_dir / "data" / dataset
        run_dir = out_dir / dataset
        questions, prompts = data_dir / "questions.jsonl", data_dir / "prompts.jsonl"
        cfg = load_experiment_config(config_path, {"run_dir": str(run_dir)})
        effective_backend = backend or cfg.sampling_backend.backend
        common = ["--config", str(config_path), "--run-dir", str(run_dir), *ow]
        stages: list[StageMetrics] = []
        run: dict[str, Any] = {"status": "running", "status_detail": "", "limit": limit}
        report["runs"][dataset] = run

        def fail(status: str, detail: str) -> None:
            run.update(status=status, status_detail=detail, stages=[dataclasses.asdict(s) for s in stages])
            write_report(report, out_dir)
            print(f"[pilot] {dataset}: {status}: {detail}", flush=True)

        # 1. Data: prepare (or reuse), then check it before any GPU work.
        if overwrite or not (questions.exists() and prompts.exists()):
            argv = [py, _script("prepare_questions.py"), "--datasets", dataset, "--limit", str(limit)]
            argv += ["--out-dir", str(data_dir), *ow]
            st = run_stage("prepare", argv, out_dir / "logs" / f"{dataset}_prepare.log", interval)
            stages.append(st)
            if st.returncode != 0:
                fail("failed", f"stage 'prepare' failed; see {st.log}")
                continue
        else:
            stages.append(StageMetrics("prepare", 0.0, 0, "", skipped=True))
        try:
            data_check = check_pilot_data(questions, prompts, limit)
        except (PilotDataError, OSError, ValueError, KeyError) as e:
            fail("failed", f"pilot data check: {e}")
            continue
        run["data_check"] = data_check

        # 2. Model stages, validation and scoring, each in its own process.
        plan: list[tuple[str, list[str]]] = [
            ("tokenize", [py, _script("tokenize_prompts.py"), *common, "--prompts", str(prompts)]),
            ("extract", [py, _script("extract_router_traces.py"), *common]),
        ]
        backend_args = ["--backend", backend] if backend else []
        plan += [
            ("pool", [py, _script("generate_samples.py"), *common, "--which", "pool", *backend_args]),
            ("greedy", [py, _script("generate_samples.py"), *common, "--which", "greedy", *backend_args]),
        ]
        if response_traces:
            greedy_path = run_dir / pipeline.SAMPLES_DIR / "greedy.jsonl"
            plan.append(("extract_response", [py, _script("extract_router_traces.py"), *common, "--responses", str(greedy_path)]))
        validate = [py, _script("validate_artifacts.py"), "--run-dir", str(run_dir), "--questions", str(questions)]
        validate += ["--pool-size", str(cfg.pool.n)]
        if not cfg.router.lm_stats:
            validate.append("--no-lm-stats")
        plan.append(("validate", validate))
        plan.append(("score", [py, _script("score_router_traces.py"), *common, "--skip-leading-tokens", str(skip_leading_tokens)]))

        stopped = invalid = False
        for name, argv in plan:
            print(f"[pilot] {dataset}: {name} ...", flush=True)
            st = run_stage(name, argv, out_dir / "logs" / f"{dataset}_{name}.log", interval)
            if name in _VLLM_STAGES and effective_backend == "vllm":
                st.warning = _vllm_start_warning(st, cfg.sampling_backend.vllm.gpu_memory_utilization)
            stages.append(st)
            print(f"[pilot] {dataset}: {name} {'ok' if st.returncode == 0 else 'FAILED'} ({st.seconds:.1f} s)", flush=True)
            if st.returncode == 0:
                continue
            if name == "validate":
                # Keep going for diagnostics, but the run's numbers are not trustworthy.
                invalid = True
                run.update(status_detail=f"validate_artifacts failed; see {st.log}")
                continue
            fail("failed", f"stage {name!r} failed; see {st.log}")
            stopped = True
            break
        if stopped:
            continue

        # 3. Read the artifacts back. A damaged run must still leave a report.
        try:
            summary = summarize_run(
                run_dir, questions, cfg, stages, full_sizes.get(dataset), vllm_used=effective_backend == "vllm"
            )
        except Exception as e:  # noqa: BLE001 - report whatever went wrong, then move on
            fail("summary_error", f"could not read the artifacts back: {type(e).__name__}: {e}")
            continue
        run.update(summary)
        run["status"] = "invalid" if invalid else "ok"
        if invalid:
            run["estimate"] = None  # numbers from an invalid run are not extrapolated
        write_report(report, out_dir)

    report["disk_after"] = disk_snapshot(out_dir, measure_install)
    report["ok"] = bool(report["runs"]) and all(r["status"] == "ok" for r in report["runs"].values())
    write_report(report, out_dir)
    return report


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def _fmt_bytes(n: float | None) -> str:
    if n is None:
        return "-"
    sign = "-" if n < 0 else ""
    n = abs(n)
    for unit in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{sign}{int(n)} B" if unit == "B" else f"{sign}{n:.1f} {unit}"
        n /= 1024
    return f"{sign}{n:.1f} TB"


def _fmt_seconds(s: float | None) -> str:
    if s is None:
        return "-"
    if s < 120:
        return f"{s:.1f} s"
    if s < 7200:
        return f"{s / 60:.1f} min"
    return f"{s / 3600:.2f} h"


def _fmt_range(low: float | None, high: float | None) -> str:
    if low is None or high is None:
        return "-"
    return _fmt_seconds(low) if abs(high - low) < 1e-9 else f"{_fmt_seconds(low)} - {_fmt_seconds(high)}"


def _fmt(v: Any, pattern: str = "{}") -> str:
    return "-" if v is None else pattern.format(v)


def _fmt_peak(peak: int | None, start: int | None) -> str:
    """Peak in MiB, with the increase over the level when the stage started."""
    if peak is None:
        return "-"
    return f"{peak} MiB" if start is None else f"{peak} MiB (+{max(0, peak - start)})"


def _stage_table(stages: Sequence[dict[str, Any]], with_estimates: bool) -> list[str]:
    lines = [
        "| Stage | Wall | Timed compute | GPU at start / total | Peak GPU (+ over start) "
        "| Peak host RAM, system-wide (+ over start) | Est. full run (low - high) |",
        "|---|---|---|---|---|---|---|",
    ]
    for st in stages:
        status = " (skipped)" if st.get("skipped") else ("" if st["returncode"] == 0 else " (FAILED)")
        start = "-" if st.get("start_gpu_mib") is None else f"{st['start_gpu_mib']} / {st.get('gpu_total_mib')} MiB"
        est = (
            _fmt_range(st.get("estimated_full_seconds_low"), st.get("estimated_full_seconds_high"))
            if with_estimates
            else "withheld"
        )
        lines.append(
            f"| {st['name']}{status} | {_fmt_seconds(st['seconds'])} | {_fmt_seconds(st.get('compute_seconds'))} | "
            f"{start} | {_fmt_peak(st['peak_gpu_mib'], st.get('start_gpu_mib'))} | "
            f"{_fmt_peak(st['peak_ram_mib'], st.get('start_ram_mib'))} | {est} |"
        )
    return lines


def render_markdown(report: dict[str, Any]) -> str:
    env = report["environment"]
    before, after = report["disk_before"], report.get("disk_after")
    lines = [
        "# GPU pilot report",
        "",
        f"- Created: {report['created']}; --limit {report['limit']} questions per dataset",
        f"- Result: **{'OK' if report.get('ok') else 'NOT OK: see the run statuses below'}**",
        f"- GPUs (name, total MiB, used MiB, driver): {'; '.join(env['gpus']) if env['gpus'] else 'none detected'}",
        f"- CPUs: {env['cpu_count']}; host RAM: {_fmt(env['host_ram_total_mib'], '{} MiB')}",
        "- Packages: " + ", ".join(f"{k} {v}" for k, v in env["packages"].items() if v),
        "",
        "## Disk",
        "",
        "| | Before | After | Change |",
        "|---|---|---|---|",
    ]
    rows = [("Free disk", "disk_free_bytes"), (f"HF cache ({before['hf_cache']})", "hf_cache_bytes"), ("Pilot output", "pilot_output_bytes")]
    for label, key in rows:
        b = before[key]
        a = after[key] if after else None
        added = None if (a is None or b is None) else a - b
        lines.append(f"| {label} | {_fmt_bytes(b)} | {_fmt_bytes(a)} | {_fmt_bytes(added)} |")
    lines += [
        "",
        f"Disk size {_fmt_bytes(before['disk_total_bytes'])}. Install footprint: Python environment "
        f"({env['python_env']}) {_fmt_bytes(env['python_env_bytes'])}; model weights are in the HF cache "
        "(physical bytes, links counted once). Pilot output is the incremental data, runs and logs.",
        "",
    ]

    ok_runs = []
    for dataset, run in report["runs"].items():
        lines += [f"## {dataset}: {run['status']}", ""]
        if run.get("status_detail"):
            lines += [f"{run['status_detail']}", ""]
        for note in run.get("data_check", {}).get("notes", []):
            lines += [f"Note: {note}.", ""]
        if "num_questions" not in run:
            if run.get("stages"):
                lines += _stage_table(run["stages"], with_estimates=False) + [""]
                stage_warnings = [s["warning"] for s in run["stages"] if s.get("warning")]
                if stage_warnings:
                    lines += ["Warnings:", ""] + [f"- {w}" for w in stage_warnings] + [""]
            continue
        valid = run["status"] == "ok"
        p = run["prompt_tokens"]
        lines += [
            f"{run['num_questions']} pilot questions; full set {run['full_size']} (x{_fmt(run['scale'], '{:.1f}')}). "
            f"Prompt tokens: mean {p['mean']:.0f}, max {p['max']}; max + max_tokens = {p['max_plus_max_tokens']} "
            f"(max_model_len {p['max_model_len']}).",
            "",
        ]
        lines += _stage_table(run["stages"], with_estimates=valid)
        lines += [
            "",
            "| Samples | n | Mean tokens | p95 | Truncated | No `\\boxed{}` | Accuracy | Tokens/s |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for source, s in run["samples"].items():
            lines.append(
                f"| {source} | {s['num_samples']} | {s['mean_tokens']:.0f} | {s['p95_tokens']} | "
                f"{s['truncated_fraction']:.1%} | {s['no_answer_fraction']:.1%} | {s['accuracy']:.1%} | "
                f"{_fmt(s['tokens_per_second'], '{:.0f}')} |"
            )
        lines += ["", "| Artifact | Pilot size |", "|---|---|"]
        lines += [f"| {k} | {_fmt_bytes(v)} |" for k, v in run["artifact_bytes"].items()]
        lines += ["", f"Per question: {_fmt_bytes(run['artifact_bytes_per_question'])}."]
        est = run.get("estimate")
        if valid and est:
            ok_runs.append(dataset)
            lines.append(
                f"Estimated full run: **{_fmt_range(est['seconds_low'], est['seconds_high'])}**, "
                f"**{_fmt_bytes(est['artifact_bytes'])}** of artifacts."
            )
        else:
            lines.append("Estimates withheld: this run is not valid.")
        lines.append("")
        if run["warnings"]:
            lines += ["Warnings:", ""] + [f"- {w}" for w in run["warnings"]] + [""]

    lines += ["## Total", ""]
    if report.get("ok"):
        runs = [report["runs"][d] for d in ok_runs]
        low = sum(r["estimate"]["seconds_low"] for r in runs)
        high = sum(r["estimate"]["seconds_high"] for r in runs)
        size = sum(r["estimate"]["artifact_bytes"] for r in runs)
        lines += [
            f"- Datasets: {', '.join(ok_runs)}",
            f"- Estimated full-run time, stages run one after another: **{_fmt_range(low, high)}**",
            f"- Estimated artifacts: **{_fmt_bytes(size)}**, on top of the install footprint above",
        ]
    else:
        bad = [f"{d} ({r['status']})" for d, r in report["runs"].items() if r["status"] != "ok"]
        lines.append(f"- Withheld: not every run is ok ({', '.join(bad) or 'pilot incomplete'}).")
    lines += ["", f"Assumption: {report['assumption']}", ""]
    return "\n".join(lines)


def write_report(report: dict[str, Any], out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    with open(out_dir / "pilot_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=str)
        f.write("\n")
    (out_dir / "pilot_report.md").write_text(render_markdown(report), encoding="utf-8")
