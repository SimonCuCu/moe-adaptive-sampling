"""Stage runners: tokenize -> router extraction / sampling.

Integrity rules:

* Every stage writes its records plus a manifest that records the model/tokenizer
  identity and a SHA-1 digest of every output file. A manifest is the stage's
  completion marker: readers refuse artifacts without a matching manifest.
* Inputs are validated *before* anything is written: tokenized prompts and sample files
  must have been produced with the same model identity as the current config, and must
  match their own manifest digests.
* Outputs are staged and published atomically. New data is written to a temporary
  location; only after it is complete is the old completion marker removed and the new
  data + manifest moved into place. An interrupted run therefore leaves either the old
  complete artifact or no manifest, never an old manifest beside partial new data.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import os
import platform
import shutil
import subprocess
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import transformers

from ..config import ExperimentConfig
from ..io import TraceShardWriter, read_jsonl_with_sha1, read_manifest, write_jsonl, write_manifest
from ..keys import make_sample_key
from ..models.loading import base_provenance, load_hf_model, load_tokenizer
from ..types import GenerationResult, PromptRecord, SampleRecord, TokenizedPrompt
from .router_extractor import HFRouterExtractor
from .sampling.factory import build_sampling_backend
from .tokenize import tokenize_prompts

TOKENIZED_PROMPTS = "tokenized_prompts.jsonl"
TOKENIZED_MANIFEST = "tokenized_prompts.manifest.json"
PROMPT_TRACE_DIR = "router_traces"
RESPONSE_TRACE_DIR = "router_traces_response"
SAMPLES_DIR = "samples"
TRACE_MANIFEST = "manifest.json"

# Identity fields that must agree between every stage and the current model config.
BINDING_FIELDS = ("model_key", "model_source", "model_revision", "tokenizer_revision")


# --------------------------------------------------------------------------- #
# Helpers
# --------------------------------------------------------------------------- #


def _git_info() -> dict[str, Any]:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def file_sha1(path: str | Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _manifest(stage: str, cfg: ExperimentConfig, extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "stage": stage,
        "created_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "config": cfg.to_dict(),
        "provenance": base_provenance(cfg.model),
        "git": _git_info(),
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "transformers": transformers.__version__,
        },
        **extra,
    }


def check_binding(recorded: dict[str, Any], expected: dict[str, Any], what: str) -> None:
    """Raise if `recorded` provenance was produced by a different model or tokenizer."""
    mismatched = {k: (recorded.get(k), expected.get(k)) for k in BINDING_FIELDS if recorded.get(k) != expected.get(k)}
    if mismatched:
        raise ValueError(f"{what} was made with a different model/tokenizer (recorded, expected): {mismatched}")


def _check_resolved_commit(recorded: dict[str, Any], current: dict[str, Any], what: str) -> None:
    """Compare resolved Hub commits when both sides know theirs."""
    a, b = recorded.get("resolved_commit"), current.get("resolved_commit")
    if a is not None and b is not None and a != b:
        raise ValueError(f"{what} was made with checkpoint commit {a}, current model is {b}")


def _chunks(seq: Sequence, size: int):
    size = max(1, size)
    for i in range(0, len(seq), size):
        yield seq[i : i + size]


def _tmp(path: Path) -> Path:
    return path.with_name(f".{path.name}.tmp-{os.getpid()}")


def _publish_files(pairs: Sequence[tuple[Path, Path]], marker: Path) -> None:
    """Atomically replace files. `marker` (the old manifest) is invalidated first and the
    new manifest must be the last pair, so a crash never leaves a stale success marker."""
    marker.unlink(missing_ok=True)
    for tmp, final in pairs:
        os.replace(tmp, final)


def _publish_dir(staging: Path, final: Path) -> None:
    """Replace directory `final` with fully written `staging` (manifest included)."""
    if final.exists():
        backup = final.with_name(f".{final.name}.old-{os.getpid()}")
        final.rename(backup)
        staging.rename(final)
        shutil.rmtree(backup)
    else:
        staging.rename(final)


def _check_output_free(path: Path, overwrite: bool) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True (--overwrite) to replace it")


def _samples_manifest_path(samples_path: Path) -> Path:
    # samples/pool.jsonl -> samples/pool.manifest.json
    return samples_path.with_name(f"{samples_path.stem}.manifest.json")


# --------------------------------------------------------------------------- #
# Stage 0: tokenize
# --------------------------------------------------------------------------- #


def run_tokenize(cfg: ExperimentConfig, prompts_path: str | Path, overwrite: bool = False) -> Path:
    run_dir = Path(cfg.run_dir)
    out_path = run_dir / TOKENIZED_PROMPTS
    manifest_path = run_dir / TOKENIZED_MANIFEST
    _check_output_free(out_path, overwrite)
    _check_output_free(manifest_path, overwrite)

    prompts, prompts_sha1 = read_jsonl_with_sha1(prompts_path, PromptRecord)
    tokenizer = load_tokenizer(cfg.model)
    prov = base_provenance(cfg.model)
    tokenized = tokenize_prompts(prompts, tokenizer, cfg.tokenize, tokenizer_revision=prov["tokenizer_revision"])

    run_dir.mkdir(parents=True, exist_ok=True)
    tmp_out, tmp_manifest = _tmp(out_path), _tmp(manifest_path)
    try:
        write_jsonl(tmp_out, tokenized)
        payload = _manifest(
            "tokenize",
            cfg,
            {
                "input_prompts": {"path": str(prompts_path), "sha1": prompts_sha1},
                "output": {"path": TOKENIZED_PROMPTS, "sha1": file_sha1(tmp_out), "num_records": len(tokenized)},
            },
        )
        write_manifest(tmp_manifest, payload, overwrite=True)
        _publish_files([(tmp_out, out_path), (tmp_manifest, manifest_path)], marker=manifest_path)
    finally:
        tmp_out.unlink(missing_ok=True)
        tmp_manifest.unlink(missing_ok=True)
    return out_path


def load_tokenized_prompts_verified(cfg: ExperimentConfig) -> tuple[list[TokenizedPrompt], str]:
    """Load tokenized prompts bound to the current model config.

    Returns the prompts and the SHA-1 of exactly the bytes that were parsed. Stages
    record this digest as their input provenance instead of re-hashing the path later,
    so a concurrent re-tokenization cannot be misattributed.
    """
    run_dir = Path(cfg.run_dir)
    manifest_path = run_dir / TOKENIZED_MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing: tokenization did not complete")
    manifest = read_manifest(manifest_path)
    check_binding(manifest["provenance"], base_provenance(cfg.model), "tokenized prompts")
    path = run_dir / TOKENIZED_PROMPTS
    prompts, sha1 = read_jsonl_with_sha1(path, TokenizedPrompt)
    if sha1 != manifest["output"]["sha1"]:
        raise ValueError(f"{path} was modified after tokenization (sha1 mismatch with manifest)")
    for p in prompts:
        p.verify()
    return prompts, sha1


def load_tokenized_prompts(cfg: ExperimentConfig) -> list[TokenizedPrompt]:
    return load_tokenized_prompts_verified(cfg)[0]


# --------------------------------------------------------------------------- #
# Sample files as inputs (prompt+response traces, grading, ...)
# --------------------------------------------------------------------------- #


def load_generation_results_verified(
    cfg: ExperimentConfig,
    samples_path: str | Path,
    prompts: Sequence[TokenizedPrompt] | None = None,
    prompts_sha1: str | None = None,
) -> tuple[list[GenerationResult], str]:
    """Load a sample file after verifying it against its manifest and the current run.

    Checks: manifest exists and its digest matches the bytes parsed; the manifest, the
    backend and every record were produced with the current model identity; the samples
    were generated from the given tokenized prompts (`prompts` + their verified
    `prompts_sha1`, loaded here if omitted); every record's keys and prompt hashes are
    consistent with its parent question. Returns the records and the parsed bytes' SHA-1.
    """
    if (prompts is None) != (prompts_sha1 is None):
        raise ValueError("pass both prompts and prompts_sha1, or neither")
    if prompts is None:
        prompts, prompts_sha1 = load_tokenized_prompts_verified(cfg)
    samples_path = Path(samples_path)
    manifest_path = _samples_manifest_path(samples_path)
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing: sampling did not complete for {samples_path}")
    manifest = read_manifest(manifest_path)
    if manifest.get("stage") != "sampling":
        raise ValueError(f"{manifest_path} is not a sampling manifest")
    results, samples_sha1 = read_jsonl_with_sha1(samples_path, GenerationResult)
    if samples_sha1 != manifest["output"]["sha1"]:
        raise ValueError(f"{samples_path} was modified after sampling (sha1 mismatch with manifest)")

    expected = base_provenance(cfg.model)
    check_binding(manifest["provenance"], expected, f"{samples_path} (manifest)")
    check_binding(manifest["backend_provenance"], expected, f"{samples_path} (backend)")
    if manifest.get("tokenized_prompts_sha1") != prompts_sha1:
        raise ValueError(f"{samples_path} was generated from different tokenized prompts than this run's")

    by_qid = {p.question_id: p for p in prompts}
    source = manifest["which"]
    if len(results) != manifest["output"]["num_records"]:
        raise ValueError(f"{samples_path}: record count differs from manifest")
    seen: set[str] = set()
    for r in results:
        what = f"{samples_path}:{r.question_id}"
        check_binding(r.provenance, expected, what)
        if r.question_id in seen:
            raise ValueError(f"{what}: duplicate question")
        seen.add(r.question_id)
        if r.source != source:
            raise ValueError(f"{what}: source {r.source!r} != manifest {source!r}")
        p = by_qid.get(r.question_id)
        if p is None or r.prompt_ids_sha1 != p.prompt_ids_sha1:
            raise ValueError(f"{what}: prompt hash does not match the tokenized prompt")
        for i, s in enumerate(r.samples):
            if s.sample_key != make_sample_key(r.question_id, r.source, i):  # type: ignore[arg-type]
                raise ValueError(f"{what}: unexpected sample key {s.sample_key!r} at index {i}")
            if s.prompt_ids_sha1 != r.prompt_ids_sha1:
                raise ValueError(f"{what}: sample {s.sample_key} has a different prompt hash")
            if s.num_tokens != len(s.token_ids):
                raise ValueError(f"{what}: sample {s.sample_key} num_tokens != len(token_ids)")
    return results, samples_sha1


def load_generation_results(cfg: ExperimentConfig, samples_path: str | Path) -> list[GenerationResult]:
    return load_generation_results_verified(cfg, samples_path)[0]


# --------------------------------------------------------------------------- #
# Stage 1: router extraction (HF)
# --------------------------------------------------------------------------- #


def run_router_extraction(
    cfg: ExperimentConfig,
    responses_path: str | Path | None = None,
    overwrite: bool = False,
    extractor: HFRouterExtractor | None = None,
) -> Path:
    """Write prompt traces, or prompt+response traces when `responses_path` is given."""
    run_dir = Path(cfg.run_dir)
    out_dir = run_dir / (PROMPT_TRACE_DIR if responses_path is None else RESPONSE_TRACE_DIR)
    _check_output_free(out_dir, overwrite)

    # Validate all inputs before loading the model or writing anything.
    # Digests are captured from the exact bytes parsed here and carried to the manifest;
    # input paths are never re-hashed later.
    prompts, prompts_sha1 = load_tokenized_prompts_verified(cfg)
    results: list[GenerationResult] | None = None
    responses_sha1: str | None = None
    if responses_path is not None:
        results, responses_sha1 = load_generation_results_verified(cfg, responses_path, prompts, prompts_sha1)

    extractor = extractor or HFRouterExtractor(cfg.model, cfg.router)
    check_binding(extractor.provenance, base_provenance(cfg.model), "router extractor")
    responses: list[SampleRecord] | None = None
    if results is not None:
        for r in results:
            _check_resolved_commit(r.provenance, extractor.provenance, f"{responses_path}:{r.question_id}")
        responses = [s for r in results for s in r.samples]

    staging = out_dir.with_name(f".{out_dir.name}.staging-{os.getpid()}")
    if staging.exists():
        shutil.rmtree(staging)
    try:
        with TraceShardWriter(staging, cfg.router.shard_size, cfg.router.storage_dtype) as writer:
            if responses is None:
                for chunk in _chunks(prompts, cfg.chunk_size):
                    for trace in extractor.extract(chunk):
                        writer.add(trace)
            else:
                for chunk in _chunks(responses, cfg.chunk_size):
                    for trace in extractor.extract(prompts, responses=chunk):
                        writer.add(trace)
        files = {p.name: file_sha1(p) for p in sorted(staging.iterdir())}
        write_manifest(
            staging / TRACE_MANIFEST,
            _manifest(
                "router_extraction",
                cfg,
                {
                    "kind": "prompt" if responses_path is None else "prompt_response",
                    "responses": None
                    if responses_path is None
                    else {"path": str(responses_path), "sha1": responses_sha1},
                    "tokenized_prompts_sha1": prompts_sha1,
                    "extractor_provenance": extractor.provenance,
                    "num_traces": writer.num_written,
                    "output": {"files": files},
                },
            ),
        )
        _publish_dir(staging, out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return out_dir


def verify_trace_dir(trace_dir: str | Path, cfg: ExperimentConfig | None = None) -> dict[str, Any]:
    """Check a trace directory against its manifest digests (and model identity)."""
    trace_dir = Path(trace_dir)
    manifest_path = trace_dir / TRACE_MANIFEST
    if not manifest_path.exists():
        raise FileNotFoundError(f"{manifest_path} missing: router extraction did not complete")
    manifest = read_manifest(manifest_path)
    expected_files = manifest["output"]["files"]
    actual = {p.name for p in trace_dir.iterdir() if p.name != TRACE_MANIFEST}
    if actual != set(expected_files):
        raise ValueError(f"{trace_dir}: files differ from manifest: {sorted(actual ^ set(expected_files))}")
    for name, sha in expected_files.items():
        if file_sha1(trace_dir / name) != sha:
            raise ValueError(f"{trace_dir / name} was modified after extraction")
    if cfg is not None:
        # Also reject traces that are stale relative to the run's current inputs.
        check_binding(manifest["provenance"], base_provenance(cfg.model), str(trace_dir))
        _, current_prompts_sha1 = load_tokenized_prompts_verified(cfg)
        if manifest["tokenized_prompts_sha1"] != current_prompts_sha1:
            raise ValueError(f"{trace_dir} is stale: it was extracted from different tokenized prompts")
        responses = manifest.get("responses")
        if responses is not None:
            _, current_sha1 = load_generation_results_verified(cfg, responses["path"])
            if responses["sha1"] != current_sha1:
                raise ValueError(f"{trace_dir} is stale: {responses['path']} changed after extraction")
    return manifest


# --------------------------------------------------------------------------- #
# Stage 2: sampling (vLLM on GPU, HF on CPU)
# --------------------------------------------------------------------------- #


def run_sampling(cfg: ExperimentConfig, which: str = "pool", overwrite: bool = False, backend=None) -> Path:
    """Generate the sample pool (`which="pool"`) or the greedy answers (`which="greedy"`)."""
    if which not in ("pool", "greedy"):
        raise ValueError(f"which must be 'pool' or 'greedy', got {which!r}")
    params = cfg.pool if which == "pool" else cfg.greedy
    run_dir = Path(cfg.run_dir)
    out_path = run_dir / SAMPLES_DIR / f"{which}.jsonl"
    manifest_path = _samples_manifest_path(out_path)
    _check_output_free(out_path, overwrite)
    _check_output_free(manifest_path, overwrite)
    prompts, prompts_sha1 = load_tokenized_prompts_verified(cfg)

    if backend is None:
        loaded = load_hf_model(cfg.model) if cfg.sampling_backend.backend == "hf" else None
        backend = build_sampling_backend(cfg.model, cfg.sampling_backend, loaded=loaded)
    check_binding(backend.provenance, base_provenance(cfg.model), f"{backend.name} backend")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_out, tmp_manifest = _tmp(out_path), _tmp(manifest_path)
    try:
        tmp_out.write_text("")
        n = 0
        for chunk in _chunks(prompts, cfg.chunk_size):
            n += write_jsonl(tmp_out, backend.generate(chunk, params, source=which), append=True)
        write_manifest(
            tmp_manifest,
            _manifest(
                "sampling",
                cfg,
                {
                    "which": which,
                    "tokenized_prompts_sha1": prompts_sha1,
                    "backend_provenance": backend.provenance,
                    "output": {"path": f"{SAMPLES_DIR}/{which}.jsonl", "sha1": file_sha1(tmp_out), "num_records": n},
                },
            ),
            overwrite=True,
        )
        _publish_files([(tmp_out, out_path), (tmp_manifest, manifest_path)], marker=manifest_path)
    finally:
        tmp_out.unlink(missing_ok=True)
        tmp_manifest.unlink(missing_ok=True)
    return out_path
