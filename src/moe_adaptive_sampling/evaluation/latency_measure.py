"""Time the pieces of per-question latency on the GPU (design 7.4). Needs a GPU for real numbers.

Two stages, run in SEPARATE processes, one after the other, on an otherwise idle GPU of the same type:
  router: HF router prefill (batch size 1, `torch.cuda.synchronize()` around it, as the extractor already
          does) and the time to compute S(q) from the trace;
  vllm:   wall-clock of one vLLM call per question for each batch size n, i.e. generating n samples of
          that prompt in one call (batch of 1 prompt, prefix caching off).
Both discard warm-up requests first. `evaluation.latency` combines the two files per question.
"""

from __future__ import annotations

import dataclasses
import json
import statistics
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from ..io import ensure_writable, read_jsonl, write_jsonl
from .latency import LATENCY_DIR, ROUTER_PREFILL_FILE, VLLM_CALLS_FILE

DEFAULT_BATCH_SIZES = (1, 3, 5, 10, 20)  # fixed SC k in {3,5,10,20}, AC rounds of 1, ESC rounds of 5, gate k=10
DEFAULT_WARMUP = {"router": 3, "vllm": 2}
DEFAULT_REPEATS = {"router": 5, "vllm": 1}


def measure_router_components(
    extractor: Any,
    prompts: Sequence[Any],
    score: Callable[[Any], Any],
    warmup: int = 3,
    repeats: int = 5,
) -> list[dict]:
    """Per prompt: median router prefill seconds (batch size 1) and median scoring seconds.

    `extractor.extract([prompt])` must return one trace whose `timing["prefill_seconds"]` is synchronized.
    The first `warmup` prompts are run once beforehand and their warm-up timings are thrown away.
    """
    if not prompts:
        raise ValueError("no prompts to time")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    for p in list(prompts)[: max(0, warmup)]:
        extractor.extract([p])
    rows = []
    for p in prompts:
        prefill, scoring = [], []
        for _ in range(repeats):
            trace = extractor.extract([p])[0]
            prefill.append(float(trace.timing["prefill_seconds"]))
            t0 = time.perf_counter()
            score(trace)
            scoring.append(time.perf_counter() - t0)
        rows.append(
            {
                "question_id": p.question_id,
                "prompt_len": len(p.prompt_token_ids),
                "router_prefill_seconds": statistics.median(prefill),
                "scoring_seconds": statistics.median(scoring),
                "repeats": repeats,
            }
        )
    return rows


def measure_sampling_calls(
    backend: Any,
    prompts: Sequence[Any],
    params: Any,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    warmup: int = 2,
    repeats: int = 1,
) -> list[dict]:
    """Per prompt and batch size n: median wall seconds of one call that generates n samples.

    `params` are the pool sampling parameters (temperature > 0); only `n` is changed.
    Warm-up calls (every batch size, on the first `warmup` prompts) are not recorded.
    """
    if not prompts:
        raise ValueError("no prompts to time")
    if repeats < 1:
        raise ValueError("repeats must be at least 1")
    sizes = sorted({int(b) for b in batch_sizes})
    if not sizes or sizes[0] < 1:
        raise ValueError(f"batch sizes must be positive, got {list(batch_sizes)}")
    for p in list(prompts)[: max(0, warmup)]:
        for b in sizes:
            backend.generate([p], dataclasses.replace(params, n=b), source="pool")
    rows = []
    for p in prompts:
        for b in sizes:
            walls, generated = [], 0
            for _ in range(repeats):
                result = backend.generate([p], dataclasses.replace(params, n=b), source="pool")[0]
                walls.append(float(result.timing["wall_seconds"]))
                generated = sum(s.num_tokens for s in result.samples)
            rows.append(
                {
                    "question_id": p.question_id,
                    "batch_size": b,
                    "wall_seconds": statistics.median(walls),
                    "generated_tokens": generated,
                    "repeats": repeats,
                }
            )
    return rows


def select_prompts(prompts: Sequence[Any], questions: Sequence[dict] | None = None, limit: int | None = 100) -> list:
    """Keep only test-split questions (when `questions` is given), then the first `limit` of them."""
    chosen = list(prompts)
    if questions is not None:
        test_ids = {q["question_id"] for q in questions if q.get("split") == "test"}
        chosen = [p for p in chosen if p.question_id in test_ids]
    return chosen[:limit] if limit else chosen


def _gpu_name() -> str | None:
    try:
        import torch

        return torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception:  # noqa: BLE001 - provenance only
        return None


def run_latency_stage(
    cfg: Any,
    stage: str,
    *,
    questions_path: str | Path | None = None,
    limit: int | None = 100,
    warmup: int | None = None,
    repeats: int | None = None,
    batch_sizes: Sequence[int] = DEFAULT_BATCH_SIZES,
    skip_leading_tokens: int = 6,
    overwrite: bool = False,
    extractor: Any | None = None,
    backend: Any | None = None,
) -> Path:
    """Run one timing stage for the experiment in `cfg`; writes `<run_dir>/latency/<file>` (+ `.meta.json`)."""
    if stage not in ("router", "vllm"):
        raise ValueError(f"stage must be 'router' or 'vllm', got {stage!r}")
    from ..inference import pipeline

    warmup = DEFAULT_WARMUP[stage] if warmup is None else warmup
    repeats = DEFAULT_REPEATS[stage] if repeats is None else repeats
    all_prompts, prompts_sha1 = pipeline.load_tokenized_prompts_verified(cfg)
    questions = read_jsonl(questions_path) if questions_path else None
    prompts = select_prompts(all_prompts, questions, limit)
    if not prompts:
        raise ValueError("no prompts selected (are there test-split questions in --questions?)")

    out_path = Path(cfg.run_dir) / LATENCY_DIR / (ROUTER_PREFILL_FILE if stage == "router" else VLLM_CALLS_FILE)
    ensure_writable(out_path, overwrite)

    if stage == "router":
        from ..inference.router_extractor import HFRouterExtractor
        from ..uncertainty import RouterScoreConfig, router_uncertainty_score

        extractor = extractor or HFRouterExtractor(
            cfg.model, dataclasses.replace(cfg.router, batch_size=1, lm_stats=False)
        )
        score_cfg = RouterScoreConfig(skip_leading_tokens=skip_leading_tokens)
        rows = measure_router_components(
            extractor, prompts, lambda t: router_uncertainty_score(t, score_cfg), warmup, repeats
        )
        provenance = extractor.provenance
    else:
        if cfg.sampling_backend.backend == "vllm" and cfg.sampling_backend.vllm.enable_prefix_caching:
            raise ValueError("prefix caching must be off for latency numbers (design 7.4)")
        owned = backend is None
        if owned:
            from ..inference.sampling.factory import build_sampling_backend

            backend = build_sampling_backend(cfg.model, cfg.sampling_backend)
        try:
            rows = measure_sampling_calls(backend, prompts, cfg.pool, batch_sizes, warmup, repeats)
            provenance = backend.provenance
        finally:
            if owned:
                backend.close()

    write_jsonl(out_path, rows)
    meta = {
        "stage": stage,
        "num_questions": len(prompts),
        "question_ids": [p.question_id for p in prompts],
        "warmup": warmup,
        "repeats": repeats,
        "batch_sizes": sorted({int(b) for b in batch_sizes}) if stage == "vllm" else None,
        "skip_leading_tokens": skip_leading_tokens if stage == "router" else None,
        "tokenized_prompts_sha1": prompts_sha1,
        "provenance": provenance,
        "gpu": _gpu_name(),
        "note": "batch size 1, own process, warmed; combine with evaluation.latency (an estimate, design 7.4)",
    }
    out_path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=2, default=str), encoding="utf-8")
    return out_path
