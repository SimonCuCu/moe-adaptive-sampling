"""Question-level latency (design 7.4). Percentiles are taken over question totals.

How the numbers are made. The GPU timing script (`scripts/time_components.py`) times the pieces of one
question's work at batch size 1, in separate processes: the HF router prefill (+ scoring) and vLLM calls
for several batch sizes. This module combines those measured pieces, per question, at the number of
samples and the round sizes a method ACTUALLY used when replayed over the pool, adds them up, and only then
takes p50 / p95 over questions. Percentiles of the pieces are never added to each other.

The result is an ESTIMATE (`measured_end_to_end=False`). Two simplifications to keep in mind:
- a method's sampling rounds are priced with the time measured for a call of that batch size on that
  question; every round of the same size costs the same, and the generated text is not the pool's text;
- the router prefill is paid in series with sampling (the "sequential" number). The "ideal" number removes
  it, as if the router logits came for free from vLLM's own prefill. Reality is between the two.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path

import numpy as np

from ..types import PolicyDecision, QuestionTiming

LATENCY_DIR = "latency"
ROUTER_PREFILL_FILE = "router_prefill.jsonl"
VLLM_CALLS_FILE = "vllm_calls.jsonl"


def round_sizes(k: int, rounds: int, batch: int | None = None) -> list[int]:
    """Batch size of every sampling round of one question.

    A method that samples in rounds of `batch` (Adaptive-Consistency: step_size, ESC: window_size) and used
    `k` samples in `rounds` rounds has `rounds - 1` full rounds and one last, possibly partial, round.
    Single-round methods (fixed self-consistency, the router gate, one sample) are just `[k]`.
    """
    if k < 1 or rounds < 1:
        raise ValueError(f"k and rounds must be positive, got k={k}, rounds={rounds}")
    if rounds == 1:
        return [k]
    if batch is None or batch < 1:
        raise ValueError(f"a {rounds}-round question needs the per-round batch size to split k={k}")
    last = k - batch * (rounds - 1)
    if not 1 <= last <= batch:
        raise ValueError(f"k={k} cannot be split into {rounds} rounds of at most {batch}")
    return [batch] * (rounds - 1) + [last]


def question_timing_estimate(
    decision: PolicyDecision,
    measured: Mapping[str, object],
    include_router_prefill: bool = True,
    *,
    method: str = "",
    sizes: Sequence[int] | None = None,
) -> QuestionTiming:
    """Combine measured components at the actual chosen k / round sizes into a
    per-question total. Marked as an estimate (`measured_end_to_end=False`).

    `measured` holds, for this question:
      "router_prefill": seconds of the HF router prefill (batch size 1),
      "scoring", "decision": seconds, optional (default 0),
      "vllm": {batch_size: seconds} of one vLLM call that generates that many samples.
    `sizes` gives the batch size of every round; by default a single round of `decision.k`.
    Pass `include_router_prefill=False` for methods with no router work, and for the "ideal" number.
    """
    rounds_sizes = list(sizes) if sizes is not None else round_sizes(decision.k, decision.rounds)
    if any(b < 1 for b in rounds_sizes) or sum(rounds_sizes) != decision.k:
        raise ValueError(f"{decision.question_id}: round sizes {rounds_sizes} do not add up to k={decision.k}")
    vllm = {int(b): float(s) for b, s in (measured.get("vllm") or {}).items()}  # type: ignore[union-attr]
    missing = sorted({b for b in rounds_sizes if b not in vllm})
    if missing:
        raise ValueError(
            f"{decision.question_id}: no measured vLLM time for batch size(s) {missing}; measured sizes: {sorted(vllm)}"
        )
    if include_router_prefill:
        if "router_prefill" not in measured:
            raise ValueError(f"{decision.question_id}: no measured router prefill time")
        prefill = float(measured["router_prefill"])  # type: ignore[arg-type]
    else:
        prefill = 0.0
    scoring = float(measured.get("scoring", 0.0))  # type: ignore[arg-type]
    decide = float(measured.get("decision", 0.0))  # type: ignore[arg-type]
    rounds = [{"batch_size": b, "wall_seconds": vllm[b]} for b in rounds_sizes]
    total = prefill + scoring + decide + sum(r["wall_seconds"] for r in rounds)
    return QuestionTiming(
        question_id=decision.question_id,
        method=method,
        components={"router_prefill": prefill, "scoring": scoring, "decision": decide, "rounds": rounds},
        total_seconds=total,
        measured_end_to_end=False,
    )


def latency_summary(timings: Sequence[QuestionTiming], percentiles: Sequence[float] = (50, 95)) -> dict[str, float]:
    """n, mean and percentiles (default p50, p95) of the per-question TOTALS, in seconds.

    Percentiles use linear interpolation between the sorted totals. "measured_end_to_end" is 1.0 only
    if every timing came from a directly timed run; estimates and measurements are never mixed.
    """
    if not timings:
        raise ValueError("no timings to summarize")
    flags = {bool(t.measured_end_to_end) for t in timings}
    if len(flags) > 1:
        raise ValueError("cannot summarize a mix of estimated and measured end-to-end timings")
    bad = [p for p in percentiles if not 0 <= p <= 100]
    if bad:
        raise ValueError(f"percentiles must be between 0 and 100, got {bad}")
    totals = np.array([t.total_seconds for t in timings], dtype=np.float64)
    out = {"n": float(len(totals)), "mean": float(totals.mean())}
    for p in percentiles:
        out[f"p{p:g}"] = float(np.percentile(totals, p))
    out["measured_end_to_end"] = 1.0 if flags == {True} else 0.0
    return out


def method_latency(
    decisions: Mapping[str, PolicyDecision],
    measured: Mapping[str, Mapping[str, object]],
    *,
    method: str = "",
    batch: int | None = None,
    uses_router: bool = False,
    percentiles: Sequence[float] = (50, 95),
) -> dict:
    """Latency summary of one method over the questions that have both a decision and measurements.

    `batch` is the per-round batch size for multi-round methods (see `round_sizes`).
    Router methods get a "sequential" number (router prefill included) and an "ideal" one (prefill removed,
    scoring kept); methods with no router work get the same number for both.
    """
    qids = sorted(q for q in decisions if q in measured)
    if not qids:
        raise ValueError(f"{method or 'method'}: no question has both a decision and measured components")

    def build(include_prefill: bool) -> list[QuestionTiming]:
        timings = []
        for q in qids:
            m = measured[q] if uses_router else {"vllm": measured[q].get("vllm", {})}
            d = decisions[q]
            timings.append(
                question_timing_estimate(
                    d,
                    m,
                    include_router_prefill=include_prefill and uses_router,
                    method=method,
                    sizes=round_sizes(d.k, d.rounds, batch),
                )
            )
        return timings

    sequential = latency_summary(build(True), percentiles)
    ideal = latency_summary(build(False), percentiles) if uses_router else sequential
    return {"n_questions": len(qids), "sequential": sequential, "ideal": ideal}


def load_component_timings(run_dir: str | Path) -> dict[str, dict]:
    """Merge the two timing files of a run into {question_id: measured components}.

    Returns only questions that appear in both files; {} if either file is missing.
    """
    d = Path(run_dir) / LATENCY_DIR
    router_path, vllm_path = d / ROUTER_PREFILL_FILE, d / VLLM_CALLS_FILE
    if not router_path.exists() or not vllm_path.exists():
        return {}

    def rows(path: Path):
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    merged: dict[str, dict] = {}
    for r in rows(router_path):
        merged[r["question_id"]] = {
            "router_prefill": float(r["router_prefill_seconds"]),
            "scoring": float(r.get("scoring_seconds", 0.0)),
            "decision": 0.0,
            "vllm": {},
        }
    for r in rows(vllm_path):
        if r["question_id"] in merged:
            merged[r["question_id"]]["vllm"][int(r["batch_size"])] = float(r["wall_seconds"])
    return {q: m for q, m in merged.items() if m["vllm"]}
