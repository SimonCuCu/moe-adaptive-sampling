"""Latency combiner and timing helpers (design 7.4): hand-computed totals, percentiles over totals, fakes for the GPU parts."""

from __future__ import annotations

import dataclasses
from types import SimpleNamespace

import pytest

from moe_adaptive_sampling.evaluation.latency import (
    LATENCY_DIR,
    ROUTER_PREFILL_FILE,
    VLLM_CALLS_FILE,
    latency_summary,
    load_component_timings,
    method_latency,
    question_timing_estimate,
    round_sizes,
)
from moe_adaptive_sampling.evaluation.latency_measure import (
    measure_router_components,
    measure_sampling_calls,
    select_prompts,
)
from moe_adaptive_sampling.types import PolicyDecision, QuestionTiming


def D(qid="q", k=1, rounds=1):
    return PolicyDecision(qid, k, rounds)


# ---------------------------------------------------------------- round sizes


def test_round_sizes_single_and_multi_round():
    assert round_sizes(5, 1) == [5]
    assert round_sizes(1, 1, batch=1) == [1]
    assert round_sizes(4, 4, batch=1) == [1, 1, 1, 1]  # Adaptive-Consistency, step 1
    assert round_sizes(12, 3, batch=5) == [5, 5, 2]  # ESC, window 5, final partial round
    assert round_sizes(10, 2, batch=5) == [5, 5]


def test_round_sizes_rejects_inconsistent_inputs():
    with pytest.raises(ValueError, match="per-round batch size"):
        round_sizes(6, 2)  # two rounds but no batch size: ambiguous
    with pytest.raises(ValueError, match="cannot be split"):
        round_sizes(20, 2, batch=5)
    with pytest.raises(ValueError, match="cannot be split"):
        round_sizes(5, 3, batch=5)
    with pytest.raises(ValueError):
        round_sizes(0, 1)


# ---------------------------------------------------------------- one question


MEASURED = {"router_prefill": 0.10, "scoring": 0.01, "decision": 0.001, "vllm": {1: 0.5, 5: 2.0}}


def test_estimate_single_round_hand_computed():
    t = question_timing_estimate(D("q1", k=5), MEASURED, method="gate")
    assert t.total_seconds == pytest.approx(0.10 + 0.01 + 0.001 + 2.0)
    assert t.components["rounds"] == [{"batch_size": 5, "wall_seconds": 2.0}]
    assert (t.question_id, t.method, t.measured_end_to_end) == ("q1", "gate", False)  # always an estimate


def test_estimate_without_router_prefill_keeps_scoring():
    t = question_timing_estimate(D(k=5), MEASURED, include_router_prefill=False)
    assert t.components["router_prefill"] == 0.0
    assert t.total_seconds == pytest.approx(0.01 + 0.001 + 2.0)


def test_estimate_multi_round_sums_every_round():
    t = question_timing_estimate(D(k=3, rounds=3), {"vllm": {1: 0.5}}, include_router_prefill=False, sizes=[1, 1, 1])
    assert t.total_seconds == pytest.approx(1.5)
    assert len(t.components["rounds"]) == 3


def test_estimate_accepts_json_style_string_batch_sizes():
    t = question_timing_estimate(D(k=5), {"router_prefill": 0.1, "vllm": {"5": 2.0}})
    assert t.total_seconds == pytest.approx(2.1)


def test_estimate_errors_are_specific():
    with pytest.raises(ValueError, match=r"batch size\(s\) \[10\]"):
        question_timing_estimate(D("qx", k=10), MEASURED)
    with pytest.raises(ValueError, match="router prefill"):
        question_timing_estimate(D(k=1), {"vllm": {1: 0.5}})
    with pytest.raises(ValueError, match="do not add up"):
        question_timing_estimate(D(k=5), MEASURED, sizes=[1, 1])
    with pytest.raises(ValueError, match="per-round batch size"):
        question_timing_estimate(D(k=3, rounds=3), MEASURED)  # multi-round without sizes


# ---------------------------------------------------------------- summary


def _t(total, measured=False):
    return QuestionTiming("q", "m", {}, total, measured_end_to_end=measured)


def test_summary_percentiles_are_over_question_totals_not_summed_components():
    # Question A: slow prefill, fast sampling. Question B: the reverse. Both total 11 s.
    a = question_timing_estimate(D("A", k=1), {"router_prefill": 10.0, "vllm": {1: 1.0}})
    b = question_timing_estimate(D("B", k=1), {"router_prefill": 1.0, "vllm": {1: 10.0}})
    s = latency_summary([a, b])
    assert s["p50"] == pytest.approx(11.0) and s["p95"] == pytest.approx(11.0)
    # Adding the component p95s (about 9.55 + 9.55) would claim 19.1 s; that number is never produced.
    assert s["mean"] == pytest.approx(11.0) and s["n"] == 2.0 and s["measured_end_to_end"] == 0.0


def test_summary_percentiles_and_custom_levels():
    s = latency_summary([_t(x) for x in [1, 2, 3, 4, 100]], percentiles=(50, 90, 99.5))
    assert s["p50"] == pytest.approx(3.0)
    assert s["p90"] == pytest.approx(61.6)  # position 0.9 * 4 = 3.6: 4 + 0.6 * (100 - 4)
    assert "p99.5" in s


def test_summary_flags_and_errors():
    assert latency_summary([_t(1.0, measured=True), _t(2.0, measured=True)])["measured_end_to_end"] == 1.0
    with pytest.raises(ValueError, match="mix"):
        latency_summary([_t(1.0, True), _t(2.0, False)])
    with pytest.raises(ValueError, match="no timings"):
        latency_summary([])
    with pytest.raises(ValueError, match="between 0 and 100"):
        latency_summary([_t(1.0)], percentiles=(120,))


# ---------------------------------------------------------------- one method


def _measured(prefill, v1, v5):
    return {"router_prefill": prefill, "scoring": 0.0, "decision": 0.0, "vllm": {1: v1, 5: v5}}


def test_method_latency_router_method_has_sequential_above_ideal():
    decisions = {"a": D("a", 5), "b": D("b", 1), "c": D("c", 5)}
    measured = {q: _measured(0.2, 0.5, 2.0) for q in decisions}
    out = method_latency(decisions, measured, method="gate", uses_router=True)
    assert out["n_questions"] == 3
    assert out["sequential"]["mean"] == pytest.approx((2.2 + 0.7 + 2.2) / 3)
    assert out["ideal"]["mean"] == pytest.approx((2.0 + 0.5 + 2.0) / 3)
    assert out["sequential"]["p50"] > out["ideal"]["p50"]


def test_method_latency_without_router_work_ignores_router_components():
    decisions = {"a": D("a", 5), "b": D("b", 5)}
    measured = {q: _measured(9.0, 0.5, 2.0) for q in decisions}
    out = method_latency(decisions, measured, method="fixed SC k=5")
    assert out["sequential"]["mean"] == pytest.approx(2.0)
    assert out["ideal"] == out["sequential"]


def test_method_latency_adaptive_rounds_use_the_per_round_batch():
    decisions = {"a": D("a", 3, 3), "b": D("b", 1, 1)}
    measured = {q: _measured(0.0, 0.5, 2.0) for q in decisions}
    out = method_latency(decisions, measured, method="AC", batch=1)
    assert out["sequential"]["mean"] == pytest.approx((1.5 + 0.5) / 2)


def test_method_latency_uses_only_questions_with_measurements():
    decisions = {"a": D("a", 1), "b": D("b", 1)}
    out = method_latency(decisions, {"a": _measured(0.0, 0.5, 2.0)}, method="m")
    assert out["n_questions"] == 1
    with pytest.raises(ValueError, match="no question has both"):
        method_latency(decisions, {}, method="m")


# ---------------------------------------------------------------- files


def test_load_component_timings_merges_both_files(tmp_path):
    import json

    d = tmp_path / LATENCY_DIR
    d.mkdir()
    (d / ROUTER_PREFILL_FILE).write_text(
        "\n".join(json.dumps({"question_id": q, "router_prefill_seconds": 0.1, "scoring_seconds": 0.01}) for q in ["a", "b"])
    )
    (d / VLLM_CALLS_FILE).write_text(
        "\n".join(json.dumps({"question_id": "a", "batch_size": b, "wall_seconds": 0.5 * b}) for b in [1, 5])
    )
    merged = load_component_timings(tmp_path)
    assert set(merged) == {"a"}  # "b" has no vLLM timings
    assert merged["a"] == {"router_prefill": 0.1, "scoring": 0.01, "decision": 0.0, "vllm": {1: 0.5, 5: 2.5}}
    assert load_component_timings(tmp_path / "nowhere") == {}


# ---------------------------------------------------------------- timing helpers with fakes


def _prompt(qid, n=4):
    return SimpleNamespace(question_id=qid, prompt_token_ids=list(range(n)))


class FakeExtractor:
    def __init__(self):
        self.calls = []

    def extract(self, prompts):
        self.calls.append([p.question_id for p in prompts])
        return [SimpleNamespace(timing={"prefill_seconds": 0.25}) for _ in prompts]


def test_measure_router_components_batch_one_and_discards_warmup():
    ex, scored = FakeExtractor(), []
    prompts = [_prompt("a", 3), _prompt("b", 5)]
    rows = measure_router_components(ex, prompts, scored.append, warmup=1, repeats=2)
    assert all(len(c) == 1 for c in ex.calls)  # always batch size 1
    assert len(ex.calls) == 1 + 2 * 2  # 1 warm-up call + 2 prompts x 2 repeats
    assert len(scored) == 4  # scoring is not run for warm-up
    assert [r["question_id"] for r in rows] == ["a", "b"] and [r["prompt_len"] for r in rows] == [3, 5]
    assert all(r["router_prefill_seconds"] == 0.25 and r["scoring_seconds"] >= 0 for r in rows)


class FakeBackend:
    def __init__(self):
        self.calls = []

    def generate(self, prompts, params, source):
        assert len(prompts) == 1 and source == "pool"
        self.calls.append(params.n)
        return [SimpleNamespace(timing={"wall_seconds": 0.1 * params.n}, samples=[SimpleNamespace(num_tokens=7)] * params.n)]


@dataclasses.dataclass
class FakeParams:
    n: int = 20
    temperature: float = 0.7


def test_measure_sampling_calls_one_row_per_question_and_batch_size():
    be = FakeBackend()
    rows = measure_sampling_calls(be, [_prompt("a"), _prompt("b")], FakeParams(), batch_sizes=(5, 1, 5), warmup=1, repeats=1)
    assert len(be.calls) == 1 * 2 + 2 * 2  # warm-up: 1 prompt x 2 sizes; timed: 2 prompts x 2 sizes
    assert [(r["question_id"], r["batch_size"]) for r in rows] == [("a", 1), ("a", 5), ("b", 1), ("b", 5)]
    assert rows[1]["wall_seconds"] == pytest.approx(0.5) and rows[1]["generated_tokens"] == 35


def test_measure_helpers_reject_bad_input():
    with pytest.raises(ValueError):
        measure_router_components(FakeExtractor(), [], lambda t: None)
    with pytest.raises(ValueError):
        measure_sampling_calls(FakeBackend(), [_prompt("a")], FakeParams(), batch_sizes=(0,))
    with pytest.raises(ValueError):
        measure_sampling_calls(FakeBackend(), [_prompt("a")], FakeParams(), repeats=0)


def test_select_prompts_keeps_test_split_then_limits():
    prompts = [_prompt(f"q{i}") for i in range(6)]
    questions = [{"question_id": f"q{i}", "split": "test" if i % 2 else "calibration"} for i in range(6)]
    assert [p.question_id for p in select_prompts(prompts, questions, limit=2)] == ["q1", "q3"]
    assert len(select_prompts(prompts, None, limit=None)) == 6
