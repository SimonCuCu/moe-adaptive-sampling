"""Paired bootstrap helpers (M5): known answers, coverage, reproducibility."""

from __future__ import annotations

import numpy as np
import pytest

from moe_adaptive_sampling.evaluation.bootstrap import (
    bootstrap_auroc,
    bootstrap_auroc_diff,
    bootstrap_mean,
    compare_group_gain,
    compare_to_random,
    compare_to_random_at_equal_tokens,
    expected_random,
    fast_auroc,
)


def _brute_force_auroc(scores, errors):
    pos = [s for s, e in zip(scores, errors) if e]
    neg = [s for s, e in zip(scores, errors) if not e]
    total = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return total / (len(pos) * len(neg))


def test_fast_auroc_matches_brute_force_with_ties():
    rng = np.random.default_rng(1)
    scores = np.round(rng.normal(size=120), 1)  # rounding makes plenty of ties
    errors = rng.random(120) < 0.4
    assert fast_auroc(scores, errors) == pytest.approx(_brute_force_auroc(scores, errors))


def test_fast_auroc_matches_metrics_auroc():
    from moe_adaptive_sampling.evaluation import auroc

    rng = np.random.default_rng(2)
    scores = np.round(rng.normal(size=80), 1).tolist()
    errors = (rng.random(80) < 0.5).tolist()
    assert fast_auroc(scores, errors) == pytest.approx(auroc(scores, errors))


def test_fast_auroc_edges():
    assert fast_auroc([0.1, 0.9], [False, True]) == 1.0
    assert fast_auroc([0.9, 0.1], [False, True]) == 0.0
    assert fast_auroc([0.5, 0.5], [False, True]) == 0.5
    assert np.isnan(fast_auroc([0.1, 0.2], [True, True]))  # no right answers: undefined


def test_bootstrap_mean_constant_values_give_a_point_interval():
    ci = bootstrap_mean([0.25] * 50, n_boot=200)
    assert (ci.estimate, ci.lo, ci.hi) == (0.25, 0.25, 0.25)
    zero = bootstrap_mean([0.0] * 50, n_boot=200)
    assert zero.p_value == 1.0 and not zero.excludes_null


def test_bootstrap_mean_covers_the_truth_and_excludes_zero():
    values = np.random.default_rng(3).normal(0.5, 1.0, size=400)
    ci = bootstrap_mean(values, n_boot=2000)
    assert ci.lo < 0.5 < ci.hi
    assert ci.lo > 0 and ci.excludes_null
    assert ci.n == 400 and ci.level == 0.95


def test_bootstrap_mean_noise_does_not_exclude_zero():
    values = np.random.default_rng(4).normal(0.0, 1.0, size=400)
    ci = bootstrap_mean(values, n_boot=2000)
    assert ci.lo < 0 < ci.hi
    assert not ci.excludes_null


def test_bootstrap_is_reproducible_and_seed_dependent():
    values = np.random.default_rng(5).normal(size=100)
    assert bootstrap_mean(values, n_boot=300, seed=7) == bootstrap_mean(values, n_boot=300, seed=7)
    assert bootstrap_mean(values, n_boot=300, seed=7) != bootstrap_mean(values, n_boot=300, seed=8)


def test_bootstrap_rejects_bad_arguments():
    with pytest.raises(ValueError):
        bootstrap_mean([], n_boot=10)
    with pytest.raises(ValueError):
        bootstrap_mean([1.0], n_boot=0)
    with pytest.raises(ValueError):
        bootstrap_mean([1.0], n_boot=10, level=1.5)
    with pytest.raises(ValueError):
        bootstrap_auroc([0.1, 0.2], [True], n_boot=10)


def test_bootstrap_auroc_perfect_and_useless_scores():
    errors = np.array([True, False] * 40)
    perfect = bootstrap_auroc(errors.astype(float), errors, n_boot=300)
    assert (perfect.lo, perfect.hi) == (1.0, 1.0)
    noise = np.random.default_rng(6).normal(size=400)
    useless = bootstrap_auroc(noise, np.random.default_rng(7).random(400) < 0.5, n_boot=500)
    assert useless.lo < 0.5 < useless.hi and not useless.excludes_null


def test_bootstrap_auroc_diff_of_a_score_with_itself_is_zero():
    rng = np.random.default_rng(8)
    s = rng.normal(size=100)
    e = rng.random(100) < 0.5
    ci = bootstrap_auroc_diff(s, s, e, n_boot=200)
    assert (ci.estimate, ci.lo, ci.hi) == (0.0, 0.0, 0.0)


def test_bootstrap_auroc_diff_detects_a_clearly_better_score():
    rng = np.random.default_rng(9)
    e = rng.random(300) < 0.5
    good = e + rng.normal(0, 0.3, size=300)  # strongly related to the errors
    bad = rng.normal(size=300)  # unrelated
    ci = bootstrap_auroc_diff(good, bad, e, n_boot=500)
    assert ci.estimate > 0.3 and ci.lo > 0 and ci.excludes_null


def test_expected_random_formula():
    out = expected_random([0, 0, 1, 1], [1, 0, 1, 1], frac=0.25)
    assert out.tolist() == pytest.approx([0.25, 0.0, 1.0, 1.0])
    with pytest.raises(ValueError):
        expected_random([1], [1, 2], 0.5)


def _per_question(correct, tokens, k):
    return {f"q{i}": {"correct": bool(c), "tokens": t, "k": kk} for i, (c, t, kk) in enumerate(zip(correct, tokens, k))}


def test_compare_to_random_hand_computed():
    # 4 questions; 3 samples only help q0. The gate picks exactly q0.
    one = _per_question([0, 0, 1, 1], [10] * 4, [1] * 4)
    full = _per_question([1, 0, 1, 1], [30] * 4, [3] * 4)
    gate = _per_question([1, 0, 1, 1], [30, 10, 10, 10], [3, 1, 1, 1])
    out = compare_to_random(gate, one, full, n_boot=100)
    assert out["frac_sampled_more"] == 0.25
    assert out["mean_k"] == pytest.approx(1.5)
    assert out["gate_accuracy"] == pytest.approx(0.75)
    assert out["random_accuracy"] == pytest.approx(0.5625)
    assert out["delta_accuracy"].estimate == pytest.approx(0.1875)
    assert out["delta_tokens"].estimate == pytest.approx(0.0)  # same average budget by construction


def test_compare_to_random_oracle_beats_random_but_a_random_gate_does_not():
    rng = np.random.default_rng(10)
    n = 400
    one_c = rng.random(n) < 0.3
    helped = (rng.random(n) < 0.4) & ~one_c  # these questions are fixed by extra samples
    full_c = one_c | helped
    one = _per_question(one_c, [100] * n, [1] * n)
    full = _per_question(full_c, [500] * n, [5] * n)

    def run_gate(selected):
        correct = np.where(selected, full_c, one_c)
        return _per_question(correct, np.where(selected, 500, 100), np.where(selected, 5, 1))

    oracle = compare_to_random(run_gate(helped), one, full, n_boot=500)
    assert oracle["delta_accuracy"].lo > 0 and oracle["delta_accuracy"].excludes_null

    picked = rng.random(n) < helped.mean()  # same budget, chosen without looking at the answers
    blind = compare_to_random(run_gate(picked), one, full, n_boot=500)
    assert blind["delta_accuracy"].lo < 0 < blind["delta_accuracy"].hi


def test_compare_to_random_needs_matching_questions():
    one = _per_question([0], [10], [1])
    gate = {"other": {"correct": True, "tokens": 10, "k": 1}}
    with pytest.raises(ValueError, match="missing"):
        compare_to_random(gate, one, one, n_boot=10)


def test_equal_tokens_matches_sample_comparison_when_costs_are_uniform():
    one = _per_question([0, 0, 1, 1], [10] * 4, [1] * 4)
    full = _per_question([1, 0, 1, 1], [30] * 4, [3] * 4)
    gate = _per_question([1, 0, 1, 1], [30, 10, 10, 10], [3, 1, 1, 1])
    out = compare_to_random_at_equal_tokens(gate, one, full, n_boot=100)
    assert out["mean_tokens"] == pytest.approx(15)
    assert out["matched_frac"] == pytest.approx(0.25)
    assert out["random_accuracy"] == pytest.approx(0.5625)
    assert out["delta_accuracy"].estimate == pytest.approx(0.1875)
    assert not out["out_of_range"]


def test_equal_tokens_gate_that_picks_cheap_questions_is_compared_to_a_cheaper_random():
    # q0 is helped by extra samples and its k-sample run costs no extra tokens; q2, q3 are expensive.
    one = _per_question([0, 0, 1, 1], [10] * 4, [1] * 4)
    full = _per_question([1, 0, 1, 1], [10, 10, 50, 50], [3] * 4)
    gate = _per_question([1, 0, 1, 1], [10] * 4, [3, 1, 1, 1])
    same_samples = compare_to_random(gate, one, full, n_boot=100)
    same_tokens = compare_to_random_at_equal_tokens(gate, one, full, n_boot=100)
    assert same_tokens["mean_tokens"] == pytest.approx(10)
    assert same_tokens["matched_frac"] == pytest.approx(0.0)  # random may not spend anything extra
    assert same_tokens["random_accuracy"] == pytest.approx(0.5)
    assert same_tokens["delta_accuracy"].estimate == pytest.approx(0.25)
    assert same_tokens["delta_accuracy"].estimate > same_samples["delta_accuracy"].estimate


def test_equal_tokens_flags_a_cost_random_cannot_reach():
    one = _per_question([0, 1], [10, 10], [1, 1])
    full = _per_question([1, 1], [30, 30], [3, 3])
    cheap = _per_question([0, 1], [5, 5], [1, 1])  # cheaper than even 1 sample each
    out = compare_to_random_at_equal_tokens(cheap, one, full, n_boot=50)
    assert out["out_of_range"] and out["matched_frac"] == 0.0


def test_equal_tokens_blind_gate_is_not_better_than_random():
    rng = np.random.default_rng(11)
    n = 600
    c1 = rng.random(n) < 0.3
    ck = c1 | ((rng.random(n) < 0.3) & ~c1)
    t1 = rng.integers(50, 150, size=n)
    tk = t1 * 5
    one, full = _per_question(c1, t1, [1] * n), _per_question(ck, tk, [5] * n)
    picked = rng.random(n) < 0.3  # chosen without looking at anything
    gate = _per_question(np.where(picked, ck, c1), np.where(picked, tk, t1), np.where(picked, 5, 1))
    out = compare_to_random_at_equal_tokens(gate, one, full, n_boot=500)
    assert out["delta_accuracy"].lo < 0 < out["delta_accuracy"].hi


def test_equal_tokens_rejects_degenerate_costs_and_missing_questions():
    same = _per_question([0, 1], [10, 10], [1, 1])
    with pytest.raises(ValueError, match="cannot match"):
        compare_to_random_at_equal_tokens(same, same, same, n_boot=10)
    with pytest.raises(ValueError, match="missing"):
        compare_to_random_at_equal_tokens({"zzz": {"correct": True, "tokens": 1, "k": 1}}, same, same, n_boot=10)


def test_group_gain_hand_computed():
    group = [True, True, False, False]
    out = compare_group_gain(group, [0, 0, 1, 1], [1, 1, 1, 0], n_boot=100)
    assert (out["n_high"], out["n_low"]) == (2, 2)
    assert out["gain_high"].estimate == pytest.approx(1.0)
    assert out["gain_low"].estimate == pytest.approx(-0.5)
    assert out["gain_diff"].estimate == pytest.approx(1.5)


def test_group_gain_empty_group_gives_nan_not_an_error():
    out = compare_group_gain([False, False, False], [0, 1, 0], [1, 1, 0], n_boot=50)
    assert out["n_high"] == 0
    assert np.isnan(out["gain_high"].estimate) and np.isnan(out["gain_diff"].estimate)
    assert out["gain_low"].estimate == pytest.approx(1 / 3 - 0.0)  # (1 + 0 + 0) / 3


def test_group_gain_detects_a_group_that_benefits_and_ignores_a_blind_one():
    rng = np.random.default_rng(12)
    n = 600
    c1 = rng.random(n) < 0.3
    helped = (rng.random(n) < 0.4) & ~c1
    ck = c1 | helped
    informative = compare_group_gain(helped | (rng.random(n) < 0.1), c1, ck, n_boot=500)
    assert informative["gain_diff"].lo > 0
    blind = compare_group_gain(rng.random(n) < 0.5, c1, ck, n_boot=500)
    assert blind["gain_diff"].lo < 0 < blind["gain_diff"].hi


def test_group_gain_rejects_mismatched_lengths():
    with pytest.raises(ValueError):
        compare_group_gain([True], [0, 1], [1, 1], n_boot=10)
