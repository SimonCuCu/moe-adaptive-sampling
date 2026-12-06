"""Paired bootstrap confidence intervals over the test questions (M5).

Every number in the results table is an average over a few hundred test questions, so a
0.4-point accuracy gap between two methods can easily be noise. The bootstrap asks: if we
had drawn a different set of questions from the same population, how much would that gap
move?  Recipe: resample the test questions WITH replacement, recompute the number, repeat
thousands of times, and read the 2.5th and 97.5th percentiles as a 95% interval.

"Paired" means both methods are scored on the SAME resampled questions, so question
difficulty cancels out and only the difference between the methods is left.

What this does NOT capture: the noise in the threshold (picked on the small calibration
split), the choice of which 20 samples are in the pool, and the specific random draw of
the random baseline (that last one is removed on purpose, see `compare_to_random`).

Only numpy is needed; nothing here touches the GPU.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass

import numpy as np

_CHUNK = 500  # resamples per block, keeps the index matrix small in memory


@dataclass(frozen=True)
class BootstrapCI:
    """A point estimate with its bootstrap interval."""

    estimate: float
    lo: float
    hi: float
    n: int  # number of questions resampled
    level: float  # e.g. 0.95
    p_value: float  # two-sided bootstrap p-value against `null` (0 for differences, 0.5 for AUROC)

    @property
    def excludes_null(self) -> bool:
        """True if the interval does not contain the null value (about p < 1 - level)."""
        return self.p_value < 1.0 - self.level

    def to_dict(self) -> dict[str, float]:
        return asdict(self)


def _summarize(estimate: float, boots: np.ndarray, n: int, level: float, null: float) -> BootstrapCI:
    boots = boots[~np.isnan(boots)]
    if len(boots) == 0:
        return BootstrapCI(float("nan"), float("nan"), float("nan"), n, level, float("nan"))
    lo, hi = np.percentile(boots, [100 * (1 - level) / 2, 100 * (1 + level) / 2])
    # Share of resamples on each side of the null; +1 so the p-value is never exactly 0.
    below = int((boots <= null).sum())
    above = int((boots >= null).sum())
    p = min(1.0, 2.0 * (min(below, above) + 1) / (len(boots) + 1))
    return BootstrapCI(float(estimate), float(lo), float(hi), n, level, p)


def _check(n_boot: int, level: float) -> None:
    if n_boot < 1:
        raise ValueError("n_boot must be at least 1")
    if not 0.0 < level < 1.0:
        raise ValueError("level must be between 0 and 1")


def bootstrap_mean(
    values: Sequence[float], n_boot: int = 5000, seed: int = 0, level: float = 0.95, null: float = 0.0
) -> BootstrapCI:
    """Interval for the mean of per-question `values` (e.g. a per-question accuracy difference)."""
    _check(n_boot, level)
    v = np.asarray(values, dtype=np.float64)
    n = len(v)
    if n == 0:
        raise ValueError("no questions to resample")
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        stop = min(start + _CHUNK, n_boot)
        boots[start:stop] = v[rng.integers(0, n, size=(stop - start, n))].mean(axis=1)
    return _summarize(v.mean(), boots, n, level, null)


def _average_ranks(x: np.ndarray) -> np.ndarray:
    """1-based ranks of x, tied values share the average of their ranks."""
    n = len(x)
    order = np.argsort(x, kind="stable")
    xs = x[order]
    new_group = np.ones(n, dtype=bool)
    new_group[1:] = xs[1:] != xs[:-1]
    starts = np.flatnonzero(new_group)
    ends = np.append(starts[1:], n)
    ranks = np.empty(n)
    ranks[order] = np.repeat((starts + 1 + ends) / 2.0, ends - starts)
    return ranks


def fast_auroc(scores: Sequence[float], errors: Sequence[bool]) -> float:
    """Same number as `metrics.auroc` (ties count half) in O(n log n) instead of O(n^2).

    The bootstrap calls this thousands of times, so the all-pairs version is too slow.
    """
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=bool)
    n_pos = int(e.sum())
    n_neg = len(e) - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _average_ranks(s)
    return float((ranks[e].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def bootstrap_auroc(
    scores: Sequence[float], errors: Sequence[bool], n_boot: int = 5000, seed: int = 0, level: float = 0.95
) -> BootstrapCI:
    """Interval for the AUROC of `scores` at predicting `errors`. Null value is 0.5 (a coin flip)."""
    _check(n_boot, level)
    s = np.asarray(scores, dtype=np.float64)
    e = np.asarray(errors, dtype=bool)
    if len(s) != len(e):
        raise ValueError("scores and errors must have the same length")
    n = len(s)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = fast_auroc(s[idx], e[idx])
    return _summarize(fast_auroc(s, e), boots, n, level, 0.5)


def bootstrap_auroc_diff(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    errors: Sequence[bool],
    n_boot: int = 5000,
    seed: int = 0,
    level: float = 0.95,
) -> BootstrapCI:
    """Interval for AUROC(a) - AUROC(b) on the same questions (paired). Null value is 0."""
    _check(n_boot, level)
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    e = np.asarray(errors, dtype=bool)
    if not len(a) == len(b) == len(e):
        raise ValueError("scores_a, scores_b and errors must have the same length")
    n = len(a)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[i] = fast_auroc(a[idx], e[idx]) - fast_auroc(b[idx], e[idx])
    return _summarize(fast_auroc(a, e) - fast_auroc(b, e), boots, n, level, 0.0)


def expected_random(one: Sequence[float], full: Sequence[float], frac: float) -> np.ndarray:
    """Per-question EXPECTED outcome of random allocation.

    Random allocation gives `k` samples to a random share `frac` of the questions and one
    sample to the rest. For one question that is worth (1 - frac) * (outcome with 1 sample)
    + frac * (outcome with k samples), averaged over every possible random subset. Using this
    expectation instead of one seeded draw removes the luck of which subset happened to be picked.
    Works for correctness (0/1) and for tokens alike.
    """
    one_a = np.asarray(one, dtype=np.float64)
    full_a = np.asarray(full, dtype=np.float64)
    if len(one_a) != len(full_a):
        raise ValueError("one and full must have the same length")
    return (1.0 - frac) * one_a + frac * full_a


def compare_to_random(
    gate: Mapping[str, Mapping],
    one: Mapping[str, Mapping],
    full: Mapping[str, Mapping],
    n_boot: int = 5000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Gate vs random allocation at the same realized average number of samples.

    gate / one / full are `SimulationResult.per_question` dicts ({qid: {correct, tokens, k, ...}})
    for the gated method, for 1 sample per question, and for k samples per question.
    A question counts as "sampled more" when the gate gave it more than one sample.

    delta_accuracy > 0 means the gate sent its extra samples to questions that benefit from
    them more than a random pick would. The interval says whether that is more than noise.
    """
    qids = sorted(gate)
    if not qids:
        raise ValueError("no questions")
    missing = [q for q in qids if q not in one or q not in full]
    if missing:
        raise ValueError(f"{len(missing)} gate questions are missing from `one` / `full` (e.g. {missing[0]})")
    frac = float(np.mean([gate[q]["k"] > 1 for q in qids]))
    g_correct = np.array([float(gate[q]["correct"]) for q in qids])
    g_tokens = np.array([float(gate[q]["tokens"]) for q in qids])
    r_correct = expected_random([float(one[q]["correct"]) for q in qids], [float(full[q]["correct"]) for q in qids], frac)
    r_tokens = expected_random([float(one[q]["tokens"]) for q in qids], [float(full[q]["tokens"]) for q in qids], frac)
    return {
        "n": len(qids),
        "frac_sampled_more": frac,
        "mean_k": float(np.mean([gate[q]["k"] for q in qids])),
        "gate_accuracy": float(g_correct.mean()),
        "random_accuracy": float(r_correct.mean()),
        "delta_accuracy": bootstrap_mean(g_correct - r_correct, n_boot, seed, level),
        "delta_tokens": bootstrap_mean(g_tokens - r_tokens, n_boot, seed, level),
    }


def compare_to_random_at_equal_tokens(
    gate: Mapping[str, Mapping],
    one: Mapping[str, Mapping],
    full: Mapping[str, Mapping],
    n_boot: int = 5000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Gate vs random allocation at the same average TOKENS per question (not the same average samples).

    `compare_to_random` matches the average number of samples. But a gate can pick questions whose
    answers are short or long, so equal samples can still mean very different cost. Here random
    allocation is given exactly the gate's average token cost instead: random sends a share `f` of
    questions to the k-sample run, which costs  mean(tokens_1) + f * (mean(tokens_k) - mean(tokens_1)),
    so the `f` that matches the gate's cost has a closed form. It is re-computed inside every bootstrap
    resample, so the interval also reflects the uncertainty in the matching itself.

    delta_accuracy > 0 means: for the same average token spend, the gate is more accurate than
    random allocation. `out_of_range` is True when the gate's cost is outside what random can
    reach (f would be below 0 or above 1); then f is clipped and the comparison is only approximate.
    """
    qids = sorted(gate)
    if not qids:
        raise ValueError("no questions")
    missing = [q for q in qids if q not in one or q not in full]
    if missing:
        raise ValueError(f"{len(missing)} gate questions are missing from `one` / `full` (e.g. {missing[0]})")
    _check(n_boot, level)

    def col(d, key):
        return np.array([float(d[q][key]) for q in qids])

    g_c, g_t = col(gate, "correct"), col(gate, "tokens")
    c1, t1 = col(one, "correct"), col(one, "tokens")
    ck, tk = col(full, "correct"), col(full, "tokens")
    if tk.mean() <= t1.mean():
        raise ValueError("the k-sample run does not cost more tokens than the 1-sample run; cannot match budgets")
    stack = np.stack([g_c, g_t, c1, t1, ck, tk])  # (6, n)

    def delta_and_frac(m):  # m: (..., 6) means of the six columns
        gc, gt, c1m, t1m, ckm, tkm = (m[..., i] for i in range(6))
        with np.errstate(divide="ignore", invalid="ignore"):  # a resample can have equal costs; it is dropped
            f = (gt - t1m) / (tkm - t1m)
        random_acc = c1m + np.clip(f, 0.0, 1.0) * (ckm - c1m)
        return gc - random_acc, f, random_acc

    point_delta, point_f, point_random = delta_and_frac(stack.mean(axis=1))
    n = len(qids)
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        stop = min(start + _CHUNK, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        means = np.stack([stack[i][idx].mean(axis=1) for i in range(6)], axis=-1)  # (chunk, 6)
        boots[start:stop] = delta_and_frac(means)[0]
    f_point = float(point_f)
    return {
        "n": n,
        "mean_tokens": float(g_t.mean()),
        "matched_frac": float(np.clip(f_point, 0.0, 1.0)),
        "matched_mean_k": float(np.clip(f_point, 0.0, 1.0) * (np.mean([float(full[q]["k"]) for q in qids]) - 1.0) + 1.0),
        "out_of_range": not 0.0 <= f_point <= 1.0,
        "gate_accuracy": float(g_c.mean()),
        "random_accuracy": float(point_random),
        "delta_accuracy": _summarize(float(point_delta), boots, n, level, 0.0),
    }


def compare_group_gain(
    group: Sequence[bool],
    correct_one: Sequence[float],
    correct_full: Sequence[float],
    n_boot: int = 5000,
    seed: int = 0,
    level: float = 0.95,
) -> dict:
    """Claim C2, directly: do the questions in `group` (e.g. high score) gain more from k samples?

    gain of a set of questions = accuracy with k samples - accuracy with 1 sample, on the same questions.
    Returns the gain inside the group, outside it, and (inside - outside) with paired bootstrap intervals.
    A positive difference means extra samples are better spent on the group. The group is fixed in advance
    (cut from the calibration split), so only the questions are resampled, not the cut.
    """
    g = np.asarray(group, dtype=bool)
    c1 = np.asarray(correct_one, dtype=np.float64)
    ck = np.asarray(correct_full, dtype=np.float64)
    if not len(g) == len(c1) == len(ck):
        raise ValueError("group, correct_one and correct_full must have the same length")
    if len(g) == 0:
        raise ValueError("no questions")
    _check(n_boot, level)
    n = len(g)
    d = ck - c1
    gf = g.astype(np.float64)

    def gains(dd, gg):  # works on 1-D or (chunk, n) arrays
        with np.errstate(divide="ignore", invalid="ignore"):
            hi = (dd * gg).sum(axis=-1) / gg.sum(axis=-1)
            lo = (dd * (1 - gg)).sum(axis=-1) / (1 - gg).sum(axis=-1)
        return hi, lo

    hi0, lo0 = gains(d, gf)
    rng = np.random.default_rng(seed)
    hi_b, lo_b = np.empty(n_boot), np.empty(n_boot)
    for start in range(0, n_boot, _CHUNK):
        stop = min(start + _CHUNK, n_boot)
        idx = rng.integers(0, n, size=(stop - start, n))
        hi_b[start:stop], lo_b[start:stop] = gains(d[idx], gf[idx])
    return {
        "n_high": int(g.sum()),
        "n_low": int(n - g.sum()),
        "gain_high": _summarize(float(hi0), hi_b, n, level, 0.0),
        "gain_low": _summarize(float(lo0), lo_b, n, level, 0.0),
        "gain_diff": _summarize(float(hi0 - lo0), hi_b - lo_b, n, level, 0.0),
    }
