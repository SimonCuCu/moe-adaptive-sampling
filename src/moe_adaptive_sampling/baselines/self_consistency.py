"""Single-sample and fixed-k self-consistency (Wang et al., 2022).

Also holds the two helpers every replayed method uses:
`group_by_question` (samples in index order) and `vote_result` (vote over the first n).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from ..answers.vote import majority_vote
from ..keys import parse_sample_key
from ..types import GradedSample, PolicyDecision


def group_by_question(graded: Sequence[GradedSample]) -> dict[str, list[GradedSample]]:
    """{question_id: its samples sorted by sample index (0, 1, 2, ...)}."""
    groups: dict[str, list[GradedSample]] = {}
    for g in graded:
        qid, _, _ = parse_sample_key(g.sample_key)
        groups.setdefault(qid, []).append(g)
    for samples in groups.values():
        samples.sort(key=lambda g: parse_sample_key(g.sample_key)[2])
    return groups


def vote_result(samples: Sequence[GradedSample], n_used: int, rounds: int) -> dict:
    """Vote over the first n_used samples and score the outcome."""
    used = samples[:n_used]
    winner = majority_vote([g.extracted_answer for g in used])
    # Every sample with the winning answer has the same grade.
    correct = winner is not None and any(g.is_correct for g in used if g.extracted_answer == winner)
    return {
        "answer": winner,
        "correct": correct,
        "tokens": sum(g.num_tokens for g in used),
        "rounds": rounds,
        "k": len(used),
    }


def _decisions(per_question: dict[str, dict]) -> list[PolicyDecision]:
    return [PolicyDecision(qid, r["k"], r["rounds"]) for qid, r in per_question.items()]


def single_sample(graded_pool: Sequence[GradedSample], source: Literal["pool0", "greedy"] = "pool0"):
    """One answer per question: pool sample 0 or the greedy sample.

    For source="greedy", pass the graded greedy samples as `graded_pool`.
    """
    per_question = {}
    for qid, samples in group_by_question(graded_pool).items():
        if parse_sample_key(samples[0].sample_key)[1] != ("greedy" if source == "greedy" else "pool"):
            raise ValueError(f"{qid}: samples are not from source {source!r}")
        per_question[qid] = vote_result(samples, 1, rounds=1)
    return per_question, _decisions(per_question)


def fixed_self_consistency(graded_pool: Sequence[GradedSample], k: int) -> tuple[dict, list[PolicyDecision]]:
    """Majority vote over pool samples 0..k-1 for every question (k = 5, 10, 20)."""
    per_question = {
        qid: vote_result(samples, min(k, len(samples)), rounds=1)
        for qid, samples in group_by_question(graded_pool).items()
    }
    return per_question, _decisions(per_question)
