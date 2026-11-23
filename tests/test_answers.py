"""Answer extraction, normalization, grading and voting on known edge cases (M2)."""

import pytest

from moe_adaptive_sampling.answers import extract_answer, grade_samples, is_correct, majority_vote, normalize_answer
from moe_adaptive_sampling.data import Question
from moe_adaptive_sampling.types import GenerationResult, SampleRecord


@pytest.mark.parametrize(
    "text, expected",
    [
        ("so the answer is \\boxed{18}", "18"),
        ("first \\boxed{5}, then actually \\boxed{7}", "7"),  # last box wins
        ("\\boxed{\\frac{1}{2}}", "\\frac{1}{2}"),  # nested braces kept whole
        ("\\boxed{\\left( 3, \\frac{\\pi}{2} \\right)}", "\\left( 3, \\frac{\\pi}{2} \\right)"),
        ("\\boxed{ 42 }", "42"),  # spaces trimmed
        ("the answer is 18", None),  # no box
        ("broken \\boxed{3", None),  # never closed
        ("", None),
    ],
)
def test_extract_answer(text, expected):
    assert extract_answer(text, "math500") == expected


@pytest.mark.parametrize(
    "answer, expected",
    [
        ("1,000", "1000"),
        ("1000.", "1000"),
        ("18.0", "18"),
        ("0.50", "0.5"),
        ("$18$", "18"),
        ("\\dfrac{1}{2}", "\\frac{1}{2}"),
        ("\\tfrac{1}{2}", "\\frac{1}{2}"),
        ("\\left( 3, \\frac{\\pi}{2} \\right)", "(3,\\frac{\\pi}{2})"),
        ("\\boxed{5}", "5"),
        ("p - q", "p-q"),
    ],
)
def test_normalize_answer(answer, expected):
    assert normalize_answer(answer, "math500") == expected


def test_is_correct():
    assert is_correct("1,000", "1000", "gsm8k")
    assert is_correct("\\dfrac{1}{2}", "\\frac{1}{2}", "math500")
    assert not is_correct("16", "18", "gsm8k")
    assert not is_correct(None, "18", "gsm8k")  # no answer is always wrong


def test_grade_samples_keeps_keys_and_tokens():
    q = Question("gsm8k/test/0", "gsm8k", "?", "18")
    texts = ["\\boxed{18}", "\\boxed{18.0}", "\\boxed{16}", "I think 18"]
    samples = [SampleRecord(f"gsm8k/test/0#pool#{i}", "x", t, [], 10 + i, "stop") for i, t in enumerate(texts)]
    graded = grade_samples([GenerationResult("gsm8k/test/0", "pool", "x", samples, {}, {})], [q])
    assert [g.sample_key for g in graded] == [s.sample_key for s in samples]
    assert [g.extracted_answer for g in graded] == ["18", "18", "16", None]
    assert [g.is_correct for g in graded] == [True, True, False, False]
    assert [g.num_tokens for g in graded] == [10, 11, 12, 13]


def test_majority_vote():
    assert majority_vote(["18", "16", "18", None]) == "18"
    assert majority_vote(["16", "18", "18", "16"]) == "16"  # tie -> first seen
    assert majority_vote(["18", "16", "16", "18"]) == "18"
    assert majority_vote([None, None]) is None
    assert majority_vote([]) is None
