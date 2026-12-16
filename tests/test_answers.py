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
        ("the answer is 18", "18"),  # no box: answer-phrase fallback
        ("$1-p.$The answer is: 1-p-q+pq", "1-p-q+pq"),  # last phrase wins
        ("The final answer: $\\frac{1}{2}$.", "\\frac{1}{2}"),
        ("\\boxed{7}. The answer is: 8", "7"),  # a complete box wins over the phrase
        ("To find the answer, we add 2 and 3", None),  # phrase without is / colon
        ("I think 18", None),
        ("\\boxed{7}. The answer is: 8. \\boxed{9", "7"),  # unclosed last box: last complete box
        ("The answer is\n42", None),  # the answer must be on the phrase's line
        ("This is the answer isotope: 5", None),  # "is" needs a word boundary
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


def test_answer_phrase_gsm8k_takes_the_first_number():
    assert extract_answer("so 44 * 2 = 88.\nThe final answer is: 88.", "gsm8k") == "88"
    assert extract_answer("The answer is $1,250 per week.", "gsm8k") == "1,250"
    assert extract_answer("The answer is: twelve", "gsm8k") is None
    assert extract_answer("The answer is: 2 + 3 = 5", "gsm8k") == "5"  # result after "="
    assert extract_answer("The answer is: 2 + 3", "gsm8k") is None  # calculation, no result
    assert extract_answer("The answer is: -4 degrees", "gsm8k") == "-4"
    assert is_correct(extract_answer("The answer is: 1,250", "gsm8k"), "1250", "gsm8k")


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
