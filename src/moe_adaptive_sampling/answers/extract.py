"""Answer extraction from generated text (M2)."""

from __future__ import annotations

import re


# "The answer is: 18", "The final answer is: 88.", "The final answer: 288." The model
# (OLMoE-Instruct) often ends with this phrase instead of the requested \boxed{}.
# The phrase must be followed by "is" or ":", so "to find the answer, ..." does not match.
# Only spaces and tabs are allowed inside and after the marker: the answer is on that line.
_ANSWER_PHRASE = re.compile(
    r"\b(?:(?:the[ \t]+)?final[ \t]+answer(?:[ \t]+is\b[ \t]*:?|[ \t]*:)|the[ \t]+answer[ \t]+is\b[ \t]*:?)[ \t]*",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?|-?\.\d+")
# Arithmetic between numbers, e.g. "2 + 3" or "4*5": the span is a calculation, not an answer.
_ARITHMETIC = re.compile(r"\d[ \t]*[-+*/×÷x][ \t]*[\d(]")


def extract_boxed(text: str) -> str | None:
    """Contents of the LAST complete `\\boxed{...}`, nested braces kept; None if there is none.

    An unclosed box at the end (e.g. a truncated answer) is skipped in favour of the last
    complete one before it.
    """
    start = text.rfind("\\boxed{")
    while start != -1:
        # Walk forward and match braces, so nested ones like \boxed{\frac{1}{2}} stay whole.
        i = start + len("\\boxed{")
        depth = 1
        for j in range(i, len(text)):
            if text[j] == "{":
                depth += 1
            elif text[j] == "}":
                depth -= 1
                if depth == 0:
                    return text[i:j].strip()
        start = text.rfind("\\boxed{", 0, start)  # never closed: try the previous box
    return None


def _gsm8k_number(span: str) -> str | None:
    """The numeric answer in a GSM8K answer line, conservatively.

    "18", "$1,250 per week" -> the first number. "2 + 3 = 5" -> the number after the last
    "=". Arithmetic without "=" ("2 + 3") -> None: no stated result.
    """
    if "=" in span:
        span = span.rsplit("=", 1)[1]
    elif _ARITHMETIC.search(span):
        return None
    number = _NUMBER.search(span)
    return number.group(0) if number else None


def extract_answer_phrase(text: str, dataset: str) -> str | None:
    """Answer after the LAST "The [final] answer is[:]" phrase, up to the end of that line.

    GSM8K answers are numbers (`_gsm8k_number`). Other datasets keep the span, without
    surrounding `$` and a trailing period.
    """
    matches = list(_ANSWER_PHRASE.finditer(text))
    if not matches:
        return None
    span = text[matches[-1].end():].split("\n", 1)[0].strip()
    if dataset == "gsm8k":
        return _gsm8k_number(span)
    span = span.rstrip(".").strip().strip("$").strip()
    return span or None


def extract_answer(text: str, dataset: str) -> str | None:
    """Return the final answer string, or None if unparseable (design 7.3).

    1. The contents of the LAST complete `\\boxed{...}` (the chat CoT prompt asks for it).
    2. Only if there is no complete box: the answer after the last "The [final] answer is"
       phrase (`extract_answer_phrase`).
    None counts as wrong. The same rule applies to pool, greedy and every method.
    """
    boxed = extract_boxed(text)
    if boxed is not None:
        return boxed
    return extract_answer_phrase(text, dataset)


def normalize_answer(answer: str, dataset: str) -> str:
    """Canonical form used for both voting and grading (numbers, fractions, LaTeX).

    Make answers comparable, so '1,000.' and '1000' count as the same.
    This is deliberately simple. MATH answers are LaTeX, so a few correct
    answers will still be marked wrong (for example 0.5 vs \\frac{1}{2}).
    """
    if answer is None:
        return None
    s = answer.strip()

    # unwrap \boxed{...} if the model used it
    boxed = re.fullmatch(r"\\boxed\{(.*)\}", s)
    if boxed:
        s = boxed.group(1)

    # strip formatting that does not change the meaning
    for junk in ["$", "\\left", "\\right", "\\!", "\\,", " "]:
        s = s.replace(junk, "")
    s = s.replace("dfrac", "frac").replace("tfrac", "frac").rstrip(".")

    # if it is a plain number, write it in one canonical way ("18.0" -> "18")
    try:
        v = float(s.replace(",", ""))
        return str(int(v)) if v == int(v) else str(v)
    except (ValueError, OverflowError):
        return s
