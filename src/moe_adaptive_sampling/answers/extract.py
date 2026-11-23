"""Answer extraction from generated text (M2)."""

from __future__ import annotations

import re


def extract_answer(text: str, dataset: str) -> str | None:
    """Return the final answer string, or None if unparseable (design 7.3).

    GSM8K and MATH: the contents of the LAST `\\boxed{...}` (the chat CoT prompt asks for it).
    Returns None if the model never wrote one. None counts as wrong.
    """
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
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
    return None  # \boxed{ was never closed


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
