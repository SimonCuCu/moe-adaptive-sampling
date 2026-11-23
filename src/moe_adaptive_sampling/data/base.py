"""Dataset interfaces (M2).

Loaders must pin the dataset revision, derive `question_id` from a native dataset id
(never row order), and keep gold answers in their original form for grading.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

from ..keys import make_question_id

DatasetName = Literal["gsm8k", "math500", "arc_challenge"]
SplitName = Literal["calibration", "test"]


@dataclass
class Question:
    question_id: str
    dataset: str
    question: str
    gold_answer: str
    # Choices for multiple-choice datasets (ARC), else empty.
    choices: list[str] = field(default_factory=list)
    split: SplitName | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class DatasetLoader(ABC):
    name: str
    # Pinned HF dataset revision (commit SHA), recorded in manifests.
    revision: str | None = None

    @abstractmethod
    def load(self) -> list[Question]:
        """Load all evaluation questions with gold answers."""


def assign_split(question_id: str, calibration_fraction: float, seed: int = 0) -> SplitName:
    """Hash-based split assignment, independent of row order (design D11)."""
    digest = hashlib.sha1(f"{seed}:{question_id}".encode()).digest()
    u = int.from_bytes(digest[:8], "big") / 2**64  # number in [0, 1)
    return "calibration" if u < calibration_fraction else "test"


# Pinned HF dataset commits (looked up 2026-11-23). Used when no revision is given.
PINNED_REVISIONS = {
    "gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "math500": "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be",
}


def load_dataset_questions(name: DatasetName, revision: str | None = None) -> list[Question]:
    """Load a supported dataset by name (GSM8K test, MATH-500, ARC-Challenge test)."""
    # Imported here so the package works without `datasets` (pip install -e '.[data]').
    from datasets import load_dataset

    revision = revision or PINNED_REVISIONS.get(name)
    questions = []

    if name == "gsm8k":
        gsm = load_dataset("openai/gsm8k", "main", split="test", revision=revision)
        for i in range(len(gsm)):
            r = gsm[i]
            questions.append(
                Question(
                    # GSM8K has no id field, so the row index is its native id.
                    question_id=make_question_id("gsm8k", "test", i),
                    dataset="gsm8k",
                    question=r["question"],
                    gold_answer=r["answer"].split("####")[-1].strip(),
                )
            )

    elif name == "math500":
        math = load_dataset("HuggingFaceH4/MATH-500", split="test", revision=revision)
        for i in range(len(math)):
            r = math[i]
            # unique_id looks like "test/precalculus/807.json" -> "precalculus/807"
            native_id = r["unique_id"].removeprefix("test/").removesuffix(".json")
            questions.append(
                Question(
                    question_id=make_question_id("math500", "test", native_id),
                    dataset="math500",
                    question=r["problem"],
                    gold_answer=r["answer"],
                    metadata={"level": r["level"]},
                )
            )

    else:
        raise NotImplementedError(f"M2: no loader for {name!r} yet")

    return questions