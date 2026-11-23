"""Dataset interfaces (M2).

Loaders must pin the dataset revision, derive `question_id` from a native dataset id
(never row order), and keep gold answers in their original form for grading.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Literal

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
    raise NotImplementedError("M2: hash-based calibration/test split")


def load_dataset_questions(name: DatasetName, revision: str | None = None) -> list[Question]:
    """Load a supported dataset by name (GSM8K test, MATH-500, ARC-Challenge test)."""
    raise NotImplementedError("M2: dataset loaders")
