"""Prompt template interfaces (M2).

Templates record their name/version and the character span of the question inside the
prompt (`metadata["question_span"]`) so `S(q)` can be computed over question tokens only
(design risk 5).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

from ..data.base import Question
from ..types import PromptRecord


class PromptTemplate(ABC):
    name: str
    version: str

    @abstractmethod
    def build(self, question: Question) -> PromptRecord:
        """Format one question into a prompt (CoT instruction, optional exemplars)."""


class ChatCoTTemplate(PromptTemplate):
    """Zero-shot CoT for instruct/chat checkpoints (chat template applied at tokenization)."""

    name = "chat_cot"
    version = "0"
    instruction = "Please reason step by step, and put your final answer within \\boxed{}."

    def build(self, question: Question) -> PromptRecord:
        prompt = f"{question.question}\n{self.instruction}"
        return PromptRecord(
            question_id=question.question_id,
            prompt=prompt,
            metadata={
                "template": {"name": self.name, "version": self.version},
                # The question is the first part of the prompt.
                "question_span": [0, len(question.question)],
                "dataset": question.dataset,
                "split": question.split,
            },
        )


class FewShotCoTTemplate(PromptTemplate):
    """Few-shot CoT for base checkpoints."""

    name = "few_shot_cot"
    version = "0"

    def __init__(self, num_shots: int = 8) -> None:
        self.num_shots = num_shots

    def build(self, question: Question) -> PromptRecord:
        raise NotImplementedError("M2: few-shot CoT template")


def build_prompts(questions: Sequence[Question], template: PromptTemplate) -> list[PromptRecord]:
    return [template.build(q) for q in questions]
