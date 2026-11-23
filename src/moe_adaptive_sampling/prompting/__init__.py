"""Prompt templates that turn `Question`s into `PromptRecord`s (M2). Interfaces only in M1."""

from .templates import ChatCoTTemplate, FewShotCoTTemplate, PromptTemplate, build_prompts

__all__ = ["ChatCoTTemplate", "FewShotCoTTemplate", "PromptTemplate", "build_prompts"]
