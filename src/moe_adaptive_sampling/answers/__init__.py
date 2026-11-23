"""Answer extraction, grading and voting (M2). Interfaces only in M1."""

from .extract import extract_answer, normalize_answer
from .grade import grade_samples, is_correct
from .vote import majority_vote

__all__ = ["extract_answer", "normalize_answer", "grade_samples", "is_correct", "majority_vote"]
