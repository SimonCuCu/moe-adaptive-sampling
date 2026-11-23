"""Artifact keys and deterministic hashing (design section 4.1, D3).

Keys are plain strings so they can be used directly as JSONL fields and dict keys.

    question_id  "<dataset>/<split>/<native_id>"
    sample_key   "<question_id>#<source>#<sample_index>"   source in {"pool", "greedy"}
    trace_key    "<question_id>#<kind>#<source_sample>"    kind in {"prompt", "prompt_response"}
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from typing import Literal

SampleSource = Literal["pool", "greedy"]
TraceKind = Literal["prompt", "prompt_response"]

SAMPLE_SOURCES: tuple[str, ...] = ("pool", "greedy")
TRACE_KINDS: tuple[str, ...] = ("prompt", "prompt_response")
SEP = "#"
NO_SOURCE_SAMPLE = "-"


def ids_sha1(token_ids: Sequence[int]) -> str:
    """SHA-1 of the comma-joined decimal token ids, e.g. [1, 2, 3] -> sha1(b"1,2,3")."""
    payload = ",".join(str(int(i)) for i in token_ids).encode("ascii")
    return hashlib.sha1(payload).hexdigest()


def text_sha1(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()


def _check_question_id(question_id: str) -> None:
    if not question_id or SEP in question_id:
        raise ValueError(f"question_id must be non-empty and must not contain {SEP!r}: {question_id!r}")


def make_question_id(dataset: str, split: str, native_id: str | int) -> str:
    qid = f"{dataset}/{split}/{native_id}"
    _check_question_id(qid)
    return qid


def make_sample_key(question_id: str, source: SampleSource, sample_index: int) -> str:
    _check_question_id(question_id)
    if source not in SAMPLE_SOURCES:
        raise ValueError(f"unknown sample source {source!r}")
    if sample_index < 0:
        raise ValueError(f"sample_index must be >= 0, got {sample_index}")
    return f"{question_id}{SEP}{source}{SEP}{sample_index}"


def parse_sample_key(sample_key: str) -> tuple[str, str, int]:
    question_id, source, index = sample_key.rsplit(SEP, 2)
    return question_id, source, int(index)


def make_trace_key(question_id: str, kind: TraceKind, source_sample: str | None = None) -> str:
    _check_question_id(question_id)
    if kind not in TRACE_KINDS:
        raise ValueError(f"unknown trace kind {kind!r}")
    if kind == "prompt":
        if source_sample is not None:
            raise ValueError("prompt traces have no source sample")
        return f"{question_id}{SEP}prompt{SEP}{NO_SOURCE_SAMPLE}"
    if source_sample is None:
        raise ValueError("prompt_response traces need the source sample_key")
    qid, _, _ = parse_sample_key(source_sample)
    if qid != question_id:
        raise ValueError(f"sample {source_sample!r} does not belong to question {question_id!r}")
    return f"{question_id}{SEP}prompt_response{SEP}{source_sample}"


def stable_seed(base_seed: int | None, question_id: str) -> int | None:
    """Per-question seed derived from a base seed, independent of row order."""
    if base_seed is None:
        return None
    digest = hashlib.sha1(f"{base_seed}:{question_id}".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def parse_trace_key(trace_key: str) -> tuple[str, str, str | None]:
    """Inverse of `make_trace_key`: returns (question_id, kind, source_sample or None)."""
    question_id, kind, source_sample = trace_key.split(SEP, 2)
    return question_id, kind, (None if source_sample == NO_SOURCE_SAMPLE else source_sample)
