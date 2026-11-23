"""Artifact I/O: JSONL records, immutable manifests, and ragged router-trace shards.

Ragged safetensors layout (design 4.3): every trace in a shard gets its own tensor
keys `"<record_id>/<field>"`, so traces of different lengths share a file and each one
can be loaded without reading the others. Scalars and strings live in `index.jsonl`.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import Any

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from .types import RouterTrace

_STORAGE_DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
_TRACE_TENSOR_FIELDS = ("input_ids", "router_logits", "lm_token_logprobs", "lm_entropy")


# --------------------------------------------------------------------------- #
# JSONL
# --------------------------------------------------------------------------- #


def _to_jsonable(record: Any) -> dict[str, Any]:
    return record.to_dict() if hasattr(record, "to_dict") else dict(record)


def write_jsonl(path: str | Path, records: Iterable[Any], append: bool = False) -> int:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(path, "a" if append else "w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(_to_jsonable(r), ensure_ascii=False) + "\n")
            n += 1
    return n


def parse_jsonl(text: str, cls: type | None = None, source: str = "<jsonl>") -> list[Any]:
    out = []
    for line_no, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            data = json.loads(line)
        except json.JSONDecodeError as e:
            raise ValueError(f"{source}:{line_no}: invalid JSON") from e
        out.append(cls.from_dict(data) if cls is not None else data)
    return out


def read_jsonl(path: str | Path, cls: type | None = None) -> list[Any]:
    return parse_jsonl(Path(path).read_text(encoding="utf-8"), cls, source=str(path))


def read_jsonl_with_sha1(path: str | Path, cls: type | None = None) -> tuple[list[Any], str]:
    """Read a file once; return its records and the SHA-1 of exactly the bytes parsed.

    Use this for stage inputs so recorded provenance cannot drift if the path is
    replaced while the stage runs.
    """
    data = Path(path).read_bytes()
    return parse_jsonl(data.decode("utf-8"), cls, source=str(path)), hashlib.sha1(data).hexdigest()


# --------------------------------------------------------------------------- #
# Output guards and manifests
# --------------------------------------------------------------------------- #


def ensure_writable(path: str | Path, overwrite: bool) -> None:
    """Refuse to clobber an existing artifact unless `overwrite` is set."""
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} already exists; pass overwrite=True (--overwrite) to replace it")


def write_manifest(path: str | Path, payload: dict[str, Any], overwrite: bool = False) -> None:
    """Write a stage manifest. Manifests are immutable unless `overwrite` is set."""
    ensure_writable(path, overwrite)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)
        f.write("\n")
    os.replace(tmp, path)


def read_manifest(path: str | Path) -> dict[str, Any]:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------------------------- #
# Router traces
# --------------------------------------------------------------------------- #


class TraceShardWriter:
    """Buffers `RouterTrace`s and writes them as ragged safetensors shards.

    Usage:
        with TraceShardWriter(run_dir / "router_traces", shard_size=256) as w:
            for trace in traces:
                w.add(trace)
    """

    def __init__(
        self,
        out_dir: str | Path,
        shard_size: int = 256,
        storage_dtype: str = "float16",
        overwrite: bool = False,
    ) -> None:
        self.out_dir = Path(out_dir)
        self.index_path = self.out_dir / "index.jsonl"
        ensure_writable(self.index_path, overwrite)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        if overwrite:
            for old in self.out_dir.glob("shard_*.safetensors"):
                old.unlink()
            self.index_path.unlink(missing_ok=True)
        self.shard_size = shard_size
        self.storage_dtype = _STORAGE_DTYPES[storage_dtype]
        self._buffer: list[RouterTrace] = []
        self._shard_idx = 0
        self._seen_keys: set[str] = set()
        self.num_written = 0

    def add(self, trace: RouterTrace) -> None:
        trace.validate()
        if trace.trace_key in self._seen_keys:
            raise ValueError(f"duplicate trace_key {trace.trace_key!r}")
        self._seen_keys.add(trace.trace_key)
        self._buffer.append(trace)
        if len(self._buffer) >= self.shard_size:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        shard_name = f"shard_{self._shard_idx:05d}.safetensors"
        tensors: dict[str, torch.Tensor] = {}
        index_rows = []
        for i, t in enumerate(self._buffer):
            rid = f"{i:06d}"
            tensors[f"{rid}/input_ids"] = t.input_ids.to(torch.int64).contiguous()
            tensors[f"{rid}/router_logits"] = t.router_logits.to(self.storage_dtype).contiguous()
            if t.lm_token_logprobs is not None:
                tensors[f"{rid}/lm_token_logprobs"] = t.lm_token_logprobs.to(torch.float32).contiguous()
            if t.lm_entropy is not None:
                tensors[f"{rid}/lm_entropy"] = t.lm_entropy.to(torch.float32).contiguous()
            index_rows.append(
                {
                    "trace_key": t.trace_key,
                    "shard": shard_name,
                    "record_id": rid,
                    "model_key": t.model_key,
                    "prompt_ids_sha1": t.prompt_ids_sha1,
                    "seq_len": t.seq_len,
                    "prompt_len": t.prompt_len,
                    "moe_layer_indices": list(t.moe_layer_indices),
                    "num_experts": t.num_experts,
                    "top_k": t.top_k,
                    "has_lm_stats": t.lm_token_logprobs is not None,
                    "timing": t.timing,
                    "provenance": t.provenance,
                }
            )
        save_file(tensors, str(self.out_dir / shard_name))
        write_jsonl(self.index_path, index_rows, append=True)
        self.num_written += len(self._buffer)
        self._buffer = []
        self._shard_idx += 1

    def close(self) -> None:
        self.flush()
        if not self.index_path.exists():
            # An empty run still gets an (empty) index so readers do not fail.
            self.index_path.touch()

    def __enter__(self) -> TraceShardWriter:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if exc_type is None:
            self.close()


def load_trace_index(trace_dir: str | Path) -> dict[str, dict[str, Any]]:
    rows = read_jsonl(Path(trace_dir) / "index.jsonl")
    index: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["trace_key"] in index:
            raise ValueError(f"duplicate trace_key in index: {row['trace_key']!r}")
        index[row["trace_key"]] = row
    return index


def _trace_from_row(trace_dir: Path, row: dict[str, Any], handle) -> RouterTrace:
    rid = row["record_id"]
    keys = set(handle.keys())
    tensors = {f: handle.get_tensor(f"{rid}/{f}") if f"{rid}/{f}" in keys else None for f in _TRACE_TENSOR_FIELDS}
    trace = RouterTrace(
        trace_key=row["trace_key"],
        model_key=row["model_key"],
        prompt_ids_sha1=row["prompt_ids_sha1"],
        input_ids=tensors["input_ids"],
        prompt_len=row["prompt_len"],
        moe_layer_indices=row["moe_layer_indices"],
        router_logits=tensors["router_logits"],
        num_experts=row["num_experts"],
        top_k=row["top_k"],
        lm_token_logprobs=tensors["lm_token_logprobs"],
        lm_entropy=tensors["lm_entropy"],
        timing=row.get("timing", {}),
        provenance=row.get("provenance", {}),
    )
    trace.validate()
    return trace


def load_trace(trace_dir: str | Path, trace_key: str, index: dict[str, dict[str, Any]] | None = None) -> RouterTrace:
    trace_dir = Path(trace_dir)
    index = index if index is not None else load_trace_index(trace_dir)
    row = index[trace_key]
    with safe_open(str(trace_dir / row["shard"]), framework="pt") as handle:
        return _trace_from_row(trace_dir, row, handle)


def iter_traces(trace_dir: str | Path) -> Iterator[RouterTrace]:
    """Yield all traces, opening each shard once."""
    trace_dir = Path(trace_dir)
    by_shard: dict[str, list[dict[str, Any]]] = {}
    for row in load_trace_index(trace_dir).values():
        by_shard.setdefault(row["shard"], []).append(row)
    for shard in sorted(by_shard):
        with safe_open(str(trace_dir / shard), framework="pt") as handle:
            for row in by_shard[shard]:
                yield _trace_from_row(trace_dir, row, handle)
