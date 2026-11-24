"""M3 artifact gate (design section 6).

`validate_artifacts` inspects a finished run folder and reports *every* problem it finds
(it does not stop at the first one), so a bad GPU run is caught before any analysis.

What it checks, per run folder:

* tokenized prompts: manifest digest, one record per question, id hashes, one tokenizer
* samples (pool and greedy): manifest digests, exactly one record per question, the right
  number of samples, sample keys, prompt hashes, token counts, temperature
* prompt traces: manifest digests, exactly one trace per question, prompt hashes, and
  (reading every trace) finite router logits over all experts, finite LM stats aligned
  with the input ids
* identity: model, tokenizer and checkpoint agree across every artifact
* response traces (only if the folder exists): they cover exactly the saved samples
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..io import load_trace, load_trace_index, read_jsonl, read_jsonl_with_sha1, read_manifest
from ..keys import SEP, parse_trace_key
from ..types import GenerationResult, TokenizedPrompt

# Warn when more than this share of samples stopped because they hit `max_tokens`.
TRUNCATED_WARN_FRACTION = 0.05
# Tolerances for values stored in float16 / computed in float32.
_EPS = 1e-3


@dataclass
class ValidationReport:
    ok: bool
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def summary(self) -> str:
        lines = ["PASS: artifacts are consistent" if self.ok else f"FAIL: {len(self.errors)} problem(s) found"]
        lines += [f"  {k}: {v}" for k, v in self.stats.items()]
        lines += [f"ERROR: {e}" for e in self.errors]
        lines += [f"warning: {w}" for w in self.warnings]
        return "\n".join(lines)


class _Findings:
    """Collects problems. Repeats of one kind are shown `limit` times, then counted."""

    def __init__(self, limit: int = 10) -> None:
        self.limit = limit
        self.errors: list[str] = []
        self.warnings: list[str] = []
        self._counts: dict[tuple[str, str], int] = defaultdict(int)

    def _add(self, bucket: list[str], kind: str, category: str, message: str) -> None:
        self._counts[(kind, category)] += 1
        if self._counts[(kind, category)] <= self.limit:
            bucket.append(message)

    def error(self, category: str, message: str) -> None:
        self._add(self.errors, "error", category, message)

    def warning(self, category: str, message: str) -> None:
        self._add(self.warnings, "warning", category, message)

    def report(self, stats: dict[str, Any]) -> ValidationReport:
        for (kind, category), n in self._counts.items():
            if n > self.limit:
                bucket = self.errors if kind == "error" else self.warnings
                bucket.append(f"[{category}] {n - self.limit} more problem(s) of the same kind not shown")
        return ValidationReport(ok=not self.errors, errors=self.errors, warnings=self.warnings, stats=stats)


def _pipeline():
    # Imported on first use: the pipeline module pulls in torch and transformers.
    from ..inference import pipeline

    return pipeline


def _examples(items) -> str:
    items = sorted(items)
    return ", ".join(items[:3]) + (", ..." if len(items) > 3 else "")


def _check_binding(f: _Findings, recorded: dict[str, Any], reference: dict[str, Any], what: str) -> None:
    """The model / tokenizer identity of `what` must equal the tokenized prompts' identity."""
    for key in _pipeline().BINDING_FIELDS:
        if recorded.get(key) != reference.get(key):
            f.error("identity", f"{what}: {key} is {recorded.get(key)!r}, but the tokenized prompts have {reference.get(key)!r}")


def _note_commit(commits: dict[str, set], label: str, provenance: dict[str, Any]) -> None:
    commit = provenance.get("resolved_commit")
    if commit is not None:
        commits.setdefault(label, set()).add(commit)


# --------------------------------------------------------------------------- #
# Tokenized prompts
# --------------------------------------------------------------------------- #


def _check_prompts(run_dir: Path, f: _Findings, stats: dict[str, Any]):
    P = _pipeline()
    path, manifest_path = run_dir / P.TOKENIZED_PROMPTS, run_dir / P.TOKENIZED_MANIFEST
    for p in (path, manifest_path):
        if not p.exists():
            f.error("prompts", f"{p} is missing: tokenization did not complete")
            return None
    try:
        manifest = read_manifest(manifest_path)
        prompts, sha1 = read_jsonl_with_sha1(path, TokenizedPrompt)
    except Exception as e:  # unreadable or malformed file: report it, do not crash
        f.error("prompts", f"cannot read the tokenized prompts: {e}")
        return None

    output = manifest.get("output", {})
    if sha1 != output.get("sha1"):
        f.error("prompts", f"{path} was modified after tokenization (sha1 mismatch with its manifest)")
    if len(prompts) != output.get("num_records"):
        f.error("prompts", f"{path}: {len(prompts)} records, manifest says {output.get('num_records')}")
    if not prompts:
        f.error("prompts", f"{path} has no questions")

    seen: set[str] = set()
    tokenizers = set()
    for p in prompts:
        if p.question_id in seen:
            f.error("prompts", f"duplicate question {p.question_id} in the tokenized prompts")
        seen.add(p.question_id)
        try:
            p.verify()
        except ValueError as e:
            f.error("prompt_hash", str(e))
        if not p.prompt_token_ids:
            f.error("prompts", f"{p.question_id}: empty prompt")
        t = p.tokenizer
        tokenizers.add((t.name_or_path, t.revision, t.add_special_tokens, t.chat_template_applied, t.chat_template_sha1))
    if len(tokenizers) > 1:
        f.error("tokenizer", "the prompts were tokenized with more than one tokenizer setting")

    stats["questions"] = len(prompts)
    return prompts, sha1, manifest.get("provenance", {})


def _check_questions(path: str | Path, prompts: list[TokenizedPrompt], f: _Findings) -> None:
    """Every question in `questions.jsonl` must have been tokenized, and vice versa."""
    try:
        rows = read_jsonl(path)
        ids = [r["question_id"] for r in rows]
    except Exception as e:
        f.error("questions", f"cannot read {path}: {e}")
        return
    if len(ids) != len(set(ids)):
        f.error("questions", f"{path} has duplicate question ids")
    wanted, have = set(ids), {p.question_id for p in prompts}
    if wanted - have:
        f.error("questions", f"{len(wanted - have)} questions in {path} were never tokenized, e.g. {_examples(wanted - have)}")
    if have - wanted:
        f.error("questions", f"{len(have - wanted)} tokenized prompts are not in {path}, e.g. {_examples(have - wanted)}")


# --------------------------------------------------------------------------- #
# Samples
# --------------------------------------------------------------------------- #


def _check_samples(
    run_dir: Path,
    which: str,
    expected_n: int,
    prompts: list[TokenizedPrompt],
    prompts_sha1: str,
    ref: dict[str, Any],
    commits: dict[str, set],
    f: _Findings,
    stats: dict[str, Any],
):
    P = _pipeline()
    label = f"samples/{which}"
    path = run_dir / P.SAMPLES_DIR / f"{which}.jsonl"
    manifest_path = path.with_name(f"{which}.manifest.json")
    for p in (path, manifest_path):
        if not p.exists():
            f.error(label, f"{p} is missing: {which} sampling did not complete")
            return None
    try:
        manifest = read_manifest(manifest_path)
        results, sha1 = read_jsonl_with_sha1(path, GenerationResult)
    except Exception as e:
        f.error(label, f"cannot read {path}: {e}")
        return None

    if manifest.get("stage") != "sampling" or manifest.get("which") != which:
        f.error(label, f"{manifest_path} is not the manifest of the {which} samples")
    output = manifest.get("output", {})
    if sha1 != output.get("sha1"):
        f.error(label, f"{path} was modified after sampling (sha1 mismatch with its manifest)")
    if len(results) != output.get("num_records"):
        f.error(label, f"{path}: {len(results)} records, manifest says {output.get('num_records')}")
    _check_binding(f, manifest.get("provenance", {}), ref, f"{label} manifest")
    backend = manifest.get("backend_provenance", {})
    _check_binding(f, backend, ref, f"{label} backend")
    _note_commit(commits, f"{label} backend", backend)
    if manifest.get("tokenized_prompts_sha1") != prompts_sha1:
        f.error(label, f"{path} was generated from different tokenized prompts than this run's")
    configured = manifest.get("config", {}).get(which, {}).get("n")
    if configured is not None and configured != expected_n:
        f.warning(label, f"the run's config asked for n={configured}, but validating for {expected_n} samples per question")

    by_qid = {p.question_id: p for p in prompts}
    seen: set[str] = set()
    n_samples = n_truncated = n_empty = n_identical = 0
    for r in results:
        what = f"{label}:{r.question_id}"
        _check_binding(f, r.provenance, ref, what)
        _note_commit(commits, f"{label} records", r.provenance)
        if r.question_id in seen:
            f.error(label, f"{what}: duplicate question")
        seen.add(r.question_id)
        if r.source != which:
            f.error(label, f"{what}: source is {r.source!r}, expected {which!r}")
        p = by_qid.get(r.question_id)
        if p is None:
            f.error(label, f"{what}: question is not in the tokenized prompts")
            continue
        if r.prompt_ids_sha1 != p.prompt_ids_sha1:
            f.error(label, f"{what}: prompt hash does not match the tokenized prompt")
        if len(r.samples) != expected_n:
            f.error("sample_count", f"{what}: {len(r.samples)} samples, expected {expected_n}")

        temperature = r.sampling_params.get("temperature")
        if temperature is None:
            f.warning(label, f"{what}: sampling_params has no temperature")
        elif which == "pool" and temperature <= 0:
            f.error(label, f"{what}: pool samples must use temperature > 0, got {temperature}")
        elif which == "greedy" and temperature != 0:
            f.error(label, f"{what}: greedy samples must use temperature 0, got {temperature}")

        for i, s in enumerate(r.samples):
            if s.sample_key != f"{r.question_id}{SEP}{which}{SEP}{i}":
                f.error(label, f"{what}: unexpected sample key {s.sample_key!r} at index {i}")
            if s.prompt_ids_sha1 != r.prompt_ids_sha1:
                f.error(label, f"{what}: sample {s.sample_key} has a different prompt hash")
            if s.num_tokens != len(s.token_ids):
                f.error(label, f"{what}: sample {s.sample_key} num_tokens != len(token_ids)")
            n_samples += 1
            n_truncated += s.finish_reason == "length"
            n_empty += not s.text.strip()
        if which == "pool" and len(r.samples) > 1 and len({tuple(s.token_ids) for s in r.samples}) == 1:
            n_identical += 1

    missing = set(by_qid) - seen
    if missing:
        f.error(label, f"{len(missing)} questions have no {which} record, e.g. {_examples(missing)}")

    stats[f"{which}_samples"] = n_samples
    if n_samples:
        stats[f"{which}_truncated_fraction"] = round(n_truncated / n_samples, 4)
        if n_truncated / n_samples > TRUNCATED_WARN_FRACTION:
            f.warning(label, f"{n_truncated / n_samples:.1%} of {which} samples hit max_tokens (the answer may be cut off)")
    if n_empty:
        f.warning(label, f"{n_empty} {which} samples have empty text")
    if n_identical:
        message = f"{n_identical} questions have {expected_n} identical pool samples"
        if results and n_identical == len(results):
            f.error(label, message + ": sampling looks deterministic (temperature or seed problem?)")
        else:
            f.warning(label, message)
    return results, sha1


# --------------------------------------------------------------------------- #
# Router traces
# --------------------------------------------------------------------------- #


def _read_trace_manifest(trace_dir: Path, kind: str, label: str, prompts_sha1: str, ref, commits, f: _Findings):
    """Check the trace folder against its manifest. Returns the manifest, or None."""
    if not trace_dir.is_dir():
        f.error(label, f"{trace_dir} is missing: router extraction did not complete")
        return None
    try:
        manifest = _pipeline().verify_trace_dir(trace_dir)
    except (OSError, ValueError, KeyError) as e:
        f.error(label, str(e))
        return None
    if manifest.get("stage") != "router_extraction" or manifest.get("kind") != kind:
        f.error(label, f"{trace_dir}: manifest is not a {kind!r} router extraction")
    _check_binding(f, manifest.get("provenance", {}), ref, f"{label} manifest")
    extractor = manifest.get("extractor_provenance", {})
    _check_binding(f, extractor, ref, f"{label} extractor")
    _note_commit(commits, f"{label} extractor", extractor)
    if manifest.get("tokenized_prompts_sha1") != prompts_sha1:
        f.error(label, f"{trace_dir} was extracted from different tokenized prompts than this run's")
    return manifest


def _check_prompt_traces(
    run_dir: Path,
    prompts: list[TokenizedPrompt],
    prompts_sha1: str,
    ref,
    commits,
    require_lm_stats: bool,
    check_tensors: bool,
    f: _Findings,
    stats: dict[str, Any],
) -> None:
    label = "router_traces"
    trace_dir = run_dir / _pipeline().PROMPT_TRACE_DIR
    manifest = _read_trace_manifest(trace_dir, "prompt", label, prompts_sha1, ref, commits, f)
    if manifest is None:
        return
    try:
        index = load_trace_index(trace_dir)
    except Exception as e:
        f.error(label, f"cannot read the trace index: {e}")
        return
    if manifest.get("num_traces") != len(index):
        f.error(label, f"the index has {len(index)} traces, manifest says {manifest.get('num_traces')}")

    by_qid = {p.question_id: p for p in prompts}
    covered: set[str] = set()
    layer_sets, expert_counts, top_ks = set(), set(), set()
    for key, row in index.items():
        try:
            qid, kind, _ = parse_trace_key(key)
        except ValueError:
            f.error(label, f"malformed trace key {key!r}")
            continue
        if kind != "prompt":
            f.error(label, f"{key}: a {kind!r} trace in the prompt-trace folder")
            continue
        p = by_qid.get(qid)
        if p is None:
            f.error(label, f"{key}: question is not in the tokenized prompts")
            continue
        covered.add(qid)
        if row.get("prompt_ids_sha1") != p.prompt_ids_sha1:
            f.error(label, f"{key}: prompt hash does not match the tokenized prompt")
        n = len(p.prompt_token_ids)
        if row.get("seq_len") != n or row.get("prompt_len") != n:
            f.error(label, f"{key}: trace length {row.get('seq_len')} / prompt_len {row.get('prompt_len')}, prompt has {n} tokens")
        if row.get("model_key") != ref.get("model_key"):
            f.error("identity", f"{key}: model_key is {row.get('model_key')!r}, tokenized prompts have {ref.get('model_key')!r}")
        _check_binding(f, row.get("provenance", {}), ref, key)
        if require_lm_stats and not row.get("has_lm_stats"):
            f.error(label, f"{key}: no LM stats saved (needed for the word-prediction baseline)")
        layer_sets.add(tuple(row.get("moe_layer_indices", ())))
        expert_counts.add(row.get("num_experts"))
        top_ks.add(row.get("top_k"))

    missing = set(by_qid) - covered
    if missing:
        f.error(label, f"{len(missing)} questions have no prompt trace, e.g. {_examples(missing)}")
    if len(layer_sets) > 1:
        f.error(label, "traces disagree on which layers are MoE layers")
    if len(expert_counts) > 1:
        f.error(label, f"traces disagree on the number of experts: {sorted(map(str, expert_counts))}")
    if any(e is None or e < 2 for e in expert_counts):
        f.error(label, f"the number of experts must be at least 2, got {sorted(map(str, expert_counts))}")
    if len(top_ks) > 1:
        f.error(label, "traces disagree on top_k")
    stats["prompt_traces"] = len(index)
    if len(expert_counts) == 1:
        stats["experts"] = next(iter(expert_counts))

    if check_tensors:
        _check_trace_tensors(trace_dir, index, by_qid, require_lm_stats, f, stats)


def _check_trace_tensors(trace_dir: Path, index, by_qid, require_lm_stats: bool, f: _Findings, stats) -> None:
    """Read every prompt trace: finite logits over all experts, finite aligned LM stats."""
    import torch

    label = "trace_tensors"
    checked = 0
    for key in index:
        try:
            t = load_trace(trace_dir, key, index)  # also checks shapes and the prompt hash
        except Exception as e:
            f.error(label, f"{key}: cannot load the trace ({e})")
            continue
        checked += 1
        p = by_qid.get(t.question_id)
        if p is not None and t.input_ids.tolist() != p.prompt_token_ids:
            f.error(label, f"{key}: saved input ids differ from the tokenized prompt")
        bad = int((~torch.isfinite(t.router_logits)).sum())
        if bad:
            f.error(label, f"{key}: {bad} router logits are not finite")
        if not require_lm_stats:
            continue
        if t.lm_token_logprobs is None or t.lm_entropy is None:
            f.error(label, f"{key}: LM stats are missing")
            continue
        if not (torch.isfinite(t.lm_token_logprobs).all() and torch.isfinite(t.lm_entropy).all()):
            f.error(label, f"{key}: LM stats are not finite")
        elif float(t.lm_entropy.min()) < -_EPS:
            f.error(label, f"{key}: LM entropy is negative")
        elif t.lm_token_logprobs.numel() and float(t.lm_token_logprobs.max()) > _EPS:
            f.error(label, f"{key}: an LM log-probability is above 0")
    stats["traces_read"] = checked


def _check_response_traces(run_dir: Path, prompts, prompts_sha1, ref, commits, sample_files: dict, f: _Findings, stats) -> None:
    """Optional folder (ablation 5): traces must cover exactly the samples they came from."""
    label = "router_traces_response"
    trace_dir = run_dir / _pipeline().RESPONSE_TRACE_DIR
    if not trace_dir.exists():
        return
    manifest = _read_trace_manifest(trace_dir, "prompt_response", label, prompts_sha1, ref, commits, f)
    if manifest is None:
        return
    source_sha1 = (manifest.get("responses") or {}).get("sha1")
    samples = next((results for results, sha1 in sample_files.values() if sha1 == source_sha1), None)
    if samples is None:
        f.error(label, "these traces were made from a samples file that is missing or has changed since")
        return
    try:
        index = load_trace_index(trace_dir)
    except Exception as e:
        f.error(label, f"cannot read the trace index: {e}")
        return

    by_qid = {p.question_id: p for p in prompts}
    expected = {
        f"{r.question_id}{SEP}prompt_response{SEP}{s.sample_key}": (by_qid.get(r.question_id), s)
        for r in samples
        for s in r.samples
    }
    if set(index) - set(expected):
        f.error(label, f"{len(set(index) - set(expected))} traces match no saved sample, e.g. {_examples(set(index) - set(expected))}")
    if set(expected) - set(index):
        f.error(label, f"{len(set(expected) - set(index))} samples have no trace, e.g. {_examples(set(expected) - set(index))}")
    for key, row in index.items():
        p, s = expected.get(key, (None, None))
        if p is None:
            continue
        n = len(p.prompt_token_ids)
        if row.get("prompt_len") != n or row.get("seq_len") != n + s.num_tokens:
            f.error(label, f"{key}: lengths {row.get('prompt_len')}/{row.get('seq_len')}, expected {n}/{n + s.num_tokens}")
        if row.get("prompt_ids_sha1") != p.prompt_ids_sha1:
            f.error(label, f"{key}: prompt hash does not match the tokenized prompt")
    stats["response_traces"] = len(index)


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #


def validate_artifacts(
    run_dir: str | Path,
    pool_size: int = 20,
    require_lm_stats: bool = True,
    questions_path: str | Path | None = None,
    check_tensors: bool = True,
) -> ValidationReport:
    """Check a finished run folder (design section 6, M3 gate).

    Passes only if: every question has exactly one prompt trace, `pool_size` pool samples
    and one greedy sample; model, tokenizer and `prompt_ids_sha1` agree across all
    artifacts; router logits are finite and cover all E experts; LM stats are present and
    aligned with `input_ids`.

    `questions_path` (a `questions.jsonl`) also checks that no question is missing.
    `check_tensors=False` skips reading the trace tensors (fast, hashes and counts only).
    Returns a report; it never raises on bad artifacts.
    """
    run_dir = Path(run_dir)
    f = _Findings()
    stats: dict[str, Any] = {}
    if not run_dir.is_dir():
        f.error("run_dir", f"{run_dir} is not a folder")
        return f.report(stats)

    loaded = _check_prompts(run_dir, f, stats)
    if loaded is None:  # nothing else can be checked without the prompts
        return f.report(stats)
    prompts, prompts_sha1, ref = loaded
    if questions_path is not None:
        _check_questions(questions_path, prompts, f)

    commits: dict[str, set] = {}
    sample_files = {}
    for which, n in (("pool", pool_size), ("greedy", 1)):
        loaded_samples = _check_samples(run_dir, which, n, prompts, prompts_sha1, ref, commits, f, stats)
        if loaded_samples is not None:
            sample_files[which] = loaded_samples
    _check_prompt_traces(run_dir, prompts, prompts_sha1, ref, commits, require_lm_stats, check_tensors, f, stats)
    _check_response_traces(run_dir, prompts, prompts_sha1, ref, commits, sample_files, f, stats)

    found = {c for cs in commits.values() for c in cs}
    if len(found) > 1:
        f.error("identity", "artifacts were made with different checkpoint commits: " + str({k: sorted(v) for k, v in commits.items()}))
    return f.report(stats)
