"""Command-line entry points used by `scripts/*.py`."""

from __future__ import annotations

import argparse
import json

from .config import load_experiment_config
from .inference import pipeline


def _base_parser(description: str) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", required=True, help="experiment YAML (configs/experiments/*.yaml)")
    p.add_argument("--run-dir", default=None, help="override run_dir from the config")
    p.add_argument("--overwrite", action="store_true", help="replace existing artifacts")
    return p


def _load(args):
    overrides = {"run_dir": args.run_dir} if args.run_dir else None
    return load_experiment_config(args.config, overrides)


def tokenize_main(argv=None) -> None:
    p = _base_parser("Tokenize formatted prompts once (PromptRecord JSONL -> tokenized_prompts.jsonl).")
    p.add_argument("--prompts", required=True, help="JSONL of {question_id, prompt, metadata}")
    args = p.parse_args(argv)
    out = pipeline.run_tokenize(_load(args), args.prompts, overwrite=args.overwrite)
    print(json.dumps({"tokenized_prompts": str(out)}))


def extract_main(argv=None) -> None:
    p = _base_parser("Extract router logits with HF Transformers (prefill only).")
    p.add_argument(
        "--responses",
        default=None,
        help="samples JSONL; when given, extract prompt+response traces for every sample",
    )
    args = p.parse_args(argv)
    out = pipeline.run_router_extraction(_load(args), responses_path=args.responses, overwrite=args.overwrite)
    print(json.dumps({"router_traces": str(out)}))


def sample_main(argv=None) -> None:
    p = _base_parser("Generate the sample pool or greedy answers (vLLM on GPU, HF on CPU).")
    p.add_argument("--which", choices=["pool", "greedy"], required=True)
    p.add_argument("--backend", choices=["vllm", "hf"], default=None, help="override sampling_backend.backend")
    args = p.parse_args(argv)
    cfg = _load(args)
    if args.backend:
        cfg.sampling_backend.backend = args.backend
    out = pipeline.run_sampling(cfg, which=args.which, overwrite=args.overwrite)
    print(json.dumps({"samples": str(out)}))
