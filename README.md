# moe-adaptive-sampling

Router uncertainty as a signal for adaptive sampling in Mixture-of-Experts language models.

We test whether the normalized entropy of MoE router distributions on the **prompt only**
predicts whether a model will answer a question incorrectly. If it does, it can set the number
of self-consistency samples `k` before generation starts. See `proposal.pdf` for the
motivation and `design.md` for milestones, data contracts, and the experimental protocol.

## Status

| Milestone | State |
|-----------|-------|
| M0 Design | done (`design.md` v2, reviewed) |
| M1 Inference foundation | done: HF router extraction, HF/vLLM sampling, I/O, CLIs, CPU tests |
| M2-M7 | interfaces only (`NotImplementedError` stubs) |

## Install

```bash
# CPU development (tests use tiny random models; no downloads)
pip install -e ".[dev]"

# GPU machine: install vLLM first (it pins torch/transformers), then this package
pip install vllm
pip install -e ".[gpu,dev]"
```

## Models

| Key | HF checkpoint | Layers | Routed experts (E) | Top-k |
|-----|---------------|--------|--------------------|-------|
| `olmoe-1b-7b` (primary) | `allenai/OLMoE-1B-7B-0924-Instruct` | 16 | 64 | 8 |
| `qwen1.5-moe-a2.7b` | `Qwen/Qwen1.5-MoE-A2.7B-Chat` | 24 | 60 (+ shared) | 4 |
| `olmoe-1b-7b-base`, `qwen1.5-moe-a2.7b-base` | base checkpoints | | | |
| `tiny-olmoe`, `tiny-qwen2-moe` | synthetic, random weights, built in memory | 2 / 3 | 8 / 6 | 2 |

Device and dtype are set in the config (`device: auto|cuda|cpu|mps`, `dtype: auto|bfloat16|...`).
`auto` uses CUDA + bf16 when available. Pin `revision` to a commit SHA before M3.

## Pipeline

Every stage reads token ids from one persisted `tokenized_prompts.jsonl`, so router traces and
samples use identical prompts. Each stage writes an immutable manifest and refuses to overwrite
existing artifacts unless you pass `--overwrite`.

```bash
CFG=configs/experiments/tiny_cpu_smoke.yaml   # GPU: configs/experiments/olmoe_gsm8k.yaml

# 0. Tokenize formatted prompts once (JSONL of {question_id, prompt, metadata})
python scripts/tokenize_prompts.py --config $CFG --prompts examples/toy_prompts.jsonl

# 1. Router logits from a prefill-only HF forward pass (+ optional LM stats)
python scripts/extract_router_traces.py --config $CFG

# 2. Sample pool (n=20 in GPU configs) and greedy answers (vLLM on GPU, HF on CPU)
python scripts/generate_samples.py --config $CFG --which pool
python scripts/generate_samples.py --config $CFG --which greedy

# 3. (Ablation 5) router logits over prompt + each generated response
python scripts/extract_router_traces.py --config $CFG --responses runs/tiny-cpu-smoke/samples/pool.jsonl
```

Outputs (see `design.md` section 4 for the schemas):

```text
runs/<run>/
  tokenized_prompts.jsonl (+ .manifest.json)
  router_traces/            index.jsonl + ragged safetensors shards, raw logits [L_moe, T, E]
  router_traces_response/   same, kind="prompt_response"
  samples/pool.jsonl, samples/greedy.jsonl (+ manifests)
```

Loading traces:

```python
from moe_adaptive_sampling.io import iter_traces, load_trace

for trace in iter_traces("runs/tiny-cpu-smoke/router_traces"):
    probs = trace.router_logits.float().softmax(-1)   # [L_moe, T, E]
```

## Layout

```text
src/moe_adaptive_sampling/
  config.py, types.py, keys.py, io.py   configs, data contracts, artifact keys, I/O
  models/        registry, device/dtype, HF loading, tiny synthetic models
  inference/     tokenize, HFRouterExtractor, sampling backends (hf, vllm), pipeline
  data/ prompting/ answers/ uncertainty/ policies/ baselines/ simulation/ evaluation/
                 downstream interfaces (M2-M6), not implemented yet
scripts/         CLI entry points
configs/         model and experiment YAML
tests/           CPU-only tests (pytest)
```

## Tests

```bash
pytest            # CPU, ~1s; the real vLLM test is skipped without CUDA + vLLM
pytest -m gpu     # on a GPU machine: real vLLM smoke test (first step of M3)
```
