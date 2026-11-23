# moe-adaptive-sampling

Router uncertainty as a signal for adaptive sampling in Mixture-of-Experts language models.
Prompt-only router entropy `S(q)` decides, before generation, how many self-consistency
samples a question gets.

| Document | Purpose |
|----------|---------|
| `proposal.pdf` | Research question, models, datasets, baselines, metrics |
| `design.md` | Agreed design: data contracts, interfaces, protocol (source of truth) |
| `PROGRESS.md` | Milestone status, next steps, decision log |

## Setup

CPU development (tests use tiny random models):

```bash
pip install -e ".[dev]"
```

GPU: install vLLM first (it pins torch), choosing a build that matches the NVIDIA driver
(`nvidia-smi` shows the highest supported CUDA version).

```bash
# Verified recipe (L4, driver 560 / CUDA 12.6): torch 2.7.1+cu126, transformers 4.57.6
pip install "vllm==0.10.1.1" "transformers>=4.56,<5" && pip install -e ".[gpu,dev]"

# Generic, unpinned: latest vLLM; recent wheels ship torch for CUDA 13 (driver >= 580)
pip install vllm && pip install -e ".[gpu,dev]"
```

## Pipeline

All stages read token ids from one `tokenized_prompts.jsonl`, so router traces and samples
condition on identical prompts. `--overwrite` is required to replace existing artifacts.

```bash
CFG=configs/experiments/tiny_cpu_smoke.yaml       # GPU: configs/experiments/olmoe_gsm8k.yaml
python scripts/tokenize_prompts.py      --config $CFG --prompts examples/toy_prompts.jsonl
python scripts/extract_router_traces.py --config $CFG                       # HF prefill
python scripts/generate_samples.py      --config $CFG --which pool          # vLLM (GPU) / HF (CPU)
python scripts/generate_samples.py      --config $CFG --which greedy
python scripts/extract_router_traces.py --config $CFG --responses runs/tiny-cpu-smoke/samples/pool.jsonl
```

```text
runs/<run>/
  tokenized_prompts.jsonl (+ .manifest.json)
  router_traces/            ragged safetensors shards, raw router logits [L_moe, T, E] + manifest
  router_traces_response/   same for prompt + response sequences
  samples/{pool,greedy}.jsonl (+ .manifest.json)
```

## Code structure

```text
src/moe_adaptive_sampling/
  config.py        dataclass configs, strict YAML loading
  types.py         data contracts: PromptRecord, TokenizedPrompt, RouterTrace,
                   SampleRecord, GenerationResult, downstream records
  keys.py          question_id / sample_key / trace_key builders, ids_sha1, stable_seed
  io.py            JSONL, manifests, ragged trace shards (TraceShardWriter, iter_traces)
  models/          registry (real + tiny models), device/dtype, HF loading, tiny models
  inference/       tokenize, HFRouterExtractor, sampling/{hf,vllm} backends, pipeline
  data/ prompting/ answers/            M2   (interfaces only)
  uncertainty/                         M4   (interfaces only): S(q), LM baseline
  policies/ baselines/ simulation/     M5   (interfaces only)
  evaluation/                          M3-M6 (interfaces only): metrics, latency, validation
scripts/           CLI entry points (thin wrappers over moe_adaptive_sampling.cli)
configs/           models/*.yaml, experiments/*.yaml
tests/             CPU tests on tiny models; tests/test_gpu.py needs CUDA + vLLM
```

## Building on the inference layer

Interfaces and signatures are defined in `design.md` sections 4-5; stubs raise
`NotImplementedError`. Rules for new modules:

- **Read artifacts through the verified loaders** in `inference/pipeline.py`:
  `load_tokenized_prompts_verified`, `load_generation_results_verified`, `verify_trace_dir`,
  then `io.iter_traces` / `io.load_trace`. They check model identity and file digests.
- **Never re-tokenize.** Use `TokenizedPrompt.prompt_token_ids`; compare prompts by
  `prompt_ids_sha1`.
- **Build keys with `keys.py`**: `make_sample_key(qid, "pool"|"greedy", i)`,
  `make_trace_key(qid, "prompt"|"prompt_response", sample_key)`. Grades are keyed by
  `sample_key`.
- **Router logits are raw**: `trace.router_logits` is `[L_moe, T, E]` over all routed
  experts, decoder layer ids in `trace.moe_layer_indices`, prompt tokens are
  `[0, trace.prompt_len)`. Apply softmax and entropy downstream (`uncertainty/`).
- **Write stage outputs with a manifest** (see `pipeline.py`): stage to a temp location,
  record input digests from the bytes you parsed, publish atomically.
- **Model entry points** are registry keys (`olmoe-1b-7b`, `qwen1.5-moe-a2.7b`, base
  variants, `tiny-olmoe`, `tiny-qwen2-moe`); device and dtype come from `ModelConfig`.
- Scripts that start a vLLM engine need an `if __name__ == "__main__":` guard (engines use
  `spawn`).
- Code, comments and docs are in English.

## Tests

```bash
pytest -m "not gpu"   # CPU, about 15 s
pytest -m gpu         # CUDA + vLLM: real engine, HF on CUDA, end-to-end pipeline
```
