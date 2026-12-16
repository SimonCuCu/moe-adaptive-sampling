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
# Verified recipe (L4; NVIDIA driver 560 / CUDA 12.6 and driver 580 / CUDA 13.0):
# vllm 0.10.1.1, torch 2.7.1+cu126, transformers 4.57.6, datasets 3.6.0, huggingface-hub 0.36.2
pip install "vllm==0.10.1.1" "transformers==4.57.6" "huggingface-hub<1.0"
pip install -e ".[gpu,data,dev]"   # the data extra pins datasets<4 (datasets 4+ pulls transformers 5)
pip check

# Generic, unpinned: latest vLLM; recent wheels ship torch for CUDA 13 (driver >= 580)
pip install vllm && pip install -e ".[gpu,data,dev]"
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

## GPU pilot (one L4)

Before bulk generation, run every stage on the first 25 questions of GSM8K and MATH-500
with the bulk-run configs (`configs/experiments/olmoe_{gsm8k,math500}.yaml`; only the run
folder changes), then read the report:

```bash
python scripts/run_pilot.py                      # OLMoE on GSM8K + MATH-500, 25 questions each
cat runs/pilot/olmoe-1b-7b/pilot_report.md
```

Each stage (prepare, tokenize, prompt traces, pool, greedy, greedy response traces,
validate, score) runs in its own process, as in bulk generation: HF extraction and vLLM
sampling never share the GPU, so one L4 (24 GB) holds OLMoE (verified 2026-12-05: vLLM peak
21.2 GiB, about 15 min for the default pilot; results in `PROGRESS.md`). The input is checked before any GPU work: cached pilot data with more questions
than `--limit` is refused. The report lists per-stage wall time, GPU memory at start and
peak, host-RAM peak, truncation, missing `\boxed{}` answers, accuracy, artifact sizes, disk
before and after, and a low-high time range and disk extrapolated to the full datasets
(1,319 + 500 questions) under the linear assumption stated in the report. Each dataset ends
`ok`, `invalid`, `failed` or `summary_error`; estimates are withheld and the script exits
non-zero unless all are `ok`. Logs go to `runs/pilot/olmoe-1b-7b/logs/`. Options:
`--limit`, `--runs dataset=config ...`, `--overwrite`, `--no-install-size`,
`--no-response-traces` (with `--overwrite`, only on a fresh `--out-dir`); `--backend hf`
with a tiny config is a CPU dry run.

The generation configs give vLLM `gpu_memory_utilization: 0.9`. vLLM 0.10.1.1 refuses to
start unless that share of the GPU is free, so stop anything else using the card first.
Machine used: GCP g2-standard-12 (1 x L4, 12 vCPU, 48 GB RAM), 100 GB disk.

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
  data/ prompting/ answers/            M2: GSM8K / MATH-500 loaders, split, chat CoT, grading
  uncertainty/                         M4: normalized entropy, S(q), LM baseline
  policies/ baselines/ simulation/     M5: threshold policy, calibration, baselines, simulator
  evaluation/                          metrics, AUROC, validate_artifacts; latency (M6) not yet
  pilot.py         one-command GPU pilot (scripts/run_pilot.py)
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
