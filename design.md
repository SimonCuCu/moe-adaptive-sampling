# Design: Router Uncertainty as a Signal for Adaptive Sampling in MoE LMs

Status: v2 (revised after Codex review of v1); compute update 2026-12-05 (sections 7.1, 7.3, 7.4, 10)
Source: `proposal.pdf`

## 1. Goal

Test whether **prompt-only router entropy** in Mixture-of-Experts (MoE) LMs predicts
question difficulty (probability that the model answers incorrectly), and whether it can
decide the number of self-consistency samples `k` **before generation starts**.

The project rests on two separate claims, which are evaluated separately:

- **C1 (error prediction)**: `S(q)` predicts that the model answers `q` incorrectly
  (AUROC against greedy error).
- **C2 (sample benefit)**: questions with high `S(q)` actually gain accuracy when going
  from 1 to `k` samples. A question the model gets wrong may stay wrong with more samples.

For each question `q`:

1. Run a prefill-only forward pass on the prompt with router outputs enabled.
2. For every prompt token `t` and MoE layer `l`, take the router distribution
   `p_{t,l}` over all `E` routed experts and compute
   `H_norm(p) = -(1 / log E) * sum_i p_i log p_i`.
3. Aggregate into a scalar score `S(q)`.
4. Policy: if `S(q) > tau`, draw `k` samples and majority-vote; else draw 1 sample.
   A multi-level policy `k = f(S(q))` is explored **only if** the binary policy works
   (conditional, per the proposal).

All experiments are inference-only. Each question gets **one** pool of 20 sampled answers
plus one greedy answer; every method is simulated offline from this pool.

## 2. Scope and non-goals

In scope: OLMoE-1B-7B (primary), Qwen1.5-MoE-A2.7B (secondary); GSM8K, MATH-500,
ARC-Challenge (optional); baselines in Section 7; metrics: accuracy, average tokens per
question, sampling rounds, p50/p95 latency, AUROC of `S(q)` vs. error.

Non-goals: training or fine-tuning, changing routing, extracting router logits from inside
vLLM (future work, Section 10), serving-grade systems work.

## 3. Key design decisions

| # | Decision | Rationale |
|---|----------|-----------|
| D1 | **Two inference frameworks**: HF Transformers for router extraction, vLLM for sampling. | Matches the proposal. HF exposes router logits via `output_router_logits=True`; vLLM gives fast parallel sampling and realistic latency. |
| D2 | **Tokenize once into a persisted artifact** (`tokenized_prompts.jsonl`). A separate tokenize step loads only the tokenizer. The router CLI and the sampling CLI both read token ids from this file; neither re-tokenizes. vLLM gets `TokensPrompt(prompt_token_ids=...)` and never loads an HF model. | Router traces and samples are guaranteed to use the identical prompt. Tokenizer revision and template settings are recorded once. |
| D3 | **Deterministic token-id hash**: `sha1(",".join(str(i) for i in ids).encode("ascii")).hexdigest()`. Stored in every downstream record and checked on load. | Detects any prompt drift between artifacts. |
| D4 | **Store raw router logits over all `E` routed experts** (per MoE layer, per token, `float16` on disk). Top-k alone is never stored instead. | Layer selection, aggregation and entropy variants are ablations and must be recomputed offline. Top-k cannot recover the full-distribution entropy. |
| D5 | **Explicit artifact keys** (Section 4.1): traces are keyed by question + trace kind + source sample; samples by question + source + index. | Prompt-only and prompt+response traces of the same question, and greedy vs. pool index 0, must not collide. |
| D6 | **LM next-token statistics** (log-prob of the actual next prompt token, predictive entropy over the vocabulary) are computed **inside** the extraction pass. Off by default in library code, but **on** in every M3 experiment config. | Needed for the word-prediction baseline. They cannot be recovered later without storing full vocabulary logits. The baseline *score* itself is downstream. |
| D7 | **Sampling backend abstraction** (`SamplingBackend`) with `VLLMSamplingBackend` (GPU) and `HFSamplingBackend` (CPU reference and tests). Both produce the same record schema. | Local development runs on CPU without vLLM. GPU runs use vLLM through the same interface. |
| D8 | **Model registry** with canonical keys (`olmoe-1b-7b`, `qwen1.5-moe-a2.7b`) mapping to HF ids and revisions, plus synthetic tiny models (`tiny-olmoe`, `tiny-qwen2-moe`) built offline from a config with random weights. | Same entry points on GPU and CPU. Tests never need network access or real weights. |
| D9 | Device and dtype are config fields (`device: auto|cuda|cpu|mps`, `dtype: auto|bfloat16|float16|float32`, `device_map`, vLLM `tensor_parallel_size`, `gpu_memory_utilization`, `max_model_len`, `enable_prefix_caching`). `auto` resolves to CUDA + bf16 when available, else CPU + fp32. | The GPU interface stays identical to the proposal. CPU is only a fallback. |
| D10 | Dataset loading and prompt templating are upstream of inference. Inference consumes `TokenizedPrompt` records. | Decouples M1 (inference) from M2 (data and prompting). |
| D11 | **Calibration and test splits** are disjoint and assigned by a hash of `question_id`, so they do not depend on row order. Checkpoint, template, layer set, aggregation, `k` and `tau` are all frozen on the calibration split. | Proposal: the threshold is "determined by testing on a small separate set of questions". This also prevents test-set leakage through any other design choice. |
| D12 | Each run writes a `manifest.json` (config, model id and revision, tokenizer revision, dataset revision, git commit, library versions, seeds). | Reproducibility. Pools are generated once and reused. |

## 4. Data contracts

### 4.1 Keys

```text
question_id   "<dataset>/<split>/<native_id>"      native_id comes from the dataset, not row order
sample_key    (question_id, source, sample_index)  source in {"pool", "greedy"}
                                                   string form: "<question_id>#<source>#<sample_index>"
trace_key     (question_id, kind, source_sample)   kind in {"prompt", "prompt_response"}
                                                   source_sample = sample_key string, or "-" for kind="prompt"
                                                   string form: "<question_id>#<kind>#<source_sample>"
grade_key     sample_key                           grading is per sample
```

### 4.2 Records

```text
TokenizedPrompt     question_id, prompt_text, prompt_token_ids [T_p], prompt_ids_sha1,
                    tokenizer: {name_or_path, revision, add_special_tokens,
                                chat_template_applied, chat_template_sha1}
                    template: {name, version}, metadata
                    Invariant: exactly the ids the template produces; no extra BOS/EOS
                    is added by any later stage.

RouterTrace         trace_key, model_key, model_revision, prompt_ids_sha1,
                    input_ids        [T]           prompt ids, then response ids if kind=prompt_response
                    prompt_len       int           positions [0, prompt_len) are prompt,
                                                   [prompt_len, T) are response
                    moe_layer_indices [L_moe]      decoder layer index of each MoE layer
                    router_logits    [L_moe, T, E] raw logits over all routed experts
                    num_experts E, top_k
                    lm_token_logprobs [T-1]  optional, entry t = log p(input_ids[t+1] | input_ids[:t+1])
                    lm_entropy        [T]    optional, entry t = entropy of p(. | input_ids[:t+1])
                    timing: {prefill_seconds, batch_size, device}

SampleRecord        sample_key, prompt_ids_sha1, text, token_ids (exact generated ids),
                    num_tokens, finish_reason, cumulative_logprob (optional)

GenerationResult    question_id, source, prompt_ids_sha1, samples [SampleRecord],
                    sampling_params, timing: {wall_seconds, batch_size, backend}

--- downstream (interfaces only in M1) ---
ScoredQuestion      question_id, scores {name -> float}   (S(q) variants, baselines)
GradedSample        sample_key, extracted_answer (None if unparseable), is_correct
PolicyDecision      question_id, k, rounds
QuestionTiming      question_id, method, components {router_prefill, scoring, decision,
                    rounds: [{batch_size, wall_seconds}]}, total_seconds
SimulationResult    method, per question {answer, correct, tokens, rounds, latency}
```

### 4.3 On-disk layout

```text
runs/<run_name>/
  manifest.json
  tokenized_prompts.jsonl             # TokenizedPrompt, one per question
  tokenized_prompts.manifest.json     # tokenizer/model provenance + output sha1 (binds later stages)
  router_traces/                      # kind="prompt"
    manifest.json
    index.jsonl                       # trace_key -> {shard, record_id, T, prompt_len, ...}
    shard_00000.safetensors           # ragged records, see below
  router_traces_response/             # kind="prompt_response" (ablation 5), same layout
  samples/
    pool.jsonl                        # GenerationResult, source="pool",   n=20, temperature > 0
    pool.manifest.json
    greedy.jsonl                      # GenerationResult, source="greedy", n=1,  temperature = 0
    greedy.manifest.json
  latency/                            # QuestionTiming records (M6)
  scores/  grades/  simulations/      # downstream (M4-M5)
```

**Ragged safetensors layout.** Traces have different lengths, so each record gets its
own tensor keys inside a shard: `"<record_id>/router_logits"`, `"<record_id>/input_ids"`,
`"<record_id>/lm_token_logprobs"`, `"<record_id>/lm_entropy"`. `record_id` is a
zero-padded integer that is unique within the shard. Scalars and strings live in
`index.jsonl`. Loading one trace reads only its own tensors.

## 5. Module layout

```text
src/moe_adaptive_sampling/
  config.py                 # dataclass configs + YAML loading           [M1]
  types.py                  # data contracts from Section 4              [M1]
  keys.py                   # key construction, id hashing               [M1]
  io.py                     # JSONL + ragged safetensors trace I/O       [M1]
  models/
    registry.py             # ModelSpec registry (real + tiny)           [M1]
    device.py               # device / dtype resolution                  [M1]
    loading.py              # HF model + tokenizer loading               [M1]
    tiny.py                 # offline tiny random MoE models + tokenizer [M1]
  inference/
    tokenize.py             # PromptRecord -> TokenizedPrompt            [M1]
    router_extractor.py     # HFRouterExtractor -> RouterTrace           [M1]
    sampling/
      base.py               # SamplingParams, SamplingBackend ABC        [M1]
      hf_backend.py         # HFSamplingBackend (CPU reference)          [M1]
      vllm_backend.py       # VLLMSamplingBackend (GPU)                  [M1]
      factory.py            # build_sampling_backend(config)             [M1]
    pipeline.py             # run_tokenize / run_router_extraction /     [M1]
                            # run_sampling
  data/                     # GSM8K, MATH-500, ARC-C loaders + splits    [M2, interface in M1]
  prompting/                # CoT / chat templates -> PromptRecord       [M2, interface in M1]
  answers/                  # extraction, normalization, voting, grading [M2, interface in M1]
  uncertainty/              # normalized entropy, layers, aggregation,   [M4, interface in M1]
                            # S(q); LM-uncertainty baseline
  policies/                 # binary threshold, multi-level, calibration [M5, interface in M1]
  baselines/                # fixed SC, Adaptive-Consistency, ESC,       [M5, interface in M1]
                            # random allocation
  simulation/               # replay policies over the sample pool       [M5, interface in M1]
  evaluation/               # accuracy, tokens, rounds, AUROC, latency,  [M4-M6, interface in M1]
                            # artifact validation
scripts/
  tokenize_prompts.py       # prompts.jsonl -> tokenized_prompts.jsonl   [M1]
  extract_router_traces.py  # tokenized_prompts.jsonl -> router_traces/  [M1]
  generate_samples.py       # tokenized_prompts.jsonl -> samples/*.jsonl [M1]
configs/
  models/*.yaml             # olmoe-1b-7b, qwen1.5-moe-a2.7b, tiny-*     [M1]
  experiments/*.yaml        # per-run configs                            [M1+]
tests/                      # CPU-only tests with tiny models            [M1]
```

### 5.1 Inference interfaces (M1)

```python
def tokenize_prompts(prompts: list[PromptRecord], tokenizer, cfg: TokenizeConfig) -> list[TokenizedPrompt]: ...

class HFRouterExtractor:
    def __init__(self, model_config: ModelConfig, cfg: RouterExtractionConfig): ...
    def extract(self, prompts: list[TokenizedPrompt],
                responses: list[SampleRecord] | None = None) -> list[RouterTrace]: ...

class SamplingBackend(ABC):
    def generate(self, prompts: list[TokenizedPrompt], params: SamplingParams,
                 source: str) -> list[GenerationResult]: ...

def build_sampling_backend(model_config: ModelConfig, cfg: SamplingBackendConfig) -> SamplingBackend: ...
```

Extraction details:

- Batched prefill with right padding. Valid positions come from `attention_mask`. HF
  returns one tensor per MoE layer of shape `(B*T, E)`, reshaped to `(B, T, E)`, and
  padded positions are dropped.
- `moe_layer_indices` come from the model config. This handles models where only some
  decoder layers are sparse (Qwen2-MoE `mlp_only_layers` / `decoder_sparse_step`).
- Qwen1.5-MoE: the shared-expert sigmoid gate is **not** part of the routed
  distribution, so `E` is the number of routed experts (60). OLMoE: `E = 64`, top-8.
- Forward uses `use_cache=False` under `torch.inference_mode()`. Only one position of LM
  logits is kept unless LM stats are requested; LM stats are computed chunk-wise so full
  `[B, T, V]` logits are never materialized at once on the GPU.
- `kind="prompt_response"` traces concatenate the prompt ids with the exact generated
  `token_ids` of the source sample (no re-tokenization of text).

### 5.2 Downstream interfaces (stubs in M1)

```python
# uncertainty/
normalized_entropy(probs, dim=-1) -> Tensor
select_layers(trace, spec: Literal["early","late","all"] | list[int]) -> Tensor
aggregate_tokens(values, how: Literal["mean","max"]) -> float
router_uncertainty_score(trace, cfg) -> float          # S(q)
lm_uncertainty_score(trace, cfg) -> float              # word-prediction baseline
# answers/
extract_answer(text, dataset) -> str | None
is_correct(pred, gold, dataset) -> bool
majority_vote(answers) -> str | None                    # deterministic ties, see 7.3
# policies/
ThresholdPolicy(tau, k).decide(score) -> int
MultiLevelPolicy(taus, ks).decide(score) -> int
calibrate_threshold(scores, errors, target: TargetErrorRate | TargetAvgSamples) -> float
# baselines/
fixed_self_consistency(pool, k)
adaptive_consistency(pool, stopping_criterion, ...)
early_stopping_sc(pool, window_size, max_samples)
random_allocation(pool, mean_k, seed)
# simulation/ and evaluation/
simulate(method, pool, scores) -> SimulationResult
auroc(scores, errors) -> float
latency_summary(question_timings) -> dict              # percentiles over question totals
validate_artifacts(run_dir) -> ValidationReport        # M3 gate
```

## 6. Milestones

| Milestone | Deliverables | Exit criteria |
|-----------|--------------|---------------|
| **M0 Design** | `design.md`, repo skeleton | Design reviewed and agreed. |
| **M1 Inference foundation** | Config, registry, device handling, tiny models, tokenize step, `HFRouterExtractor`, `HFSamplingBackend`, `VLLMSamplingBackend`, keys + I/O, CLIs, downstream stubs | CPU tests in Section 8 pass on tiny OLMoE and tiny Qwen2-MoE. The vLLM backend is import-guarded and tested against a fake engine. GPU entry points accept `olmoe-1b-7b` and `qwen1.5-moe-a2.7b`. |
| **M2 Data and prompting** | Dataset loaders (GSM8K test, MATH-500, ARC-C) with pinned dataset revisions, gold answers and hash-based calibration/test split; CoT templates (chat vs. few-shot) with question-token span metadata; answer extraction and grading | Gold answers parsed for 100% of items. Grader unit tests on known edge cases (MATH `\boxed{}`, fractions, ARC letters). Split assignment is unchanged when rows are shuffled. |
| **M3 Artifact generation (GPU)** | **First**: a real GPU smoke test of both backends on ~10 questions. Then router traces (with LM stats on) for all questions, and a pool of 20 + 1 greedy sample per question via vLLM; manifests | `validate_artifacts` passes: every question has exactly one prompt trace and exactly 20 unique pool samples + 1 greedy sample; checkpoint, tokenizer and `prompt_ids_sha1` match across all artifacts; router logits are finite and cover all `E` experts; LM stats are present and aligned with `input_ids`. |
| **M4 Uncertainty scoring** | Normalized entropy, layer selection, mean/max aggregation, `S(q)`; LM-uncertainty baseline; AUROC vs. greedy error (C1) and vs. pool-majority error | AUROC table per model x dataset x layer set x aggregation, with layer and aggregation chosen on calibration only. |
| **M5 Policies and simulation** | Binary policy (multi-level only if binary works); calibration with target error rate or target average `k`; fixed SC (k=5,10,20), Adaptive-Consistency, ESC, random allocation at the same mean `k`, all replayed from the pool | Accuracy vs. average-tokens curves; method table with mean rounds; C2 analysis (paired accuracy gain from 1 to k in high- and low-score groups). |
| **M6 Latency** | Question-level timings (Section 7.4) at the actual chosen `k` and actual round batch sizes; router-extraction overhead; a small directly timed end-to-end policy run | p50/p95 per method computed from question totals; replay numbers labeled as estimates and checked against the direct run. |
| **M7 Ablations and second model** | Proposal ablations 1-5; Qwen1.5-MoE replication; threshold transfer across datasets | Final figures, tables and write-up. |

## 7. Experimental protocol

### 7.1 Generation

- Pool: `n=20`, `temperature=0.7`, `top_p=0.95` (configurable), `max_tokens` per dataset
  (GSM8K 512, MATH 1024), fixed seed per question.
- Greedy: separate run, `temperature=0`, `n=1`, `source="greedy"`.
- Bulk generation runs HF extraction and vLLM sampling as separate processes, so only one
  copy of the model is on the GPU at a time and vLLM gets `gpu_memory_utilization` 0.9.
  One L4 (24 GB) should hold OLMoE this way (to be verified by the pilot). HF and vLLM
  share a GPU only in the latency runs (7.4). A pilot on 25 questions per dataset with the
  bulk configs (`scripts/run_pilot.py`) measures fit, time and disk before the full run;
  its time extrapolation is a range under a stated linear assumption, not a guarantee.

### 7.2 Simulation

- A method that needs `k` samples takes pool samples `0..k-1`, so methods share samples
  and are directly comparable. Tokens = sum of `num_tokens` over the samples used.
- **The `k=1` branch** uses pool sample 0 (a stochastic sample) by default. A variant that
  uses the greedy sample instead is reported separately. The standalone accuracy of both
  `k=1` options is reported.
- Rounds follow each algorithm's own schedule. Router policy and fixed SC: 1 round.
  ESC: rounds of `window_size` until a window is unanimous or `max_samples` is reached.
  Adaptive-Consistency: its own stopping criterion with its own step size. The final
  partial round uses its actual batch size. Mean rounds are reported for every method.
- Random allocation baseline: assign `k` samples to a random subset of questions so that
  the mean `k` matches the router policy. This tests whether `S(q)` beats chance at the
  same budget.

### 7.3 Answers and voting

- Answer extraction: the contents of the last complete `\boxed{}`; only if there is none,
  the answer after the last "The [final] answer is" / "The final answer:" phrase (GSM8K: the
  stated number; after the last "=" of a calculation; none for a bare calculation). The same rule applies to every sample and method (2026-12-05;
  OLMoE-Instruct often ends with that phrase instead of a box).
- Unparseable answers are `None`. They are excluded from voting. If all answers are
  `None`, the question is counted as incorrect.
- Ties are broken by the answer whose first occurrence has the lowest sample index.

### 7.4 Latency

- **Question-level timing.** For each question and each method, record the timed
  components at the method's actual chosen `k` (and, for AC/ESC, the actual per-round
  batch sizes, including the final partial round). Components: HF router prefill,
  scoring, policy decision, and each vLLM call. Totals are formed per question first;
  p50/p95 are computed over those totals. Percentiles of components are never added.
- **Measurement setup.** Batch size 1, warmed engines (discard the first N requests),
  `torch.cuda.synchronize()` around HF timings, wall-clock timing around each vLLM call.
  On one L4 (our GPU, 2026-12-05) the HF model and the vLLM engine do not fit together, so
  HF router prefill and the vLLM calls are timed in separate processes on the same GPU type
  and summed per question. If a 40 GB GPU is available, a co-resident run (vLLM
  `gpu_memory_utilization` lowered so both fit) is the optional direct check, OLMoE only.
  vLLM prefix caching is **disabled** for the main numbers so repeated prompts do not get
  free prefill.
- **Replay vs. direct.** Latency computed by combining per-question component timings
  is labeled an **estimate**. A small directly timed run of each policy end to end, on a
  subset, validates the estimate. "Measured end-to-end latency" is only claimed for the
  direct run.
- Both a "sequential" number (separate HF prefill included) and an "ideal" number
  (router prefill removed) are reported to bound the redundant-prefill cost.

### 7.5 Analyses

- C1: AUROC of `S(q)` against greedy error (primary) and pool-majority error (secondary),
  compared with the LM-uncertainty baseline.
- C2: for high- and low-score groups, the paired accuracy gain when going from 1 sample
  to `k` samples on the same questions.

## 8. Testing strategy (M1, CPU-only)

- Tiny models: `tiny-olmoe` and `tiny-qwen2-moe` with random weights, built from config,
  character-level tokenizer, no network access.
- Tokenization: ids are identical across the tokenize step, the extractor and both
  sampling backends for prompts of unequal length; no extra BOS/EOS is added anywhere;
  the hash is stable.
- Extractor: shapes; batched vs. single-prompt logits match (padding invariance);
  router probabilities sum to 1; `moe_layer_indices` match the config; all `E` experts
  are stored; `prompt_response` traces use the exact generated ids and the correct
  boundary.
- LM stats: compared with a reference computed from full logits, with pads excluded and
  the next-token shift checked.
- I/O: a round trip of a shard holding two traces of different lengths for one question
  (`prompt` and `prompt_response`), plus a trace of another question; keys do not collide.
- Sampling: `n` samples per prompt; greedy determinism; seed reproducibility; greedy and
  pool sample 0 have distinct keys.
- vLLM backend: argument and result mapping tested with a fake `LLM` engine on CPU. The
  real engine is tested on GPU at the start of M3.
- Downstream stubs exist with the agreed signatures and raise `NotImplementedError`.

## 9. Agreed review outcomes (v1 -> v2)

1. Persisted `TokenizedPrompt` artifact consumed by both CLIs; deterministic id hash.
2. Explicit trace, sample and grade keys; ragged safetensors layout; all `E` logits kept;
   LM-stats and fake-engine tests.
3. LM stats on in M3 configs; M3 validation gate; stable dataset revisions and
   order-independent splits.
4. Question-level latency at actual `k` and actual round sizes; percentiles over totals;
   replay labeled as an estimate and validated with a direct run.
5. All choices frozen on calibration; deterministic voting; explicit `k=1` branch;
   random-allocation baseline; C1 and C2 analyzed separately; multi-level is conditional.

## 10. Risks and open questions

1. **Base vs. instruct checkpoints.** Default: instruct (`OLMoE-1B-7B-0924-Instruct`,
   `Qwen1.5-MoE-A2.7B-Chat`) with the chat template. Base models with few-shot CoT are a
   config switch. Decided on calibration in M2.
2. **Router trace storage.** About 2 MB per question for OLMoE with 1k-token prompts in
   float16 (16 x 1000 x 64 x 2 B). Fine for <= 2k questions per dataset.
3. **Numerical mismatch between HF and vLLM kernels** (bf16, fused MoE). Token ids are
   identical by construction; small numerical differences are accepted.
4. **Redundant prefill.** Router extraction inside vLLM would remove it. Out of scope;
   the latency protocol reports both bounds.
5. **Few-shot exemplars dominate prompt tokens** and could wash out the question signal.
   Mitigation: also compute `S(q)` over question tokens only, using span metadata from
   the prompt builder (M2/M4).
6. **GPU budget** (2026-12-05). One L4 (24 GB) is available, at most 40 GB, no 80 GB.
   OLMoE runs on an L4 with separate processes (7.1; confirmed by the 2026-12-05 pilot:
   vLLM peak 21.2 of 22.5 GiB). Qwen1.5-MoE (about 29 GB in bf16)
   needs a 40 GB GPU or two L4s. The co-resident direct latency check of 7.4 fits only
   OLMoE on a 40 GB GPU; on an L4 latency is limited to component timings (an estimate).
