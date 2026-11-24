# Progress

Status, plan and decisions for the project. Milestone definitions and exit criteria live
in `design.md` section 6; this file tracks where we are against them.

- Last updated: 2026-11-23
- Active branch: `inference_test`

## How to update this file

- Change a milestone's **State** only when its exit criteria in `design.md` are met
  (`done`) or work has started (`in progress`).
- Add checklist items under the milestone; mark them `[x]` with the commit that did it.
- Append to the decision log (newest last). Do not rewrite past entries.
- Keep dates absolute (YYYY-MM-DD).

## Milestones

| ID | Milestone | State | Notes |
|----|-----------|-------|-------|
| M0 | Design | done | `design.md` v2, reviewed by Codex |
| M1 | Inference foundation (HF + vLLM) | done | CPU + tiny-model GPU verified (`97920b9`) |
| M2 | Data and prompting | in progress | GSM8K + MATH-500 loaders, split, chat CoT prompt, extraction, grading |
| M3 | Artifact generation (GPU) | not started | starts with a real OLMoE GPU smoke test |
| M4 | Uncertainty scoring, S(q) | in progress | S(q), per-layer, max, LM baseline, AUROC |
| M5 | Policies and simulation | in progress | threshold policy, calibration, simulator, all baselines |
| M6 | Latency | not started | protocol in `design.md` 7.4 |
| M7 | Ablations and second model | not started | |

## M1 Inference foundation

Done:

- [x] Config, model registry, device/dtype resolution, tiny synthetic models (`1eeb297`)
- [x] Tokenize-once stage with persisted `TokenizedPrompt` and id hash (`1eeb297`)
- [x] `HFRouterExtractor`: raw router logits over all experts, chunked LM stats,
      prompt+response traces (`1eeb297`)
- [x] Sampling backends: `HFSamplingBackend` (CPU reference), `VLLMSamplingBackend` (`1eeb297`)
- [x] Keys, ragged safetensors shards, manifests, provenance binding, atomic publish,
      input digests from parsed bytes (`1eeb297`)
- [x] Downstream interface stubs (`1eeb297`)
- [x] GPU verification with tiny models on an L4 (`97920b9`): real vLLM engine for both
      tiny architectures, HF extraction on CUDA vs CPU, end-to-end pipeline with vLLM

- [x] `VLLMConfig.extra` can no longer override managed engine arguments (`97920b9`)
- [x] Tiny model sources versioned (`synthetic/tiny-*-v2`) so artifacts from older in-memory
      tiny models fail the provenance check (`97920b9`). A materialized tiny model is
      identified by its `local_path`, so regenerate saved tiny checkpoints into a new,
      version-specific directory.

Open:

- [x] Codex review of the GPU fixes: OK, no blocking findings (2026-11-23)
- [x] Commit the GPU fixes to `inference_test` (`97920b9`)

M1 meets its exit criteria (Codex review, 2026-11-23). The items below belong to later
milestones; no new inference subsystem is needed before M2.

## M2 Data and prompting

Ported from the router-method scripts (`moe_router_project_true/`, `moe_router_project/`).
Each item notes where the code came from.

Done:

- [x] `data.load_dataset_questions`: GSM8K test (1,319) and MATH-500 (500), all gold answers
      parsed; MATH-500 ids from `unique_id` (`aa90495`; ported from `dataset.py`)
- [x] `data.assign_split`: hash of `question_id`, independent of row order (`aa90495`; new)
- [x] `prompting.ChatCoTTemplate` (asks for `\boxed{}`) and `build_prompts` (`aa90495`; new)
- [x] `answers.extract_answer`: last `\boxed{...}`, nested braces kept (`aa90495`; adapted
      from `utils.extract_answer`, which read `Final answer:`)
- [x] `answers.normalize_answer` (`aa90495`; `utils.normalize` as is)
- [x] `answers.is_correct`, `grade_samples`; graded samples carry `num_tokens` (`aa90495`;
      adapted from `grade.py`)
- [x] `answers.majority_vote` (`aa90495`; `utils.majority_vote` as is)

Open:

- [x] Grader unit tests on edge cases (MATH `\boxed{}`, fractions): `tests/test_answers.py` (`aa90495`)
- [x] Pin dataset revisions: `data.base.PINNED_REVISIONS` (gsm8k `740312a`, math500 `6e4ed1a`)
- [ ] ARC-Challenge loader (optional dataset)
- [ ] `FewShotCoTTemplate` (only needed for base checkpoints)
- [x] `datasets` is an optional extra (`pip install -e '.[data]'`), imported inside the loader
      like vLLM, so the package imports without it
- [x] Script: dataset -> `questions.jsonl` + `prompts.jsonl`: `scripts/prepare_questions.py` (`aa90495`)

## M4 Uncertainty scoring, S(q)

Done (checked against the original `router_scores.py` on both tiny models):

- [x] `normalized_entropy` (uses the model's real E, not a fixed 64), `select_layers`
      (all / early / late / list), `token_mask` (prompt / response),
      `router_uncertainty_score` (layer mean or max, then token mean or max) (`aa90495`)
- [x] `RouterScoreConfig.skip_leading_tokens` and `LMScoreConfig.skip_leading_tokens`
      (the original `n_prefix`) (`aa90495`)
- [x] `lm_uncertainty_score`: mean NLL (= log perplexity), mean / max entropy (`aa90495`)
- [x] `evaluation.auroc` (`aa90495`; from `evaluate.py`)

Open:

- [x] Script: score stored prompt traces -> `scores/router_scores.jsonl`: `scripts/score_router_traces.py` (`aa90495`)
- [x] `skip_leading_tokens` per model, measured with the repo's tokenize path: OLMoE-Instruct 6
      (`<|endoftext|><|user|>\n`), Qwen1.5-MoE-Chat 14 (default system prompt + `<|im_start|>user\n`).
      The trailing assistant prefix (OLMoE 7, Qwen 5 tokens) and the CoT instruction are still
      scored; the question-only span below would remove them.
- [ ] Question-only token span (`span="question"`, design risk 5)
- [ ] AUROC table on real traces (exit criterion; needs M3)

## M5 Policies and simulation

Done (checked against the original `baselines.py` / `router_method.py` on 1,200 fake
questions: identical per question):

- [x] `ThresholdPolicy` (`aa90495`; from `gated`)
- [x] `calibrate_threshold`: target average k (from `tau_threshold`) and target error
      rate (new) (`aa90495`)
- [x] `simulate` for router_threshold, single, fixed_sc, adaptive_consistency, esc, random
      (`aa90495`)
- [x] Baselines: single sample, fixed SC, Adaptive-Consistency (beta), ESC, random
      allocation (`aa90495`; from `baselines.py`)
- [x] `accuracy`, `average_tokens`, `mean_rounds`, `paired_gain` (`aa90495`)

Open:

- [x] Script: run every method at each budget, print the table, save results and the plot:
      `scripts/make_results.py`, from the original `evaluate.py` main (`aa90495`)
- [ ] `MultiLevelPolicy` (only if the binary policy works)
- [ ] Other Adaptive-Consistency stopping criteria (only beta is implemented)
- [ ] Accuracy-vs-tokens curves and the C2 analysis on real data (exit criterion; needs M3)

## Before M3 bulk generation

- [ ] Pin full model and tokenizer commit SHAs in `configs/experiments/*.yaml`; both
      backends record them as provenance (replaces automatic vLLM commit discovery).
- [ ] Prompt-length preflight: tokenized prompt length + `max_tokens` must fit the engine
      context (e.g. `max_model_len` 4096 with `max_tokens` 512 allows prompts up to 3584).
      Overlong-prompt policy (revisable, see the decision log 2026-11-23):
      - **Current choice: raise `max_model_len` to the model's native context.**
        OLMoE-1B-7B: 4096 (already the maximum, no headroom). Qwen1.5-MoE-A2.7B: 32768
        (set in `configs/experiments/qwen_moe_gsm8k.yaml`; lower it if the KV cache does
        not fit the target GPU).
      - Kept as alternatives if prompts still overflow at the native limit:
        drop the question (report how many) or truncate few-shot exemplars (keep the
        question intact; record the template change in the manifest).
- [ ] Pilot on the target GPU: about 10 real OLMoE questions through the existing CLIs
      (tokenize, extract, pool, greedy).
- [x] Implement `evaluation.validate_artifacts` (uncommitted): complete question set, one
      finite full-E trace with aligned LM stats per question, 20 pool + 1 greedy samples,
      matching identities; reports every problem, never raises. CLI:
      `python scripts/validate_artifacts.py --run-dir <run> --questions <questions.jsonl>`
      (`--pool-size` for non-default runs, `--skip-tensors` for a fast check).
- [ ] Run `validate_artifacts` on the pilot and on the full run.

## Owned by later milestones

- M6: batch-size-1, warmed, end-to-end timing at the actual `k` and rounds, with
  synchronized HF costs. M1 batch timings do not give per-question policy latency.

## Verified environments

| Environment | Stack | Result |
|-------------|-------|--------|
| macOS, CPU | torch 2.11, transformers 5.7 | CPU suite passes |
| GCP L4 (24 GB), driver 560 / CUDA 12.6 | vLLM 0.10.1.1, torch 2.7.1+cu126, transformers 4.57.6 | CPU + GPU suites pass (108 tests, 6 GPU) |

The L4 is a test machine only. Real-model runs (M3 onward) will use a larger GPU.

## Next steps

1. Commit the M2 / M4 / M5 work above to `inference_test`.
2. M2 / M4 / M5: the remaining open items above.
3. M3: complete "Before M3 bulk generation" above, then bulk generation.

## Decision log

| Date | Decision | Why |
|------|----------|-----|
| 2026-11-22 | Design v2 locked after Codex review | tokenize once, explicit keys, M3 gate, question-level latency |
| 2026-11-22 | Inputs are verified against manifests; digests come from parsed bytes | Codex review found cross-model and race-condition provenance errors |
| 2026-11-23 | On driver 560 use vLLM 0.10.1.1 (torch cu126) | newer vLLM ships torch for CUDA 13, which needs driver >= 580 |
| 2026-11-23 | Tiny models use `head_dim` 64 | vLLM falls back to FlexAttention for `head_dim` 8, and that path crashes |
| 2026-11-23 | vLLM engines default to `spawn` | a forked engine core cannot use CUDA once the parent touched the driver |
| 2026-11-23 | Latency protocol (`design.md` 7.4) unchanged | the L4 cannot hold HF + vLLM OLMoE together, but it is test-only; the target GPU is larger |
| 2026-11-23 | `VLLMConfig.extra` rejects managed engine arguments | an override would make provenance describe a different model or cache policy |
| 2026-11-23 | Tiny model sources carry a version suffix (`-v2`) | changed in-memory synthetic weights must not reuse old artifacts under unchanged keys; saved tiny checkpoints use version-specific directories |
| 2026-11-23 | M1 accepted as complete; M2 can start | Codex review: exit criteria met on the supplied configs |
| 2026-11-23 | Overlong prompts: raise `max_model_len` to the native context (OLMoE 4096, Qwen 32768); drop / truncate-exemplars kept as revisable alternatives | user choice; OLMoE has no headroom above 4096, so the alternatives may still be needed for it |
| 2026-11-23 | Answers are written as `\boxed{}` for GSM8K and MATH; extraction takes the last box | one format for both datasets; replaces the `Final answer:` format of the original scripts |
| 2026-11-23 | `GradedSample` carries `num_tokens` | the simulator needs sample lengths to count token cost, and only receives graded samples |
| 2026-11-23 | `--skip-leading-tokens`: 6 for OLMoE-Instruct, 14 for Qwen1.5-MoE-Chat | the chat-template prefix is identical for every question, so it carries no signal; counts measured from the tokenizers |
