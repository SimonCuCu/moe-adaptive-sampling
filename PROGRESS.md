# Progress

Status, plan and decisions for the project. Milestone definitions and exit criteria live
in `design.md` section 6; this file tracks where we are against them.

- Last updated: 2026-12-05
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
| M3 | Artifact generation (GPU) | in progress | L4 pilot passed (one L4 holds OLMoE); bulk generation not run yet |
| M4 | Uncertainty scoring, S(q) | in progress | S(q), per-layer, max, LM baseline, AUROC |
| M5 | Policies and simulation | in progress | threshold policy, calibration, simulator, all baselines |
| M6 | Latency | not started | protocol in `design.md` 7.4; on an L4, components timed in separate processes |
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
      parsed; MATH-500 ids from `unique_id` (`152a3f7`; ported from `dataset.py`)
- [x] `data.assign_split`: hash of `question_id`, independent of row order (`152a3f7`; new)
- [x] `prompting.ChatCoTTemplate` (asks for `\boxed{}`) and `build_prompts` (`152a3f7`; new)
- [x] `answers.extract_answer`: last `\boxed{...}`, nested braces kept (`152a3f7`; adapted
      from `utils.extract_answer`, which read `Final answer:`)
- [x] Answer-phrase fallback in `answers.extract_answer` (uncommitted): only when there is no
      complete `\boxed{}`, take the answer after the last "The [final] answer is" / "The final
      answer:" (GSM8K: the stated number, the result after the last "=" of a calculation, none for a bare calculation). Same rule for pool, greedy and every
      method. On the L4 pilot (25 questions each, pool n=20): missing answers GSM8K 17.0% ->
      0.4%, MATH-500 19.8% -> 2.2%; pool accuracy 27.6% -> 35.6% (+40 samples) and 8.8% ->
      10.6% (+9); greedy unchanged (36.0%, 8.0%).
- [x] `answers.normalize_answer` (`152a3f7`; `utils.normalize` as is)
- [x] `answers.is_correct`, `grade_samples`; graded samples carry `num_tokens` (`152a3f7`;
      adapted from `grade.py`)
- [x] `answers.majority_vote` (`152a3f7`; `utils.majority_vote` as is)

Open:

- [x] Grader unit tests on edge cases (MATH `\boxed{}`, fractions): `tests/test_answers.py` (`152a3f7`)
- [x] Pin dataset revisions: `data.base.PINNED_REVISIONS` (gsm8k `740312a`, math500 `6e4ed1a`)
- [ ] ARC-Challenge loader (optional dataset)
- [ ] `FewShotCoTTemplate` (only needed for base checkpoints)
- [x] `datasets` is an optional extra (`pip install -e '.[data]'`), imported inside the loader
      like vLLM, so the package imports without it
- [x] Script: dataset -> `questions.jsonl` + `prompts.jsonl`: `scripts/prepare_questions.py` (`152a3f7`)

## M4 Uncertainty scoring, S(q)

Done (checked against the original `router_scores.py` on both tiny models):

- [x] `normalized_entropy` (uses the model's real E, not a fixed 64), `select_layers`
      (all / early / late / list), `token_mask` (prompt / response),
      `router_uncertainty_score` (layer mean or max, then token mean or max) (`152a3f7`)
- [x] `RouterScoreConfig.skip_leading_tokens` and `LMScoreConfig.skip_leading_tokens`
      (the original `n_prefix`) (`152a3f7`)
- [x] `lm_uncertainty_score`: mean NLL (= log perplexity), mean / max entropy (`152a3f7`)
- [x] `evaluation.auroc` (`152a3f7`; from `evaluate.py`)

Open:

- [x] Script: score stored prompt traces -> `scores/router_scores.jsonl`: `scripts/score_router_traces.py` (`152a3f7`)
- [x] `skip_leading_tokens` per model, measured with the repo's tokenize path: OLMoE-Instruct 6
      (`<|endoftext|><|user|>\n`), Qwen1.5-MoE-Chat 14 (default system prompt + `<|im_start|>user\n`).
      The trailing assistant prefix (OLMoE 7, Qwen 5 tokens) and the CoT instruction are still
      scored; the question-only span below would remove them.
- [ ] Question-only token span (`span="question"`, design risk 5)
- [ ] AUROC table on real traces (exit criterion; needs M3)

## M5 Policies and simulation

Done (checked against the original `baselines.py` / `router_method.py` on 1,200 fake
questions: identical per question):

- [x] `ThresholdPolicy` (`152a3f7`; from `gated`)
- [x] `calibrate_threshold`: target average k (from `tau_threshold`) and target error
      rate (new) (`152a3f7`)
- [x] `simulate` for router_threshold, single, fixed_sc, adaptive_consistency, esc, random
      (`152a3f7`)
- [x] Baselines: single sample, fixed SC, Adaptive-Consistency (beta), ESC, random
      allocation (`152a3f7`; from `baselines.py`)
- [x] `accuracy`, `average_tokens`, `mean_rounds`, `paired_gain` (`152a3f7`)

Open:

- [x] Script: run every method at each budget, print the table, save results and the plot:
      `scripts/make_results.py`, from the original `evaluate.py` main (`152a3f7`)
- [ ] `MultiLevelPolicy` (only if the binary policy works)
- [ ] Other Adaptive-Consistency stopping criteria (only beta is implemented)
- [ ] Accuracy-vs-tokens curves and the C2 analysis on real data (exit criterion; needs M3)

## Before M3 bulk generation

- [ ] Pin full model and tokenizer commit SHAs in `configs/experiments/*.yaml`; both
      backends record them as provenance (replaces automatic vLLM commit discovery).
- [ ] Prompt-length preflight: tokenized prompt length + `max_tokens` must fit the engine
      context (e.g. `max_model_len` 4096 with `max_tokens` 512 allows prompts up to 3584).
      The pilot report checks it on the pilot questions; the full question set is not checked yet.
      Overlong-prompt policy (revisable, see the decision log 2026-11-23):
      - **Current choice: raise `max_model_len` to the model's native context.**
        OLMoE-1B-7B: 4096 (already the maximum, no headroom). Qwen1.5-MoE-A2.7B: 32768
        (set in `configs/experiments/qwen_moe_gsm8k.yaml`; lower it if the KV cache does
        not fit the target GPU).
      - Kept as alternatives if prompts still overflow at the native limit:
        drop the question (report how many) or truncate few-shot exemplars (keep the
        question intact; record the template change in the manifest).
- [x] Generation configs for one L4 (`72625ac`): `gpu_memory_utilization` 0.9 in
      `olmoe_gsm8k.yaml` (was 0.6, which left no KV-cache room next to the ~12.9 GiB of
      OLMoE weights); new `olmoe_math500.yaml` with `max_tokens` 1024 (design 7.1).
      0.9 is a pilot candidate: the fit on an L4 is not verified on a GPU yet. vLLM 0.10.1.1
      (V1 worker) refuses to start unless free GPU memory >= 0.9 x total, so nothing else may
      hold the card; the pilot logs the free memory at each stage start and warns.
- [x] One-command pilot (`72625ac`): `python scripts/run_pilot.py` (`pilot.py`,
      `tests/test_pilot.py`). Runs prepare, a data check (positive `--limit`, paired ids,
      no more questions than `--limit`, before any GPU work), tokenize, prompt traces, pool,
      greedy, greedy response traces, validate and score on the first 25 questions of GSM8K
      and MATH-500, each stage in its own process with the bulk-run configs (only `run_dir`
      changes). Writes `runs/pilot/olmoe-1b-7b/pilot_report.{md,json}`: per-stage wall time,
      GPU memory at start and peak, host-RAM peak, truncation, missing `\boxed{}`, accuracy,
      artifact sizes, disk free / HF cache / pilot output before and after (links counted
      once), and a low-high time range and disk extrapolated to 1,319 + 500 questions under a
      stated linear assumption. Each dataset ends `ok`, `invalid` (validation failed; later
      stages still run for diagnostics), `failed` or `summary_error`; estimates and the total
      are withheld unless every run is `ok`, and the script then exits non-zero. A low-free-
      memory warning is attached to the pool / greedy stage even when it fails to start.
      `--overwrite --no-response-traces` is refused while old response traces exist (use a
      fresh `--out-dir`). CPU dry run with the tiny model passes.
- [x] Pilot on one L4 (2026-12-05, uncommitted; artifacts in `runs/pilot/`, not in
      git): `python scripts/run_pilot.py` on g2-standard-12 (1 x L4 23,034 MiB, 12 vCPU,
      47 GB RAM, 97 GB disk), 25 questions each of GSM8K and MATH-500, both runs `ok`, about
      15 min in total. First run of the real OLMoE through this code on a GPU.
      - Fit: vLLM peak 21,211 MiB with `gpu_memory_utilization` 0.9 (card idle at start);
        HF extraction peak 13.6-13.9 GiB; host RAM peak about 8 GB.
      - Disk: model weights 12.9 GB (HF cache), venv 8.2 GB, pilot output 44 MB; full-run
        artifacts estimated at about 1.5 GB.
      - Throughput (pool): GSM8K 1,448 tok/s, MATH-500 1,099 tok/s. Mean output length 177 /
        285 tokens (p95 352 / 728); truncated 0.8% / 1.8%, so `max_tokens` 512 / 1024 suffice.
      - Full-run time: report range 2.2-6.8 h. Codex and Claude read it as about 2.4 h (plan
        for 3 h): the high bound scales one-off costs (first weight download, model loads)
        by the question count; timed compute alone is about 2 h. Not measured at full scale.
      - Missing `\boxed{}`: 17% / 20% of pool samples, almost all ending in "The answer is:"
        -> answer-phrase fallback above.
- [x] Run `validate_artifacts` on the pilot (both runs pass).
- [x] Implement `evaluation.validate_artifacts` (`1229297`): complete question set, one
      finite full-E trace with aligned LM stats per question, 20 pool + 1 greedy samples,
      matching identities; reports every problem, never raises. CLI:
      `python scripts/validate_artifacts.py --run-dir <run> --questions <questions.jsonl>`
      (`--pool-size` for non-default runs, `--skip-tensors` for a fast check).
- [ ] Run `validate_artifacts` on the full run.

## Owned by later milestones

- M6: batch-size-1, warmed, end-to-end timing at the actual `k` and rounds, with
  synchronized HF costs. M1 batch timings do not give per-question policy latency.
- M6 on our GPUs (decided 2026-12-05, see the decision log): on one L4 the HF router prefill
  and the vLLM calls are timed in separate processes and summed per question (an estimate,
  design 7.4). The direct co-resident check is optional and only possible for OLMoE on a
  40 GB GPU; Qwen cannot be co-resident on any GPU we can get.

## Verified environments

| Environment | Stack | Result |
|-------------|-------|--------|
| macOS, CPU | torch 2.11, transformers 5.7 | CPU suite passes |
| GCP L4 (24 GB), driver 560 / CUDA 12.6 | vLLM 0.10.1.1, torch 2.7.1+cu126, transformers 4.57.6 | CPU + GPU suites pass (108 tests, 6 GPU) |
| GCP g2-standard-12 (1 x L4), Ubuntu 22.04, kernel 6.8.0-1077-gcp, driver 580.196.07 (`nvidia:580-server`) / CUDA 13.0 | Python 3.10, vLLM 0.10.1.1, torch 2.7.1+cu126, transformers 4.57.6, datasets 3.6.0, huggingface-hub 0.36.2 | CPU 132 + GPU 6 tests pass; real OLMoE pilot `ok` (2026-12-05) |

The L4 is also the M3 machine for OLMoE (decision log 2026-12-05); the pilot confirmed the
fit. No 80 GB GPU is available; Qwen1.5-MoE (about 29 GB of bf16 weights) needs a 40 GB GPU
or two L4s. Driver install on a bare GCP Ubuntu image: `sudo ubuntu-drivers install --gpgpu
nvidia:580-server` and `nvidia-utils-580-server`, then `sudo modprobe nvidia` (no reboot
needed with Secure Boot off). Install the Python packages with the README recipe: a plain
`pip install -e ".[gpu,data,dev]"` used to pull datasets 5 -> huggingface-hub 1.x ->
transformers 5.20, now blocked by `datasets<4` in the data extra.

## Next steps

1. Pin model and tokenizer SHAs in `configs/experiments/olmoe_{gsm8k,math500}.yaml`.
2. Bulk-generate OLMoE on GSM8K and MATH-500 on the L4 (about 2.4 h, plan 3 h; not started,
   waiting for the user's go).
3. First AUROC table and accuracy-vs-tokens curves (`score_router_traces.py`, `make_results.py`).
4. M6: write the separate-process timing harness (`evaluation/latency.py`).
5. Later: Qwen needs a 40 GB GPU or two L4s; M2 / M4 / M5 open items above.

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
| 2026-12-05 | GPU budget: one NVIDIA L4 (24 GB) is readily available, 40 GB is the most we may get, no 80 GB | user constraint |
| 2026-12-05 | Bulk generation runs HF extraction and vLLM sampling as separate processes, one model on the GPU at a time; generation configs give vLLM `gpu_memory_utilization` 0.9 as the pilot candidate (fit on an L4 pending GPU verification). HF and vLLM share a GPU only in M6 latency runs, which set their own value | 0.6 assumed a co-resident HF model and leaves no KV-cache room on an L4 (OLMoE weights ~12.9 GiB of ~22.5 GiB usable); vLLM 0.10.1.1 needs 0.9 x total free at start, so the card must be otherwise idle |
| 2026-12-05 | OLMoE first, on one L4. Machine shape is a recommendation, not provisioned: g2-standard-12 (12 vCPU, 48 GB RAM, the shape the user asked about) with a 100 GB pd-balanced disk | user choice (one L4, OLMoE first); Qwen (~29 GB in bf16) does not fit an L4 |
| 2026-12-05 | The pilot uses the bulk-run configs unchanged (only `run_dir` is overridden), 25 questions per dataset; time is extrapolated as a low-high range under a stated linear assumption | extrapolation needs pilot and bulk settings to match; length mix, batching, padding and KV-cache preemption at full scale can move throughput either way, so no single number is claimed |
| 2026-12-05 | L4 pilot verdict: one L4 (24 GB) holds OLMoE with HF and vLLM in separate processes at `gpu_memory_utilization` 0.9; full run planned at about 2.4 h (3 h budget) | measured on g2-standard-12: vLLM peak 21,211 / 23,034 MiB, HF peak 13.9 GiB, both pilot runs `ok`; fit pending at full scale only for longer inputs and larger batches |
| 2026-12-05 | Keep the chat CoT prompt; grading falls back to the last "The [final] answer is" / "The final answer:" phrase when there is no complete `\boxed{}` (GSM8K: the stated number, the result after the last "=" of a calculation, none for a bare calculation). A complete box still wins. Extends the 2026-11-23 boxed-only rule | OLMoE-Instruct ends 17-20% of samples with "The answer is:" instead of a box; changing the prompt would change the S(q) inputs, grading is offline. Decided by Claude and Codex at the user's request |
| 2026-12-05 | Install recipe: NVIDIA driver 580-server on a bare Ubuntu 22.04 GCP image; `transformers==4.57.6`, `huggingface-hub<1.0`, and `datasets<4` in the data extra | the plain editable install pulled datasets 5 -> hub 1.x -> transformers 5.20, outside the verified vLLM 0.10.1.1 stack; 560 and 570 are not in the jammy server-driver repos |
| 2026-12-05 | M6 latency on one L4: HF router prefill and vLLM calls timed in separate processes and summed per question (labeled an estimate, design 7.4); the co-resident direct check is optional, OLMoE only, on a 40 GB GPU if one is available | user confirmation; two OLMoE copies (~26 GB) do not fit one L4 |
| 2026-12-05 | OLMoE bulk generation is not started yet | user instruction |
