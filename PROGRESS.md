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
| M1 | Inference foundation (HF + vLLM) | done (GPU fixes reviewed, commit pending) | CPU + tiny-model GPU verified |
| M2 | Data and prompting | not started | interfaces in `data/`, `prompting/`, `answers/` |
| M3 | Artifact generation (GPU) | not started | starts with a real OLMoE GPU smoke test |
| M4 | Uncertainty scoring, S(q) | not started | interfaces in `uncertainty/` |
| M5 | Policies and simulation | not started | interfaces in `policies/`, `baselines/`, `simulation/` |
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
- [x] GPU verification with tiny models on an L4 (uncommitted): real vLLM engine for both
      tiny architectures, HF extraction on CUDA vs CPU, end-to-end pipeline with vLLM

- [x] `VLLMConfig.extra` can no longer override managed engine arguments (uncommitted)
- [x] Tiny model sources versioned (`synthetic/tiny-*-v2`) so artifacts from older in-memory
      tiny models fail the provenance check (uncommitted). A materialized tiny model is
      identified by its `local_path`, so regenerate saved tiny checkpoints into a new,
      version-specific directory.

Open:

- [x] Codex review of the GPU fixes: OK, no blocking findings (2026-11-23)
- [ ] Commit the GPU fixes to `inference_test`

M1 meets its exit criteria (Codex review, 2026-11-23). The items below belong to later
milestones; no new inference subsystem is needed before M2.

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
- [ ] Implement `evaluation.validate_artifacts` (M3 artifact owner) on top of the verified
      readers: complete question set, one finite full-E trace with aligned LM stats per
      question, 20 pool + 1 greedy samples, matching identities. Run it on the pilot and on
      the full run.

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

1. M1: commit the reviewed GPU fixes to `inference_test`.
2. M2: dataset loaders with pinned revisions and hash-based splits, prompt templates,
   answer extraction and grading.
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
