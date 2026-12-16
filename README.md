# EECS6694 Project: Router Uncertainty as a Signal for Adaptive Sampling in MoE LLMs

Sampling multiple answers can improve reasoning accuracy, but each extra answer costs tokens. We study whether uncertainty in a mixture-of-experts (MoE) model's routing decisions while reading a question can predict when extra samples will help. We compare sampling policies on GSM8K and MATH-500 at matched budgets.

## Code Structure

- `configs/` contains model settings and experiment configurations.
- `scripts/` provides commands for data preparation, inference, validation, scoring, and evaluation.
- `src/moe_adaptive_sampling/` implements router tracing, uncertainty scores, sampling policies, baselines, and offline evaluation.

## Setup

Use Python 3.10+ on Linux with an NVIDIA GPU. The OLMoE experiments used one 24 GB L4. From the repository root, run:

```bash
python -m venv .venv
source .venv/bin/activate
pip install "vllm==0.10.1.1" "transformers==4.57.6" "huggingface-hub<1.0"
pip install -e ".[gpu,data]"
```

## Run

Run OLMoE on GSM8K. Set `DATASET=math500` for MATH-500. Each command runs in a separate process so that Hugging Face and vLLM can reuse GPU memory.

```bash
DATASET=gsm8k
CFG="configs/experiments/olmoe_${DATASET}.yaml"
RUN="runs/olmoe-1b-7b/$DATASET"
DATA="runs/data/$DATASET"

python scripts/prepare_questions.py --datasets "$DATASET" --out-dir "$DATA"
python scripts/tokenize_prompts.py --config "$CFG" --prompts "$DATA/prompts.jsonl"
python scripts/extract_router_traces.py --config "$CFG"
python scripts/generate_samples.py --config "$CFG" --which pool
python scripts/generate_samples.py --config "$CFG" --which greedy
python scripts/validate_artifacts.py --run-dir "$RUN" --questions "$DATA/questions.jsonl"
python scripts/score_router_traces.py --config "$CFG"
python scripts/make_results.py --config "$CFG" --questions "$DATA/questions.jsonl"
```

The final command prints the comparison table and writes metrics and bootstrap confidence intervals to `$RUN/results/results.json`.
