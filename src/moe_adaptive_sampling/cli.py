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


def _positive_int(value: str) -> int:
    n = int(value)
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be a positive integer, got {value}")
    return n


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


def prepare_main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Load datasets and write questions.jsonl + prompts.jsonl.")
    p.add_argument("--datasets", nargs="+", default=["gsm8k", "math500"])
    p.add_argument("--out-dir", required=True, help="folder for questions.jsonl and prompts.jsonl")
    p.add_argument("--calibration-fraction", type=float, default=0.2)
    p.add_argument("--limit", type=_positive_int, default=None, help="only the first N questions per dataset (for quick tests)")
    p.add_argument("--overwrite", action="store_true", help="replace existing files")
    args = p.parse_args(argv)

    import dataclasses
    from pathlib import Path

    from .data import assign_split, load_dataset_questions
    from .io import ensure_writable, write_jsonl
    from .prompting import ChatCoTTemplate, build_prompts

    out_dir = Path(args.out_dir)
    questions_path, prompts_path = out_dir / "questions.jsonl", out_dir / "prompts.jsonl"
    ensure_writable(questions_path, args.overwrite)
    ensure_writable(prompts_path, args.overwrite)

    questions = []
    for name in args.datasets:
        questions += load_dataset_questions(name)[: args.limit]
    for q in questions:
        q.split = assign_split(q.question_id, args.calibration_fraction)

    write_jsonl(questions_path, [dataclasses.asdict(q) for q in questions])
    write_jsonl(prompts_path, build_prompts(questions, ChatCoTTemplate()))
    print(json.dumps({"questions": str(questions_path), "prompts": str(prompts_path), "num_questions": len(questions)}))


def score_main(argv=None) -> None:
    p = _base_parser("Compute S(q) scores (and ppl) from the saved router traces -> scores/router_scores.jsonl.")
    p.add_argument("--skip-leading-tokens", type=int, default=0, help="ignore the first N tokens (chat-template prefix)")
    args = p.parse_args(argv)

    import math
    from pathlib import Path

    from .io import ensure_writable, iter_traces, write_jsonl
    from .types import ScoredQuestion
    from .uncertainty import LMScoreConfig, RouterScoreConfig, lm_uncertainty_score, router_uncertainty_score

    cfg = _load(args)
    trace_dir = Path(cfg.run_dir) / pipeline.PROMPT_TRACE_DIR
    pipeline.verify_trace_dir(trace_dir, cfg)  # refuses missing, edited or stale traces
    out_path = Path(cfg.run_dir) / "scores" / "router_scores.jsonl"
    ensure_writable(out_path, args.overwrite)

    skip = args.skip_leading_tokens
    rows = []
    for t in iter_traces(trace_dir):
        scores = {
            "S": router_uncertainty_score(t, RouterScoreConfig(skip_leading_tokens=skip)),
            "S_max": router_uncertainty_score(t, RouterScoreConfig(token_aggregation="max", skip_leading_tokens=skip)),
        }
        for layer in t.moe_layer_indices:
            scores[f"S_layer_{layer}"] = router_uncertainty_score(
                t, RouterScoreConfig(layers=[layer], skip_leading_tokens=skip)
            )
        if t.lm_token_logprobs is not None:
            scores["ppl"] = math.exp(lm_uncertainty_score(t, LMScoreConfig(skip_leading_tokens=skip)))
        rows.append(ScoredQuestion(t.question_id, scores))

    write_jsonl(out_path, rows)
    print(json.dumps({"router_scores": str(out_path), "num_questions": len(rows)}))


def _one_and_k_runs(args, per_q, pool_test):
    """Per-question outcomes with 1 sample and with k samples (k = args.k), on the test split."""
    from .simulation import MethodSpec, simulate

    full_name = f"fixed SC k={args.k}"
    if full_name in per_q:
        full = per_q[full_name]
    else:
        full = simulate(MethodSpec(full_name, "fixed_sc", {"k": args.k}), pool_test).per_question
    return per_q["1 sample"], full


def _c2_report(args, names, scores, cal, test, per_q, pool_test, pool_frac) -> dict:
    """Claim C2 directly: do high-score questions gain more from 1 -> k samples? (paired bootstrap)"""
    import numpy as np

    from .evaluation.bootstrap import compare_group_gain

    one, full = _one_and_k_runs(args, per_q, pool_test)
    c1 = [float(one[q]["correct"]) for q in test]
    ck = [float(full[q]["correct"]) for q in test]
    fr = np.array([pool_frac[q] for q in test])
    n_boot = args.n_boot

    def fmt(ci):
        star = "*" if ci.excludes_null else " "
        return f"{ci.estimate:+.3f} [{ci.lo:+.3f}, {ci.hi:+.3f}]{star}"

    print(f"\nC2: gain in accuracy from 1 to {args.k} samples, high-score vs low-score questions")
    print("(groups are cut at calibration-split quantiles; * = the interval leaves out 0)")
    print(f"{'group':14s} {'n hi/lo':>9s}  {'gain, high':>24s}  {'gain, low':>24s}  {'high - low':>24s}")
    rows = {}
    for n in names:
        cal_scores = np.array([scores[q][n] for q in cal])
        test_scores = np.array([scores[q][n] for q in test])
        for share in (0.5, 0.3):  # top half / top 30% count as "high"
            tau = float(np.quantile(cal_scores, 1 - share))
            group = test_scores >= tau
            r = compare_group_gain(group, c1, ck, n_boot)
            label = f"{n} top {int(share * 100)}%"
            rows[label] = {
                "tau": tau,
                "n_high": r["n_high"],
                "n_low": r["n_low"],
                "gain_high": r["gain_high"].to_dict(),
                "gain_low": r["gain_low"].to_dict(),
                "gain_diff": r["gain_diff"].to_dict(),
                # where gains can come from: questions with no correct sample cannot be fixed, all-correct need nothing
                "share_hopeless_high": float((fr[group] == 0).mean()) if group.any() else float("nan"),
                "share_hopeless_low": float((fr[~group] == 0).mean()) if (~group).any() else float("nan"),
                "share_easy_high": float((fr[group] == 1).mean()) if group.any() else float("nan"),
                "share_easy_low": float((fr[~group] == 1).mean()) if (~group).any() else float("nan"),
            }
            print(
                f"{label:14s} {r['n_high']:4d}/{r['n_low']:<4d} {fmt(r['gain_high']):>24s}  "
                f"{fmt(r['gain_low']):>24s}  {fmt(r['gain_diff']):>24s}"
            )
    print("\nWhere extra samples can help: share of questions with 0 of the pool samples correct (hopeless)")
    print("or all of them correct (easy). Mixed questions are the only ones that can gain.")
    print(f"{'group':14s} {'hopeless hi':>12s} {'hopeless lo':>12s} {'easy hi':>9s} {'easy lo':>9s}")
    for label, r in rows.items():
        print(
            f"{label:14s} {r['share_hopeless_high']:12.2f} {r['share_hopeless_low']:12.2f} "
            f"{r['share_easy_high']:9.2f} {r['share_easy_low']:9.2f}"
        )
    return {"k": args.k, "n_boot": n_boot, "groups": rows}


def _bootstrap_report(args, names, scores, test, wrong, methods, per_q, pool_test) -> dict:
    """Print and return paired-bootstrap intervals (see evaluation/bootstrap.py)."""
    from .evaluation.bootstrap import (
        bootstrap_auroc,
        bootstrap_auroc_diff,
        compare_to_random,
        compare_to_random_at_equal_tokens,
    )
    n_boot = args.n_boot

    def fmt(ci, digits=3, signed=True):
        sign = "+" if signed else ""
        star = "*" if ci.excludes_null else " "
        return f"{ci.estimate:{sign}.{digits}f} [{ci.lo:{sign}.{digits}f}, {ci.hi:{sign}.{digits}f}]{star}"

    print(f"\nPaired bootstrap: 95% intervals over {len(test)} test questions, {n_boot} resamples")
    print("* = the interval leaves out the null value (no difference / coin flip), so it is probably not noise")

    auroc_ci = {n: bootstrap_auroc([scores[q][n] for q in test], wrong, n_boot) for n in names}
    print("\nAUROC  (null = 0.5)")
    for n, ci in auroc_ci.items():
        print(f"  {n:6s} {fmt(ci, signed=False)}")

    diff_ci = {}
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            diff_ci[f"{a} - {b}"] = bootstrap_auroc_diff(
                [scores[q][a] for q in test], [scores[q][b] for q in test], wrong, n_boot
            )
    if diff_ci:
        print("\nAUROC difference  (null = 0)")
        for name, ci in diff_ci.items():
            print(f"  {name:12s} {fmt(ci)}")

    # Random allocation is compared as an EXPECTED value at the gate's realized average k,
    # so the result does not depend on which random subset a single seed happened to pick.
    one, full = _one_and_k_runs(args, per_q, pool_test)
    gate_rows, token_rows = {}, {}
    print("\nGate vs random allocation at the same realized average k (random = expected value)")
    print(f"{'gate':20s} {'mean k':>6s}  {'accuracy gain vs random':>28s}  {'extra tokens vs random':>26s}")
    for m in methods:
        if m.kind != "router_threshold":
            continue
        c = compare_to_random(per_q[m.name], one, full, n_boot)
        gate_rows[m.name] = {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in c.items()}
        print(f"{m.name:20s} {c['mean_k']:6.2f}  {fmt(c['delta_accuracy']):>28s}  {fmt(c['delta_tokens'], 0):>26s}")
    n_cmp = len(gate_rows)
    if n_cmp:
        print(f"({n_cmp} comparisons: about {0.05 * n_cmp:.1f} stars are expected by chance alone)")

    # Same samples can still mean different cost (a gate may favour short or long answers), so also
    # give random allocation exactly the gate's average TOKENS and compare accuracy there.
    print("\nGate vs random allocation at the same average TOKENS (random gets the gate's token cost)")
    print(f"{'gate':20s} {'tokens':>7s} {'random k':>8s}  {'accuracy gain vs random':>28s}")
    for m in methods:
        if m.kind != "router_threshold":
            continue
        c = compare_to_random_at_equal_tokens(per_q[m.name], one, full, n_boot)
        token_rows[m.name] = {k: (v.to_dict() if hasattr(v, "to_dict") else v) for k, v in c.items()}
        flag = "+" if c["out_of_range"] else " "  # + = the gate's cost is outside what random can reach
        print(f"{m.name:20s} {c['mean_tokens']:7.0f} {c['matched_mean_k']:7.2f}{flag}  {fmt(c['delta_accuracy']):>28s}")
    if any(r["out_of_range"] for r in token_rows.values()):
        print("(+ = random cannot reach this token cost, so its budget was clipped; treat as approximate)")
    return {
        "n_boot": n_boot,
        "level": 0.95,
        "n_test_questions": len(test),
        "auroc": {n: ci.to_dict() for n, ci in auroc_ci.items()},
        "auroc_diff": {n: ci.to_dict() for n, ci in diff_ci.items()},
        "gate_vs_random": gate_rows,
        "gate_vs_random_equal_tokens": token_rows,
    }


def _latency_report(run_dir, methods, per_q) -> dict:
    """Per-question latency p50/p95 of every method, from separately timed components (an ESTIMATE)."""
    from .evaluation.latency import load_component_timings, method_latency
    from .types import PolicyDecision

    measured = load_component_timings(run_dir)
    if not measured:
        print("\nLatency: no component timings in this run (scripts/time_components.py --stage router / vllm adds them)")
        return {}
    print(
        f"\nLatency per question, seconds. ESTIMATE from separately timed components "
        f"(batch size 1, {len(measured)} timed test questions), not measured end to end."
    )
    print("ideal = router prefill removed (router logits free from vLLM's own prefill); equal to the estimate for other methods")
    print(f"{'method':26s} {'n':>4s} {'p50':>7s} {'p95':>7s} {'mean':>7s}   {'ideal p50':>9s} {'ideal p95':>9s}")
    rows = {}
    for m in methods:
        decisions = {q: PolicyDecision(q, int(v["k"]), int(v["rounds"])) for q, v in per_q[m.name].items()}
        batch = {"adaptive_consistency": m.params.get("step_size", 1), "esc": m.params.get("window_size", 5)}.get(m.kind)
        try:
            out = method_latency(
                decisions, measured, method=m.name, batch=batch, uses_router=m.kind == "router_threshold"
            )
        except ValueError as e:
            print(f"{m.name:26s} skipped: {e}")
            continue
        rows[m.name] = out
        seq, ideal = out["sequential"], out["ideal"]
        print(
            f"{m.name:26s} {out['n_questions']:4d} {seq['p50']:7.2f} {seq['p95']:7.2f} {seq['mean']:7.2f}   "
            f"{ideal['p50']:9.2f} {ideal['p95']:9.2f}"
        )
    return rows


def results_main(argv=None) -> None:
    p = _base_parser("Grade the samples, run every method on the test split, print the table, save results.")
    p.add_argument("--questions", required=True, help="questions.jsonl from prepare_questions.py")
    p.add_argument("--k", type=int, default=10, help="how many samples a 'hard' question gets")
    p.add_argument("--budgets", type=float, nargs="+", default=[1.5, 2, 3, 5], help="average samples per question")
    p.add_argument("--n-boot", type=int, default=5000, help="bootstrap resamples for the confidence intervals (0 = skip)")
    args = p.parse_args(argv)

    from pathlib import Path

    from .answers import grade_samples
    from .data import Question
    from .evaluation import accuracy, auroc, average_tokens, mean_rounds
    from .io import ensure_writable, read_jsonl
    from .keys import parse_sample_key
    from .policies import TargetAvgSamples, calibrate_threshold
    from .simulation import MethodSpec, simulate
    from .types import ScoredQuestion

    cfg = _load(args)
    run_dir = Path(cfg.run_dir)
    out_dir = run_dir / "results"
    ensure_writable(out_dir / "results.json", args.overwrite)

    # 1. load and grade (sample files are checked against their manifests)
    questions = {q["question_id"]: Question(**q) for q in read_jsonl(args.questions)}
    graded_pool = grade_samples(pipeline.load_generation_results(cfg, run_dir / "samples" / "pool.jsonl"), list(questions.values()))
    graded_greedy = grade_samples(pipeline.load_generation_results(cfg, run_dir / "samples" / "greedy.jsonl"), list(questions.values()))
    scores = {r.question_id: r.scores for r in read_jsonl(run_dir / "scores" / "router_scores.jsonl", ScoredQuestion)}

    # 2. split: fixed per question by assign_split in prepare_questions.py
    cal = [q for q in scores if questions[q].split == "calibration"]
    test = [q for q in scores if questions[q].split == "test"]
    test_set = set(test)
    pool_test = [g for g in graded_pool if parse_sample_key(g.sample_key)[0] in test_set]
    greedy_test = [g for g in graded_greedy if parse_sample_key(g.sample_key)[0] in test_set]
    print(f"{len(scores)} scored questions: {len(cal)} calibration, {len(test)} test\n")

    # 3. does the score predict hardness? (wrong = greedy answer was wrong)
    greedy_right = {parse_sample_key(g.sample_key)[0]: g.is_correct for g in graded_greedy}
    wrong = [not greedy_right[q] for q in test]
    names = [n for n in ["S", "S_max", "ppl"] if n in scores[test[0]]]
    auroc_table = {n: auroc([scores[q][n] for q in test], wrong) for n in names}
    print("AUROC vs greedy-wrong (0.5 = useless, 1.0 = perfect)")
    for n, a in auroc_table.items():
        print(f"  {n:6s} {a:.3f}")
    layers = sorted((k for k in scores[test[0]] if k.startswith("S_layer_")), key=lambda k: int(k.rsplit("_", 1)[1]))
    per_layer = {k: auroc([scores[q][k] for q in test], wrong) for k in layers}
    print("  per layer: " + " ".join(f"{a:.2f}" for a in per_layer.values()))
    by_level: dict = {}
    for q in test:
        level = questions[q].metadata.get("level")
        if level is not None:
            by_level.setdefault(level, []).append(scores[q]["S"])
    if by_level:
        print("  mean S by MATH level: " + "  ".join(f"L{lv}={sum(v) / len(v):.3f}" for lv, v in sorted(by_level.items())))

    # 4. baselines, 5. gated methods (same gate, different score; tau picked on calibration only)
    methods = [MethodSpec("greedy", "single", {"source": "greedy"}), MethodSpec("1 sample", "single")]
    methods += [MethodSpec(f"fixed SC k={k}", "fixed_sc", {"k": k}) for k in [3, 5, 10, 20]]
    methods += [MethodSpec("Adaptive-Consistency", "adaptive_consistency"), MethodSpec("ESC", "esc")]
    for n in names:
        for b in args.budgets:
            tau = calibrate_threshold([scores[q][n] for q in cal], [False] * len(cal), TargetAvgSamples(avg_k=b, k=args.k))
            methods.append(MethodSpec(f"gate {n} @{b}", "router_threshold", {"tau": tau, "k": args.k}))
    for b in args.budgets:
        methods.append(MethodSpec(f"random @{b}", "random", {"k": args.k, "mean_k": b}))

    test_scores = {q: scores[q] for q in test}
    table = {}
    per_q = {}  # per-question outcomes, used by the bootstrap
    for m in methods:
        s = {q: v[m.name.split()[1]] for q, v in test_scores.items()} if m.kind == "router_threshold" else None
        r = simulate(m, pool_test, scores=s, graded_greedy=greedy_test)
        table[m.name] = {"accuracy": accuracy(r), "tokens": average_tokens(r), "rounds": mean_rounds(r)}
        per_q[m.name] = r.per_question

    # 6. print and save
    print(f"\n{'method':26s} {'acc':>6s} {'tokens':>8s} {'rounds':>7s}")
    for name, m in table.items():
        print(f"{name:26s} {m['accuracy']:6.3f} {m['tokens']:8.0f} {m['rounds']:7.2f}")
    boot, c2 = {}, {}
    if args.n_boot > 0:
        from .baselines.self_consistency import group_by_question

        boot = _bootstrap_report(args, names, scores, test, wrong, methods, per_q, pool_test)
        pool_frac = {q: sum(g.is_correct for g in s) / len(s) for q, s in group_by_question(pool_test).items()}
        c2 = _c2_report(args, names, scores, cal, test, per_q, pool_test, pool_frac)
    latency = _latency_report(run_dir, methods, per_q)
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.json", "w") as f:
        json.dump(
            {"table": table, "auroc": auroc_table, "auroc_per_layer": per_layer, "k": args.k, "bootstrap": boot, "c2": c2, "latency": latency},
            f,
            indent=2,
        )
    print(f"\nsaved {out_dir / 'results.json'}")

    # accuracy vs tokens plot (skipped if matplotlib is missing)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        return
    plt.figure(figsize=(7, 5))
    for n in names + ["random"]:
        pts = [table[f"gate {n} @{b}" if n != "random" else f"random @{b}"] for b in args.budgets]
        plt.plot([t["tokens"] for t in pts], [t["accuracy"] for t in pts], "o-", label=f"gate {n}" if n != "random" else "random")
    fixed = [table[k] for k in ["1 sample"] + [f"fixed SC k={k}" for k in [3, 5, 10, 20]]]
    plt.plot([t["tokens"] for t in fixed], [t["accuracy"] for t in fixed], "k--s", label="fixed SC")
    for n in ["Adaptive-Consistency", "ESC", "greedy"]:
        plt.scatter(table[n]["tokens"], table[n]["accuracy"], marker="*", s=120, label=n)
    plt.xlabel("average tokens per question")
    plt.ylabel("accuracy")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_vs_cost.png", dpi=150)
    print(f"saved {out_dir / 'accuracy_vs_cost.png'}")


def validate_main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Check a finished run folder before analysis (the M3 gate).")
    p.add_argument("--run-dir", required=True, help="the run folder, e.g. runs/olmoe-1b-7b/gsm8k")
    p.add_argument("--pool-size", type=int, default=20, help="pool samples expected per question")
    p.add_argument("--questions", default=None, help="questions.jsonl; also checks that no question is missing")
    p.add_argument("--no-lm-stats", action="store_true", help="do not require LM stats in the traces")
    p.add_argument("--skip-tensors", action="store_true", help="skip reading every trace (fast: hashes and counts only)")
    args = p.parse_args(argv)

    from .evaluation import validate_artifacts

    report = validate_artifacts(
        args.run_dir,
        pool_size=args.pool_size,
        require_lm_stats=not args.no_lm_stats,
        questions_path=args.questions,
        check_tensors=not args.skip_tensors,
    )
    print(report.summary())
    raise SystemExit(0 if report.ok else 1)


def latency_main(argv=None) -> None:
    p = _base_parser(
        "Time latency components at batch size 1 (design 7.4). Run --stage router and --stage vllm as two "
        "SEPARATE processes, one after the other, on an otherwise idle GPU."
    )
    p.add_argument("--stage", choices=["router", "vllm"], required=True)
    p.add_argument("--questions", default=None, help="questions.jsonl; time only test-split questions (recommended)")
    p.add_argument("--limit", type=_positive_int, default=100, help="how many questions to time (default 100)")
    p.add_argument("--warmup", type=int, default=None, help="warm-up requests to discard (default 3 router, 2 vllm)")
    p.add_argument("--repeats", type=_positive_int, default=None, help="timings per measurement, median kept (default 5 router, 1 vllm)")
    p.add_argument("--batch-sizes", type=_positive_int, nargs="+", default=[1, 3, 5, 10, 20], help="vllm stage: samples per call")
    p.add_argument("--skip-leading-tokens", type=int, default=6, help="router stage: chat-template prefix ignored by S(q)")
    args = p.parse_args(argv)

    from .evaluation.latency_measure import run_latency_stage

    out = run_latency_stage(
        _load(args),
        args.stage,
        questions_path=args.questions,
        limit=args.limit,
        warmup=args.warmup,
        repeats=args.repeats,
        batch_sizes=args.batch_sizes,
        skip_leading_tokens=args.skip_leading_tokens,
        overwrite=args.overwrite,
    )
    print(json.dumps({"latency": str(out)}))


def pilot_main(argv=None) -> None:
    p = argparse.ArgumentParser(
        description="GPU pilot before M3 bulk generation: run every stage on the first N questions "
        "of each dataset, measure time / GPU memory / host RAM / disk, and extrapolate to the full run."
    )
    p.add_argument(
        "--runs",
        nargs="+",
        default=["gsm8k=configs/experiments/olmoe_gsm8k.yaml", "math500=configs/experiments/olmoe_math500.yaml"],
        help="dataset=experiment_config pairs (default: OLMoE on GSM8K and MATH-500)",
    )
    p.add_argument("--limit", type=_positive_int, default=25, help="questions per dataset (default 25)")
    p.add_argument("--out-dir", default="runs/pilot/olmoe-1b-7b", help="folder for pilot data, runs, logs and the report")
    p.add_argument("--backend", choices=["vllm", "hf"], default=None, help="override sampling_backend.backend (hf: CPU dry run)")
    p.add_argument("--no-response-traces", action="store_true", help="skip prompt+response traces of the greedy answers")
    p.add_argument(
        "--skip-leading-tokens", type=int, default=6, help="chat-template prefix ignored by S(q) (6 for OLMoE-Instruct, 14 for Qwen1.5-MoE-Chat)"
    )
    p.add_argument("--sample-interval", type=float, default=1.0, help="seconds between GPU / RAM samples")
    p.add_argument("--overwrite", action="store_true", help="re-prepare the data and replace existing pilot artifacts")
    p.add_argument(
        "--no-install-size", action="store_true", help="skip sizing the Python environment and the HF cache (slow on big installs)"
    )
    args = p.parse_args(argv)

    from .pilot import render_markdown, run_pilot

    runs = []
    for item in args.runs:
        dataset, sep, config = item.partition("=")
        if not sep or not dataset or not config:
            p.error(f"--runs entries look like dataset=config.yaml, got {item!r}")
        runs.append((dataset, config))
    report = run_pilot(
        runs,
        args.out_dir,
        limit=args.limit,
        overwrite=args.overwrite,
        backend=args.backend,
        response_traces=not args.no_response_traces,
        skip_leading_tokens=args.skip_leading_tokens,
        interval=args.sample_interval,
        measure_install=not args.no_install_size,
    )
    print(render_markdown(report))
    print(f"[pilot] report: {args.out_dir}/pilot_report.md (and .json)")
    if not report["ok"]:
        bad = {d: r["status"] for d, r in report["runs"].items() if r["status"] != "ok"}
        raise SystemExit(f"[pilot] not every run is ok: {bad}")
