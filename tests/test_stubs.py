"""Downstream interfaces exist with the agreed signatures and are not implemented yet."""

import pytest
import torch

from moe_adaptive_sampling import answers, baselines, data, evaluation, policies, prompting, simulation, uncertainty

CALLS = [
    lambda: data.assign_split("q", 0.2),
    lambda: data.load_dataset_questions("gsm8k"),
    lambda: prompting.ChatCoTTemplate().build(data.Question("q", "gsm8k", "?", "1")),
    lambda: prompting.FewShotCoTTemplate().build(data.Question("q", "gsm8k", "?", "1")),
    lambda: answers.extract_answer("x", "gsm8k"),
    lambda: answers.normalize_answer("x", "gsm8k"),
    lambda: answers.is_correct("1", "1", "gsm8k"),
    lambda: answers.majority_vote(["1", None]),
    lambda: uncertainty.normalized_entropy(torch.ones(4) / 4),
    lambda: uncertainty.router_uncertainty_score(None, uncertainty.RouterScoreConfig()),
    lambda: uncertainty.lm_uncertainty_score(None, uncertainty.LMScoreConfig()),
    lambda: policies.ThresholdPolicy(0.5, 5).decide(0.7),
    lambda: policies.MultiLevelPolicy([0.3, 0.6], [1, 5, 10]).decide(0.7),
    lambda: policies.calibrate_threshold([0.1], [True], policies.TargetAvgSamples(avg_k=3, k=10)),
    lambda: baselines.fixed_self_consistency([], 5),
    lambda: baselines.adaptive_consistency([]),
    lambda: baselines.early_stopping_sc([]),
    lambda: baselines.random_allocation([], k=10, mean_k=3.0),
    lambda: simulation.simulate(simulation.MethodSpec("m", "fixed_sc"), []),
    lambda: evaluation.auroc([0.1], [True]),
    lambda: evaluation.latency_summary([]),
    lambda: evaluation.validate_artifacts("runs/x"),
]


@pytest.mark.parametrize("call", CALLS)
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        call()
