"""Downstream interfaces exist with the agreed signatures and are not implemented yet."""

import pytest
import torch

from moe_adaptive_sampling import answers, baselines, data, evaluation, policies, prompting, simulation, uncertainty

CALLS = [
    lambda: prompting.FewShotCoTTemplate().build(data.Question("q", "gsm8k", "?", "1")),
    lambda: policies.MultiLevelPolicy([0.3, 0.6], [1, 5, 10]).decide(0.7),
    lambda: evaluation.latency_summary([]),
    lambda: evaluation.validate_artifacts("runs/x"),
]


@pytest.mark.parametrize("call", CALLS)
def test_stub_raises_not_implemented(call):
    with pytest.raises(NotImplementedError):
        call()
