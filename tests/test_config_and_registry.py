from pathlib import Path

import pytest
import torch

from moe_adaptive_sampling.config import ExperimentConfig, ModelConfig, from_dict, load_experiment_config, load_yaml
from moe_adaptive_sampling.models.device import resolve_device, resolve_dtype
from moe_adaptive_sampling.models.registry import MODEL_REGISTRY, get_model_spec, list_models

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "experiments").glob("*.yaml")), ids=lambda p: p.name)
def test_experiment_configs_load(path):
    cfg = load_experiment_config(path)
    assert cfg.model.key in MODEL_REGISTRY
    if not get_model_spec(cfg.model.key).synthetic:
        assert cfg.router.lm_stats, "M3 configs must enable LM stats (design D6)"
        assert cfg.pool.n == 20 and cfg.sampling_backend.backend == "vllm"


@pytest.mark.parametrize("path", sorted((ROOT / "configs" / "models").glob("*.yaml")), ids=lambda p: p.name)
def test_model_configs_load(path):
    mc = from_dict(ModelConfig, load_yaml(path))
    get_model_spec(mc.key)


def test_unknown_keys_fail():
    with pytest.raises(ValueError, match="unknown keys"):
        from_dict(ExperimentConfig, {"run_dir": "x", "model": {"key": "tiny-olmoe", "devcie": "cpu"}})


def test_proposal_models_registered():
    olmoe = get_model_spec("olmoe-1b-7b")
    qwen = get_model_spec("qwen1.5-moe-a2.7b")
    assert (olmoe.hf_id, olmoe.num_experts, olmoe.top_k, olmoe.num_layers) == ("allenai/OLMoE-1B-7B-0924-Instruct", 64, 8, 16)
    assert (qwen.hf_id, qwen.num_experts, qwen.top_k, qwen.num_layers) == ("Qwen/Qwen1.5-MoE-A2.7B-Chat", 60, 4, 24)
    assert "tiny-olmoe" not in list_models(include_synthetic=False)


def test_device_resolution_cpu():
    assert resolve_device("cpu").type == "cpu"
    assert resolve_dtype("auto", torch.device("cpu")) == torch.float32
    assert resolve_dtype("bfloat16", torch.device("cpu")) == torch.bfloat16
    if not torch.cuda.is_available():
        assert resolve_device("auto").type == "cpu"
        with pytest.raises(RuntimeError):
            resolve_device("cuda")
