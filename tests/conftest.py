"""Shared CPU fixtures built on tiny synthetic MoE models (no network access)."""

from __future__ import annotations

import warnings

import pytest

from moe_adaptive_sampling.config import ModelConfig, TokenizeConfig
from moe_adaptive_sampling.inference.tokenize import tokenize_prompts
from moe_adaptive_sampling.models.loading import load_hf_model
from moe_adaptive_sampling.types import PromptRecord

warnings.filterwarnings("ignore", category=UserWarning)

TINY_KEYS = ["tiny-olmoe", "tiny-qwen2-moe"]

# Deliberately unequal lengths to exercise padding.
PROMPTS = [
    PromptRecord("toy/test/0", "What is 2 + 3? Think step by step."),
    PromptRecord("toy/test/1", "Hi"),
    PromptRecord("toy/test/2", "Tom has 5 apples and eats 2. How many are left?"),
]


@pytest.fixture(scope="session", params=TINY_KEYS)
def tiny_key(request) -> str:
    return request.param


@pytest.fixture(scope="session")
def loaded(tiny_key):
    return load_hf_model(ModelConfig(key=tiny_key, device="cpu"))


@pytest.fixture(scope="session")
def olmoe_loaded():
    return load_hf_model(ModelConfig(key="tiny-olmoe", device="cpu"))


@pytest.fixture()
def tokenized(loaded):
    return tokenize_prompts(PROMPTS, loaded.tokenizer, TokenizeConfig())


@pytest.fixture()
def olmoe_tokenized(olmoe_loaded):
    return tokenize_prompts(PROMPTS, olmoe_loaded.tokenizer, TokenizeConfig())
