"""Tiny synthetic MoE models for offline CPU testing.

The models use the real HF architecture classes (`OlmoeForCausalLM`,
`Qwen2MoeForCausalLM`) with random weights, so router extraction and generation follow
exactly the same code paths as the proposal checkpoints. The tokenizer is a
character-level fast tokenizer built in memory.
"""

from __future__ import annotations

import string
from pathlib import Path

import torch
from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, processors
from transformers import AutoModelForCausalLM, OlmoeConfig, PreTrainedTokenizerFast, Qwen2MoeConfig

PAD, BOS, EOS, UNK = "<pad>", "<bos>", "<eos>", "<unk>"
SPECIAL_TOKENS = [PAD, BOS, EOS, UNK]

# Minimal chat template so the chat-template tokenization path is testable.
# It does not emit BOS itself; whether BOS is added is controlled by TokenizeConfig.
TINY_CHAT_TEMPLATE = (
    "{% for message in messages %}"
    "[{{ message['role'] }}]: {{ message['content'] }}\n"
    "{% endfor %}"
    "{% if add_generation_prompt %}[assistant]: {% endif %}"
)


def build_char_tokenizer() -> PreTrainedTokenizerFast:
    """Character-level tokenizer over `string.printable` plus 4 special tokens.

    `add_special_tokens=True` prepends BOS (like many causal LM tokenizers), which lets
    tests check that no stage adds an extra BOS.
    """
    vocab = {tok: i for i, tok in enumerate(SPECIAL_TOKENS)}
    for ch in string.printable:
        vocab.setdefault(ch, len(vocab))
    tok = Tokenizer(models.WordLevel(vocab=vocab, unk_token=UNK))
    tok.pre_tokenizer = pre_tokenizers.Split(Regex(r"[\s\S]"), behavior="isolated")
    tok.decoder = decoders.Fuse()
    tok.post_processor = processors.TemplateProcessing(
        single=f"{BOS} $A",
        pair=f"{BOS} $A $B",
        special_tokens=[(BOS, vocab[BOS])],
    )
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        bos_token=BOS,
        eos_token=EOS,
        pad_token=PAD,
        unk_token=UNK,
    )
    hf_tok.chat_template = TINY_CHAT_TEMPLATE
    hf_tok.padding_side = "right"
    return hf_tok


def _tiny_hf_config(key: str, vocab_size: int, tokenizer: PreTrainedTokenizerFast):
    common = dict(
        vocab_size=vocab_size,
        # head_dim = 128 / 2 = 64. vLLM's FlashAttention needs head_dim >= 32; smaller
        # heads fall back to FlexAttention, whose compilation crashes in vLLM 0.10.1.
        hidden_size=128,
        num_attention_heads=2,
        num_key_value_heads=1,
        max_position_embeddings=1024,
        pad_token_id=tokenizer.pad_token_id,
        bos_token_id=tokenizer.bos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        tie_word_embeddings=False,
        # Larger than the HF default so routing is not near-uniform.
        initializer_range=0.2,
    )
    if key == "tiny-olmoe":
        return OlmoeConfig(
            intermediate_size=32,
            num_hidden_layers=2,
            num_experts=8,
            num_experts_per_tok=2,
            **common,
        )
    if key == "tiny-qwen2-moe":
        return Qwen2MoeConfig(
            intermediate_size=64,
            moe_intermediate_size=16,
            shared_expert_intermediate_size=32,
            num_hidden_layers=3,
            num_experts=6,
            num_experts_per_tok=2,
            decoder_sparse_step=1,
            mlp_only_layers=[1],
            **common,
        )
    raise KeyError(f"unknown tiny model {key!r}")


def build_tiny_model(key: str, seed: int = 0):
    """Return (model, tokenizer) for a tiny synthetic model, deterministic in `seed`."""
    tokenizer = build_char_tokenizer()
    config = _tiny_hf_config(key, vocab_size=len(tokenizer), tokenizer=tokenizer)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = AutoModelForCausalLM.from_config(config, dtype=torch.float32)
    model.eval()
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return model, tokenizer


def materialize_tiny_model(key: str, out_dir: str | Path, seed: int = 0) -> Path:
    """Save a tiny model + tokenizer to disk, e.g. for a vLLM GPU smoke test.

    Point `ModelConfig.local_path` at the returned directory.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, tokenizer = build_tiny_model(key, seed=seed)
    model.save_pretrained(out)
    tokenizer.save_pretrained(out)
    return out
