import hashlib

import pytest
from tokenizers import processors

from moe_adaptive_sampling.config import TokenizeConfig
from moe_adaptive_sampling.inference.tokenize import tokenize_prompts
from moe_adaptive_sampling.keys import ids_sha1
from moe_adaptive_sampling.models.tiny import BOS, EOS, build_char_tokenizer
from moe_adaptive_sampling.types import PromptRecord

from conftest import PROMPTS


def test_hash_encoding_is_comma_joined_decimal():
    assert ids_sha1([1, 2, 3]) == hashlib.sha1(b"1,2,3").hexdigest()
    assert ids_sha1([12, 3]) != ids_sha1([1, 23])
    assert ids_sha1([]) == hashlib.sha1(b"").hexdigest()


def test_raw_prompt_without_special_tokens():
    tok = build_char_tokenizer()
    out = tokenize_prompts(PROMPTS, tok, TokenizeConfig(add_special_tokens=False))
    for p, t in zip(PROMPTS, out):
        assert t.prompt_token_ids == tok(p.prompt, add_special_tokens=False)["input_ids"]
        assert t.prompt_token_ids[0] != tok.bos_token_id
        assert tok.eos_token_id not in t.prompt_token_ids
        assert t.prompt_ids_sha1 == ids_sha1(t.prompt_token_ids)
        assert t.prompt_text == p.prompt
    assert len({len(t.prompt_token_ids) for t in out}) == len(out)  # unequal lengths


def test_raw_prompt_with_special_tokens_adds_exactly_one_bos():
    tok = build_char_tokenizer()
    out = tokenize_prompts(PROMPTS, tok, TokenizeConfig(add_special_tokens=True))
    for t in out:
        assert t.prompt_token_ids[0] == tok.bos_token_id
        assert t.prompt_token_ids.count(tok.bos_token_id) == 1
        assert t.tokenizer.add_special_tokens is True


def test_chat_template_never_adds_special_tokens_on_top():
    tok = build_char_tokenizer()
    out = tokenize_prompts(PROMPTS, tok, TokenizeConfig(apply_chat_template=True, add_special_tokens=True))
    for p, t in zip(PROMPTS, out):
        assert t.prompt_text == f"[user]: {p.prompt}\n[assistant]: "
        assert t.prompt_token_ids == tok(t.prompt_text, add_special_tokens=False)["input_ids"]
        assert t.tokenizer.chat_template_applied and t.tokenizer.add_special_tokens is False
        assert t.tokenizer.chat_template_sha1 is not None


def test_double_bos_is_rejected():
    tok = build_char_tokenizer()
    with pytest.raises(ValueError, match="double BOS"):
        tokenize_prompts([PromptRecord("toy/test/0", f"{BOS}hello")], tok, TokenizeConfig(add_special_tokens=True))


def test_appended_eos_is_rejected():
    tok = build_char_tokenizer()
    tok._tokenizer.post_processor = processors.TemplateProcessing(
        single=f"$A {EOS}", special_tokens=[(EOS, tok.eos_token_id)]
    )
    with pytest.raises(ValueError, match="EOS"):
        tokenize_prompts(PROMPTS[:1], tok, TokenizeConfig(add_special_tokens=True))


def test_duplicate_question_ids_are_rejected():
    tok = build_char_tokenizer()
    with pytest.raises(ValueError, match="duplicate"):
        tokenize_prompts([PROMPTS[0], PROMPTS[0]], tok, TokenizeConfig())


def test_tokenized_prompt_roundtrips_through_dict():
    from moe_adaptive_sampling.types import TokenizedPrompt

    t = tokenize_prompts(PROMPTS[:1], build_char_tokenizer(), TokenizeConfig())[0]
    t2 = TokenizedPrompt.from_dict(t.to_dict())
    assert t2 == t
    t2.verify()
    t2.prompt_token_ids = t2.prompt_token_ids + [5]
    with pytest.raises(ValueError):
        t2.verify()
