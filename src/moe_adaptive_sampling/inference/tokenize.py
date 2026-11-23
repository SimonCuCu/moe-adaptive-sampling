"""Tokenize formatted prompts once into `TokenizedPrompt` records (design D2).

Both the router extractor and the sampling backends consume these ids directly, so the
router trace and the samples are conditioned on byte-identical prompts.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..config import TokenizeConfig
from ..keys import ids_sha1, text_sha1
from ..types import PromptRecord, TokenizedPrompt, TokenizerInfo


def tokenizer_info(tokenizer, cfg: TokenizeConfig, revision: str | None) -> TokenizerInfo:
    template = getattr(tokenizer, "chat_template", None) if cfg.apply_chat_template else None
    return TokenizerInfo(
        name_or_path=str(getattr(tokenizer, "name_or_path", "") or ""),
        revision=revision,
        add_special_tokens=False if cfg.apply_chat_template else cfg.add_special_tokens,
        chat_template_applied=cfg.apply_chat_template,
        chat_template_sha1=text_sha1(template) if isinstance(template, str) else None,
    )


def render_prompt_text(prompt: PromptRecord, tokenizer, cfg: TokenizeConfig) -> str:
    """Return the exact string that will be tokenized (chat template applied if configured)."""
    if not cfg.apply_chat_template:
        return prompt.prompt
    if getattr(tokenizer, "chat_template", None) is None:
        raise ValueError("apply_chat_template=True but the tokenizer has no chat template")
    messages: list[dict[str, str]] = []
    if cfg.system_prompt:
        messages.append({"role": "system", "content": cfg.system_prompt})
    messages.append({"role": "user", "content": prompt.prompt})
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def _encode(tokenizer, text: str, add_special_tokens: bool) -> list[int]:
    ids = tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
    return [int(i) for i in ids]


def _check_special_tokens(question_id: str, ids: list[int], tokenizer, add_special_tokens: bool) -> None:
    """Reject tokenizations with extra BOS/EOS (design 4.2 invariant)."""
    if not ids:
        raise ValueError(f"{question_id}: prompt tokenized to zero tokens")
    bos, eos = tokenizer.bos_token_id, tokenizer.eos_token_id
    if bos is not None and len(ids) > 1 and ids[0] == bos and ids[1] == bos:
        raise ValueError(f"{question_id}: double BOS; the template already adds BOS, disable add_special_tokens")
    if eos is not None and ids[-1] == eos and add_special_tokens:
        raise ValueError(
            f"{question_id}: tokenizer appended EOS to the prompt; set add_special_tokens=False "
            "or use a template that ends with the assistant prefix"
        )


def tokenize_prompts(
    prompts: Sequence[PromptRecord],
    tokenizer,
    cfg: TokenizeConfig,
    tokenizer_revision: str | None = None,
    template: dict[str, Any] | None = None,
) -> list[TokenizedPrompt]:
    info = tokenizer_info(tokenizer, cfg, tokenizer_revision)
    seen: set[str] = set()
    out: list[TokenizedPrompt] = []
    for p in prompts:
        if p.question_id in seen:
            raise ValueError(f"duplicate question_id {p.question_id!r}")
        seen.add(p.question_id)
        text = render_prompt_text(p, tokenizer, cfg)
        ids = _encode(tokenizer, text, info.add_special_tokens)
        _check_special_tokens(p.question_id, ids, tokenizer, info.add_special_tokens)
        out.append(
            TokenizedPrompt(
                question_id=p.question_id,
                prompt_text=text,
                prompt_token_ids=ids,
                prompt_ids_sha1=ids_sha1(ids),
                tokenizer=info,
                template=dict(template or p.metadata.get("template", {})),
                metadata=dict(p.metadata),
            )
        )
    return out
