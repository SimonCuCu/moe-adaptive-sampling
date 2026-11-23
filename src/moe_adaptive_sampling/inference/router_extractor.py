"""Prefill-only router extraction with HF Transformers (design 5.1).

For each sequence the extractor runs one forward pass of the *base* model (no LM head)
with `output_router_logits=True` and stores the raw router logits of every MoE layer
for every valid token. Optional LM statistics for the word-prediction baseline are
computed by projecting chunks of the final hidden states through the LM head, so the
full [B, T, V] logits tensor is never materialized.

S(q) and every other score are computed downstream (`uncertainty/`) from the stored
logits; nothing here reduces the router distribution.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from ..config import ModelConfig, RouterExtractionConfig
from ..keys import make_trace_key
from ..models.device import synchronize
from ..models.loading import LoadedModel, input_device, load_hf_model
from ..models.registry import moe_layer_indices, num_routed_experts, router_top_k
from ..types import RouterTrace, SampleRecord, TokenizedPrompt


@dataclass
class _Item:
    trace_key: str
    prompt_ids_sha1: str
    input_ids: list[int]
    prompt_len: int


class HFRouterExtractor:
    def __init__(
        self,
        model_config: ModelConfig,
        cfg: RouterExtractionConfig | None = None,
        loaded: LoadedModel | None = None,
    ) -> None:
        self.model_config = model_config
        self.cfg = cfg or RouterExtractionConfig()
        self.loaded = loaded if loaded is not None else load_hf_model(model_config)
        model = self.loaded.model
        hf_config = model.config
        if getattr(hf_config, "final_logit_softcapping", None):
            raise NotImplementedError("LM stats do not implement final logit soft-capping")
        self.moe_layers = moe_layer_indices(hf_config)
        self.num_experts = num_routed_experts(hf_config)
        self.top_k = router_top_k(hf_config)
        self.max_positions = getattr(hf_config, "max_position_embeddings", None)
        # The base decoder returns router logits and final hidden states without the LM head.
        self.base_model = getattr(model, model.base_model_prefix)
        self.lm_head = model.get_output_embeddings()
        tok = self.loaded.tokenizer
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)

    @property
    def provenance(self) -> dict:
        return dict(self.loaded.provenance, backend="hf-router")

    # ------------------------------------------------------------------ #

    def extract(
        self,
        prompts: Sequence[TokenizedPrompt],
        responses: Sequence[SampleRecord] | None = None,
    ) -> list[RouterTrace]:
        """Extract router traces.

        With `responses=None`, returns one `kind="prompt"` trace per prompt. Otherwise
        returns one `kind="prompt_response"` trace per response, built from the prompt
        ids followed by the response's exact generated `token_ids`.
        """
        items = self._build_items(prompts, responses)
        results: list[RouterTrace | None] = [None] * len(items)
        # Longest-first batching reduces padding; results are restored to input order.
        order = sorted(range(len(items)), key=lambda i: -len(items[i].input_ids))
        bs = max(1, self.cfg.batch_size)
        for start in range(0, len(order), bs):
            chunk = order[start : start + bs]
            for i, trace in zip(chunk, self._run_batch([items[i] for i in chunk])):
                results[i] = trace
        return results  # type: ignore[return-value]

    def _build_items(
        self,
        prompts: Sequence[TokenizedPrompt],
        responses: Sequence[SampleRecord] | None,
    ) -> list[_Item]:
        for p in prompts:
            p.verify()
        if responses is None:
            return [
                _Item(
                    trace_key=make_trace_key(p.question_id, "prompt"),
                    prompt_ids_sha1=p.prompt_ids_sha1,
                    input_ids=list(p.prompt_token_ids),
                    prompt_len=len(p.prompt_token_ids),
                )
                for p in prompts
            ]
        by_qid = {p.question_id: p for p in prompts}
        items = []
        for r in responses:
            p = by_qid.get(r.question_id)
            if p is None:
                raise KeyError(f"no tokenized prompt for response {r.sample_key!r}")
            if r.prompt_ids_sha1 != p.prompt_ids_sha1:
                raise ValueError(f"{r.sample_key}: response was generated from a different prompt")
            items.append(
                _Item(
                    trace_key=make_trace_key(p.question_id, "prompt_response", r.sample_key),
                    prompt_ids_sha1=p.prompt_ids_sha1,
                    input_ids=list(p.prompt_token_ids) + list(r.token_ids),
                    prompt_len=len(p.prompt_token_ids),
                )
            )
        return items

    def _run_batch(self, batch: list[_Item]) -> list[RouterTrace]:
        B = len(batch)
        T = max(len(it.input_ids) for it in batch)
        if self.max_positions is not None and T > self.max_positions:
            raise ValueError(f"sequence length {T} exceeds max_position_embeddings={self.max_positions}")

        # Right padding: under causal attention, valid positions never attend to pads,
        # so per-token router logits are independent of batch composition.
        input_ids = torch.full((B, T), self.pad_id, dtype=torch.long)
        attention_mask = torch.zeros((B, T), dtype=torch.long)
        for b, it in enumerate(batch):
            n = len(it.input_ids)
            input_ids[b, :n] = torch.tensor(it.input_ids, dtype=torch.long)
            attention_mask[b, :n] = 1
        dev = input_device(self.loaded)
        input_ids_dev = input_ids.to(dev)
        attention_mask_dev = attention_mask.to(dev)

        with torch.inference_mode():
            synchronize(self.loaded.device)
            t0 = time.perf_counter()
            out = self.base_model(
                input_ids=input_ids_dev,
                attention_mask=attention_mask_dev,
                use_cache=False,
                output_router_logits=True,
            )
            synchronize(self.loaded.device)
            prefill_seconds = time.perf_counter() - t0

            router = getattr(out, "router_logits", None)
            if router is None or len(router) != len(self.moe_layers):
                got = None if router is None else len(router)
                raise RuntimeError(f"expected router logits for {len(self.moe_layers)} MoE layers, got {got}")
            # Each entry is (B*T, E); keep full float precision until storage.
            stacked = torch.stack([r.reshape(B, T, -1).float().cpu() for r in router])  # (L, B, T, E)
            if stacked.shape[-1] != self.num_experts:
                raise RuntimeError(f"router has {stacked.shape[-1]} experts, expected {self.num_experts}")

            lm_stats: list[tuple[torch.Tensor, torch.Tensor] | None] = [None] * B
            lm_seconds = None
            if self.cfg.lm_stats:
                t1 = time.perf_counter()
                hidden = out.last_hidden_state
                for b, it in enumerate(batch):
                    lm_stats[b] = self._lm_stats(hidden[b, : len(it.input_ids)], input_ids_dev[b, : len(it.input_ids)])
                synchronize(self.loaded.device)
                lm_seconds = time.perf_counter() - t1

        timing = {
            "prefill_seconds": prefill_seconds,
            "lm_stats_seconds": lm_seconds,
            "batch_size": B,
            "padded_len": T,
            "device": str(self.loaded.device),
        }
        traces = []
        for b, it in enumerate(batch):
            n = len(it.input_ids)
            lp, ent = lm_stats[b] if lm_stats[b] is not None else (None, None)
            traces.append(
                RouterTrace(
                    trace_key=it.trace_key,
                    model_key=self.loaded.spec.key,
                    prompt_ids_sha1=it.prompt_ids_sha1,
                    input_ids=input_ids[b, :n].clone(),
                    prompt_len=it.prompt_len,
                    moe_layer_indices=list(self.moe_layers),
                    router_logits=stacked[:, b, :n, :].clone(),
                    num_experts=self.num_experts,
                    top_k=self.top_k,
                    lm_token_logprobs=lp,
                    lm_entropy=ent,
                    timing=dict(timing),
                    provenance=self.provenance,
                )
            )
        return traces

    def _lm_stats(self, hidden: torch.Tensor, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Next-token log-probs [n-1] and predictive entropy [n] for one unpadded sequence."""
        n = hidden.shape[0]
        chunk = max(1, self.cfg.lm_stats_chunk_size)
        head_device = self.lm_head.weight.device
        token_logprobs = torch.empty(max(n - 1, 0), dtype=torch.float32)
        entropy = torch.empty(n, dtype=torch.float32)
        ids = ids.to(head_device)
        for s in range(0, n, chunk):
            e = min(n, s + chunk)
            logp = F.log_softmax(self.lm_head(hidden[s:e].to(head_device)).float(), dim=-1)  # (c, V)
            entropy[s:e] = (-(logp.exp() * logp).sum(-1)).cpu()
            # Position t predicts token t+1; the last position has no target.
            te = min(e, n - 1)
            if te > s:
                targets = ids[s + 1 : te + 1].unsqueeze(-1)
                token_logprobs[s:te] = logp[: te - s].gather(-1, targets).squeeze(-1).cpu()
        return token_logprobs, entropy
