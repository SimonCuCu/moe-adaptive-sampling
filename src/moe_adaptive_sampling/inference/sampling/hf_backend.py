"""HF Transformers sampling backend: CPU reference implementation and test double.

It produces the same `GenerationResult` schema as the vLLM backend. It is not meant for
bulk pool generation or latency numbers on GPU; use `VLLMSamplingBackend` for that.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import torch
from transformers import GenerationConfig

from ...config import ModelConfig, SamplingParams
from ...keys import make_sample_key
from ...models.device import synchronize
from ...models.loading import LoadedModel, input_device, load_hf_model
from ...types import GenerationResult, SampleRecord, TokenizedPrompt
from .base import SamplingBackend, check_source, request_seed


class HFSamplingBackend(SamplingBackend):
    name = "hf"

    def __init__(self, model_config: ModelConfig, loaded: LoadedModel | None = None) -> None:
        self.model_config = model_config
        self.loaded = loaded if loaded is not None else load_hf_model(model_config)
        tok = self.loaded.tokenizer
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id if tok.pad_token_id is not None else self.eos_id

    @property
    def provenance(self) -> dict[str, Any]:
        return dict(self.loaded.provenance, backend=self.name)

    def _generation_config(self, params: SamplingParams) -> GenerationConfig:
        kwargs: dict[str, Any] = dict(
            max_new_tokens=params.max_tokens,
            num_return_sequences=params.n,
            pad_token_id=self.pad_id,
            eos_token_id=self.eos_id,
            do_sample=not params.is_greedy,
        )
        if not params.is_greedy:
            # top_k=0 disables top-k filtering in HF (its default would be 50).
            kwargs.update(temperature=params.temperature, top_p=params.top_p, top_k=max(params.top_k, 0))
        if params.stop:
            kwargs["stop_strings"] = list(params.stop)
        if params.logprobs is not None:
            kwargs.update(return_dict_in_generate=True, output_scores=True)
        return GenerationConfig(**kwargs)

    def _strip(self, row: list[int]) -> tuple[list[int], str]:
        """Cut padding after the first EOS (kept, like vLLM) and set the finish reason."""
        if self.eos_id is not None and self.eos_id in row:
            return row[: row.index(self.eos_id) + 1], "stop"
        return row, "length"

    def generate(
        self,
        prompts: Sequence[TokenizedPrompt],
        params: SamplingParams,
        source: str,
    ) -> list[GenerationResult]:
        params.validate()
        check_source(params, source)
        gen_cfg = self._generation_config(params)
        model, tok = self.loaded.model, self.loaded.tokenizer
        dev = input_device(self.loaded)
        results = []
        for p in prompts:
            p.verify()
            seed = request_seed(params, p.question_id)
            ids = torch.tensor([p.prompt_token_ids], dtype=torch.long, device=dev)
            extra: dict[str, Any] = {"tokenizer": tok} if params.stop else {}
            # One request at a time so each question's samples depend only on its own seed.
            with torch.inference_mode(), torch.random.fork_rng(devices=[] if dev.type == "cpu" else [dev]):
                if seed is not None:
                    torch.manual_seed(seed)
                synchronize(self.loaded.device)
                t0 = time.perf_counter()
                out = model.generate(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    generation_config=gen_cfg,
                    **extra,
                )
                synchronize(self.loaded.device)
                wall = time.perf_counter() - t0
            sequences = out.sequences if params.logprobs is not None else out
            gen = sequences[:, ids.shape[1] :].cpu()
            cum_logprobs: list[float | None] = [None] * gen.shape[0]
            if params.logprobs is not None:
                # Log-probs under the *processed* sampling distribution (after temperature/top-p).
                trans = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True).cpu()
            samples = []
            for i in range(gen.shape[0]):
                token_ids, finish = self._strip(gen[i].tolist())
                if params.logprobs is not None:
                    cum_logprobs[i] = float(trans[i, : len(token_ids)].sum())
                samples.append(
                    SampleRecord(
                        sample_key=make_sample_key(p.question_id, source, i),  # type: ignore[arg-type]
                        prompt_ids_sha1=p.prompt_ids_sha1,
                        text=tok.decode(token_ids, skip_special_tokens=True),
                        token_ids=token_ids,
                        num_tokens=len(token_ids),
                        finish_reason=finish,
                        cumulative_logprob=cum_logprobs[i],
                    )
                )
            results.append(
                GenerationResult(
                    question_id=p.question_id,
                    source=source,
                    prompt_ids_sha1=p.prompt_ids_sha1,
                    samples=samples,
                    sampling_params=self.params_dict(params, seed),
                    timing={"wall_seconds": wall, "batch_size": 1, "backend": self.name},
                    provenance=self.provenance,
                )
            )
        return results
