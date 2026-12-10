"""Qwen3-8B served in-process by vLLM's async engine (continuous batching across questions)."""

from __future__ import annotations

import asyncio
import itertools
import os
from dataclasses import dataclass
from pathlib import Path

# Operator-only override for the cross-model study (default: the task's Qwen3-8B). An absolute
# path replaces the assets location (pathlib joins it as-is).
LLM_SUBDIR = os.environ.get("RAG_LLM_SUBDIR", "models/Qwen3-8B")
MAX_MODEL_LEN = 16384
# GPUs are shared: size vLLM's memory share from what is actually free (this only changes
# the KV-cache size, i.e. throughput, not the outputs' semantics).
MAX_GPU_MEMORY_UTILIZATION = 0.85
GPU_MEMORY_MARGIN_BYTES = 2 * 1024**3
MIN_LLM_MEMORY_BYTES = 22 * 1024**3
MAX_LOGPROBS = 5


def free_memory_utilization() -> float:
    import torch

    free, total = torch.cuda.mem_get_info(0)
    usable = free - GPU_MEMORY_MARGIN_BYTES
    if usable < MIN_LLM_MEMORY_BYTES:
        raise RuntimeError(
            f"LLM GPU has {free / 2**30:.1f} GiB free; needs >= "
            f"{(MIN_LLM_MEMORY_BYTES + GPU_MEMORY_MARGIN_BYTES) / 2**30:.0f} GiB (shared GPU is busy)"
        )
    return round(min(MAX_GPU_MEMORY_UTILIZATION, usable / total), 3)


@dataclass(frozen=True)
class TokenLogprob:
    token: str
    logprob: float
    top: tuple[tuple[str, float], ...]  # alternatives incl. the sampled token, best first


@dataclass(frozen=True)
class Generation:
    text: str
    finish_reason: str | None
    prompt_tokens: int
    generated_tokens: int
    logprobs: tuple[TokenLogprob, ...] | None = None
    token_ids: tuple[int, ...] | None = None


class LLMService:
    def __init__(
        self, assets_dir: Path, seed: int = 0, gpu_memory_utilization: float | None = None
    ) -> None:
        from transformers import AutoTokenizer
        from vllm import AsyncEngineArgs, AsyncLLMEngine

        model_dir = str(assets_dir / LLM_SUBDIR)
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
        if gpu_memory_utilization is None:
            gpu_memory_utilization = free_memory_utilization()
        self.gpu_memory_utilization = gpu_memory_utilization
        self.engine = AsyncLLMEngine.from_engine_args(
            AsyncEngineArgs(
                model=model_dir,
                dtype="bfloat16",
                max_model_len=MAX_MODEL_LEN,
                gpu_memory_utilization=self.gpu_memory_utilization,
                enable_prefix_caching=True,
                max_num_seqs=256,
                seed=seed,
                disable_log_stats=True,
            )
        )
        self._ids = itertools.count()
        # Engine-side failures (not budget refusals): the evaluator fails the run on these, so a
        # broken engine is never scored as a method's wrong answers.
        self.failures = 0

    def apply_chat_template(self, messages: list[dict], enable_thinking: bool = False) -> str:
        return self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
        )

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False)

    async def generate(
        self,
        prompt_ids: list[int],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        n: int,
        stop: list[str] | None,
        logprobs: int | None,
        seed: int | None,
    ) -> list[Generation]:
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        from vllm.sampling_params import RequestOutputKind

        output_kind = RequestOutputKind.FINAL_ONLY if logprobs == 0 else RequestOutputKind.CUMULATIVE
        params = SamplingParams(
            n=n,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            stop=stop,
            logprobs=logprobs,
            seed=seed,
            output_kind=output_kind,
        )
        final = None
        try:
            async for output in self.engine.generate(
                TokensPrompt(prompt_token_ids=prompt_ids), params, f"req-{next(self._ids)}"
            ):
                final = output
        except asyncio.CancelledError:
            raise
        except Exception:
            self.failures += 1
            raise
        if final is None:
            self.failures += 1
            raise RuntimeError("LLM engine returned no output")
        results = []
        for completion in final.outputs:
            token_logprobs = None
            if logprobs is not None and completion.logprobs is not None:
                token_logprobs = tuple(
                    _token_logprob(token_id, entry)
                    for token_id, entry in zip(completion.token_ids, completion.logprobs, strict=True)
                )
            results.append(
                Generation(
                    text=completion.text,
                    finish_reason=completion.finish_reason,
                    prompt_tokens=len(prompt_ids),
                    generated_tokens=len(completion.token_ids),
                    logprobs=token_logprobs,
                    token_ids=tuple(completion.token_ids) if token_logprobs is not None else None,
                )
            )
        return results

    def shutdown(self) -> None:
        shutdown = getattr(self.engine, "shutdown", None)
        if callable(shutdown):
            shutdown()


def _token_logprob(token_id: int, entry: dict) -> TokenLogprob:
    ranked = sorted(entry.values(), key=lambda item: item.rank if item.rank is not None else 1 << 30)
    chosen = entry.get(token_id)
    return TokenLogprob(
        token=(chosen.decoded_token or "") if chosen is not None else "",
        logprob=float(chosen.logprob) if chosen is not None else float("-inf"),
        top=tuple((item.decoded_token or "", float(item.logprob)) for item in ranked),
    )
