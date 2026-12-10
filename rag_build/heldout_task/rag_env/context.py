"""The only interface a candidate method has to the LLM and the retriever.

Each question gets its own ``QuestionContext``. Every LLM and retrieval call goes through
it and is charged to that question's budget; a call that would exceed the budget raises
``BudgetExceeded`` and is not executed.
"""

from __future__ import annotations

import random
import zlib

from .budget import Budget, BudgetLimits
from .llm import MAX_LOGPROBS, Generation, LLMService
from .retriever import Passage, RetrievalService

MAX_TRACE_LINES = 200
MAX_TRACE_LINE_CHARS = 2000


class QuestionContext:
    def __init__(
        self,
        *,
        qid: str,
        question: str,
        llm: LLMService,
        retrieval: RetrievalService,
        limits: BudgetLimits,
        base_seed: int,
    ) -> None:
        self.qid = qid
        self.question = question
        self.budget = Budget(limits)
        self.seed = (base_seed * 1_000_003 + zlib.crc32(qid.encode())) & 0x7FFFFFFF
        self.rng = random.Random(self.seed)
        self._llm = llm
        self._retrieval = retrieval
        self._calls = 0
        self.trace: list[str] = []

    @property
    def limits(self) -> BudgetLimits:
        return self.budget.limits

    def remaining(self) -> dict:
        return self.budget.remaining()

    def apply_chat_template(self, messages: list[dict], enable_thinking: bool = False) -> str:
        """Render chat messages to the exact prompt string ``generate(prompt=...)`` accepts."""
        return self._llm.apply_chat_template(messages, enable_thinking=enable_thinking)

    def count_tokens(self, text: str) -> int:
        return len(self._llm.encode(text))

    async def generate(
        self,
        messages: list[dict] | None = None,
        *,
        prompt: str | None = None,
        enable_thinking: bool = False,
        max_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 1.0,
        n: int = 1,
        stop: list[str] | None = None,
        logprobs: int | None = None,
        seed: int | None = None,
    ) -> list[Generation]:
        """Generate ``n`` completions from chat ``messages`` or a raw ``prompt`` string.

        ``max_tokens`` is per sample and is clipped to the remaining generated-token budget.
        ``logprobs`` (<= 5) returns per-token log-probabilities with top alternatives.
        """
        if (messages is None) == (prompt is None):
            raise ValueError("pass exactly one of messages or prompt")
        if n < 1 or n > 16:
            raise ValueError("n must be in [1, 16]")
        if n > 1 and temperature <= 0:
            raise ValueError("n > 1 requires temperature > 0 (greedy samples are identical)")
        if logprobs is not None and not 0 <= logprobs <= MAX_LOGPROBS:
            raise ValueError(f"logprobs must be in [0, {MAX_LOGPROBS}]")
        if prompt is None:
            prompt = self._llm.apply_chat_template(messages, enable_thinking=enable_thinking)
        prompt_ids = self._llm.encode(prompt)
        allowed = self.budget.charge_llm(len(prompt_ids), max_tokens, n)
        self._calls += 1
        outputs = await self._llm.generate(
            prompt_ids,
            max_tokens=allowed,
            temperature=temperature,
            top_p=top_p,
            n=n,
            stop=stop,
            logprobs=logprobs,
            seed=self.seed + self._calls if seed is None else seed,
        )
        self.budget.settle_llm(sum(o.generated_tokens for o in outputs))
        return outputs

    async def retrieve(self, query: str | list[str], k: int = 3):
        """Dense top-``k`` passages for one query (list of Passage) or several (list of lists)."""
        queries = [query] if isinstance(query, str) else list(query)
        if not queries or any(not isinstance(q, str) or not q.strip() for q in queries):
            raise ValueError("queries must be non-empty strings")
        self.budget.charge_retrieval(len(queries), k)
        rows = await self._retrieval.search([q.strip() for q in queries], k)
        return rows[0] if isinstance(query, str) else rows

    def log(self, message: str) -> None:
        """Keep a short per-question trace (saved for a sample of questions)."""
        if len(self.trace) < MAX_TRACE_LINES:
            self.trace.append(str(message)[:MAX_TRACE_LINE_CHARS])


__all__ = ["Generation", "Passage", "QuestionContext"]
