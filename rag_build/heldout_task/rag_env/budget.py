"""Per-question inference budget, enforced by the evaluator-owned environment."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field


class BudgetExceeded(RuntimeError):
    """Raised when a call would exceed the question's budget; the call is not executed."""


@dataclass(frozen=True)
class BudgetLimits:
    # Every candidate method is compared at the same per-question budget.
    max_llm_calls: int = 12
    max_generated_tokens: int = 4096  # summed over calls and over all n samples
    max_prompt_tokens_per_call: int = 12288
    max_retrieval_calls: int = 8  # one query = one call; a list of q queries costs q calls
    max_passages_per_call: int = 10
    max_passages_total: int = 50


@dataclass
class BudgetUsage:
    llm_calls: int = 0
    generated_tokens: int = 0
    prompt_tokens: int = 0
    retrieval_calls: int = 0
    passages: int = 0
    rejected_calls: int = 0
    events: list[str] = field(default_factory=list)

    def as_dict(self) -> dict:
        data = asdict(self)
        data.pop("events")
        return data


class Budget:
    def __init__(self, limits: BudgetLimits) -> None:
        self.limits = limits
        self.usage = BudgetUsage()

    def _reject(self, message: str) -> None:
        self.usage.rejected_calls += 1
        raise BudgetExceeded(message)

    def charge_llm(self, prompt_tokens: int, max_new_tokens: int, n: int) -> int:
        """Reserve one LLM call; returns the per-sample max_tokens actually allowed."""
        lim, use = self.limits, self.usage
        if use.llm_calls + 1 > lim.max_llm_calls:
            self._reject(f"LLM call limit {lim.max_llm_calls} reached")
        if prompt_tokens > lim.max_prompt_tokens_per_call:
            self._reject(
                f"prompt has {prompt_tokens} tokens > limit {lim.max_prompt_tokens_per_call}"
            )
        remaining = lim.max_generated_tokens - use.generated_tokens
        per_sample = min(max_new_tokens, remaining // max(n, 1))
        if per_sample < 1:
            self._reject(f"generated-token budget {lim.max_generated_tokens} exhausted")
        use.llm_calls += 1
        use.prompt_tokens += prompt_tokens
        return per_sample

    def settle_llm(self, generated_tokens: int) -> None:
        self.usage.generated_tokens += generated_tokens

    def charge_retrieval(self, num_queries: int, k: int) -> None:
        lim, use = self.limits, self.usage
        if k < 1 or k > lim.max_passages_per_call:
            self._reject(f"k={k} outside [1, {lim.max_passages_per_call}]")
        if use.retrieval_calls + num_queries > lim.max_retrieval_calls:
            self._reject(f"retrieval call limit {lim.max_retrieval_calls} reached")
        if use.passages + num_queries * k > lim.max_passages_total:
            self._reject(f"passage limit {lim.max_passages_total} reached")
        use.retrieval_calls += num_queries
        use.passages += num_queries * k

    def remaining(self) -> dict:
        lim, use = self.limits, self.usage
        return {
            "llm_calls": lim.max_llm_calls - use.llm_calls,
            "generated_tokens": lim.max_generated_tokens - use.generated_tokens,
            "retrieval_calls": lim.max_retrieval_calls - use.retrieval_calls,
            "passages": lim.max_passages_total - use.passages,
        }
