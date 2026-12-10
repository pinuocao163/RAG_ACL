"""Baseline: Search-o1 (Li et al., 2025) on Qwen3-8B thinking mode.

The model reasons inside its thinking block and emits <|begin_search_query|> q
<|end_search_query|> when it needs knowledge. Retrieved passages go through a separate
Reason-in-Documents call that extracts only the information relevant to the current
reasoning step; the condensed result is injected as <|begin_search_result|> ...
<|end_search_result|> and reasoning continues. A final short answer is extracted.

Adaptation for the comparison harness (see hyperparameter_comparison.md): the algorithm,
prompts and hyperparameters below are the reference implementation's, unchanged. The only
additions are observational: a per-question diagnostics sidecar (no extra LLM or retrieval
calls, never changes an answer) and the post-hoc ``python program.py --results_dir <dir>``
mode that writes ``_results.json`` and ``analysis/*.csv`` (see analysis_outputs).
"""

from __future__ import annotations

import os
import time

import analysis_outputs

if __name__ == "__main__":
    # Post-hoc analysis mode: `python program.py --results_dir <evaluator results dir>`
    # writes _results.json and analysis/*.csv (see analysis_outputs). It runs before the
    # rag_env import so it needs neither GPUs nor torch/vLLM.
    _SRC_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROGRAM_DIR = os.path.dirname(_SRC_DIR)
    if not os.path.exists(os.path.join(_PROGRAM_DIR, "program_spec.toml")):
        _PROGRAM_DIR = _SRC_DIR
    raise SystemExit(analysis_outputs.main(default_results_dir=_SRC_DIR,
                                           program_dir=_PROGRAM_DIR))

from rag_env import BudgetExceeded, QuestionContext

TOP_K = 5
MAX_SEARCHES = 4
SEGMENT_TOKENS = 640
REFINE_TOKENS = 256
INSTRUCTION = (
    "You are a reasoning assistant with access to a Wikipedia search tool. When you need "
    "knowledge, write <|begin_search_query|> your query <|end_search_query|>; the system "
    "then returns relevant information as <|begin_search_result|> ... <|end_search_result|>. "
    "You may search up to {max_searches} times. Finish with the final answer in the form "
    "\\boxed{{answer}} using as few words as possible.\n\nQuestion: {question}"
)
REFINE = (
    "Previous reasoning:\n{reasoning}\n\nCurrent search query: {query}\n\nSearched web pages:\n"
    "{passages}\n\nExtract only the information from the pages that helps answer the current "
    "query and advance the reasoning, in at most three sentences. If nothing is relevant, "
    'write "No helpful information found."'
)
NO_INFO = "no helpful information found"


def boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start < 0:
        return None
    depth, out = 0, []
    for ch in text[start + 7 :]:
        if ch == "{":
            depth += 1
        elif ch == "}":
            if depth == 0:
                return "".join(out).strip()
            depth -= 1
        out.append(ch)
    return None


# ---------------------------------------------------------------------------------------
# Observational diagnostics (analysis only; no LLM/retrieval calls, never changes answers)
# ---------------------------------------------------------------------------------------

QUESTION_DIAGNOSTICS = analysis_outputs.QuestionDiagnostics()


def _diagnostics_header(ctx: QuestionContext) -> dict:
    """Run-level context for the analysis sidecar: method hyperparameters and budget limits."""
    names = ("TOP_K", "MAX_SEARCHES", "SEGMENT_TOKENS", "REFINE_TOKENS")
    limits = ctx.limits
    return {
        "config": {"method": "search_o1", "enable_thinking": True,
                   **{name: globals()[name] for name in names}},
        "limits": {k: getattr(limits, k) for k in vars(limits)},
    }


def _new_diag() -> dict:
    return {"t0": time.monotonic(), "steps": [], "n_segments": 0, "n_length_segments": 0,
            "n_searches": 0, "n_search_rejected": 0, "n_refine_no_info": 0,
            "refine_chars": 0, "stop_reason": "unknown", "answer_source": "none",
            "final_budget_exceeded": False}


def _log_step(diag: dict, kind: str, gen, search: bool = False) -> None:
    try:
        diag["steps"].append({"kind": kind, "prompt_tokens": gen.prompt_tokens,
                              "gen_tokens": gen.generated_tokens,
                              "finish_reason": gen.finish_reason, "search": search})
    except Exception:  # noqa: BLE001 - diagnostics must never change the answer
        pass


def _record_diagnostics(ctx: QuestionContext, diag: dict, outcome: str, final) -> None:
    """One sidecar row per question; exceptions are swallowed inside ``record``."""
    try:
        row = {
            "qid": ctx.qid,
            "seed": ctx.seed,
            "outcome": outcome,
            "final_answer": final,
            "wall_seconds": round(time.monotonic() - diag.pop("t0"), 3),
            "usage": ctx.budget.usage.as_dict(),
            "n_agent_steps": len(diag["steps"]),
            **diag,
        }
    except Exception:  # noqa: BLE001
        row = {"qid": getattr(ctx, "qid", None), "outcome": outcome, "final_answer": final}
    QUESTION_DIAGNOSTICS.record(row, lambda: _diagnostics_header(ctx))


async def solve(ctx: QuestionContext) -> str:
    diag = _new_diag()
    try:
        final = await _solve(ctx, diag)
    except BaseException as exc:  # timeout/cancellation/crash: record, then re-raise unchanged
        _record_diagnostics(ctx, diag, type(exc).__name__, None)
        raise
    _record_diagnostics(ctx, diag, "returned", final)
    return final


# ---------------------------------------------------------------------------------------
# Search-o1 (reference algorithm, unchanged apart from the diag counters)
# ---------------------------------------------------------------------------------------


async def _solve(ctx: QuestionContext, diag: dict) -> str:
    prompt = ctx.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(max_searches=MAX_SEARCHES,
                                                        question=ctx.question)}],
        enable_thinking=True,
    )
    reasoning = ""
    searches = 0
    try:
        while True:
            out = await ctx.generate(prompt=prompt + reasoning, max_tokens=SEGMENT_TOKENS,
                                     stop=["<|end_search_query|>"])
            step = out[0].text
            reasoning += step
            diag["n_segments"] += 1
            diag["n_length_segments"] += out[0].finish_reason == "length"
            answer = boxed(step)
            if answer:
                _log_step(diag, "answer", out[0])
                diag["stop_reason"], diag["answer_source"] = "boxed_in_reasoning", "reasoning"
                return answer
            if out[0].finish_reason == "stop" and "<|begin_search_query|>" in step:
                _log_step(diag, "search", out[0], search=True)
                query = step.split("<|begin_search_query|>")[-1].strip()
                reasoning += "<|end_search_query|>\n"
                if searches >= MAX_SEARCHES or not query:
                    diag["n_search_rejected"] += 1
                    reasoning += ("<|begin_search_result|>Search limit reached; answer now."
                                  "<|end_search_result|>\n")
                    continue
                searches += 1
                diag["n_searches"] = searches
                passages = await ctx.retrieve(query, k=TOP_K)
                docs = "\n".join(f"Doc {i + 1}{p.format()}" for i, p in enumerate(passages))
                refined = await ctx.generate(
                    [{"role": "user", "content": REFINE.format(
                        reasoning=reasoning[-3000:], query=query, passages=docs)}],
                    max_tokens=REFINE_TOKENS,
                )
                _log_step(diag, "refine", refined[0])
                diag["n_refine_no_info"] += NO_INFO in refined[0].text.lower()
                diag["refine_chars"] += len(refined[0].text.strip())
                reasoning += (f"<|begin_search_result|>{refined[0].text.strip()}"
                              "<|end_search_result|>\n")
                continue
            _log_step(diag, "other", out[0])
            if out[0].finish_reason != "length":
                diag["stop_reason"] = "reasoning_ended"
                break
    except BudgetExceeded:
        diag["stop_reason"] = "budget_exceeded"
    try:
        final = await ctx.generate(
            prompt=prompt + reasoning + "\n</think>\n\nThe final answer is \\boxed{",
            max_tokens=32,
            stop=["}"],
        )
    except BudgetExceeded:
        diag["final_budget_exceeded"], diag["answer_source"] = True, "empty"
        return ""
    _log_step(diag, "final", final[0])
    diag["answer_source"] = "final_extraction"
    return final[0].text.strip()
