"""Seed method: zero-shot iterative search (Search-R1-style prompt) with Qwen3-8B.

The model reasons in plain text, issues ``<search> query </search>`` to retrieve the top-3
wiki passages (returned inside ``<information>``), and finishes with ``<answer> ... </answer>``.
If it has not answered when the step or budget limit is reached, it is forced to answer.
"""

from __future__ import annotations

import re

from rag_env import BudgetExceeded, QuestionContext

MAX_SEARCHES = 6
TOP_K = 3
STEP_MAX_TOKENS = 384
ANSWER_MAX_TOKENS = 32

INSTRUCTION = (
    "Answer the given question. Reason step by step about what you know and what you still "
    "need. Whenever you lack some knowledge, call a search engine with <search> query "
    "</search>; it returns the top Wikipedia passages between <information> and "
    "</information>. You can search as many times as you want. When no further external "
    "knowledge is needed, give the final answer inside <answer> and </answer> without "
    "explanation, using as few words as possible, for example <answer> Beijing </answer>.\n"
    "Question: {question}\n"
)

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


def format_passages(passages) -> str:
    return "\n".join(f"Doc {i + 1}{p.format()}" for i, p in enumerate(passages))


async def force_answer(ctx: QuestionContext, prompt: str) -> str:
    try:
        outputs = await ctx.generate(
            prompt=prompt + "\nI must give my final answer now. <answer>",
            max_tokens=ANSWER_MAX_TOKENS,
            stop=["</answer>"],
        )
    except BudgetExceeded:
        return ""
    return outputs[0].text.strip()


async def solve(ctx: QuestionContext, *, instruction: str = INSTRUCTION) -> str:
    prompt = ctx.apply_chat_template(
        [{"role": "user", "content": instruction.format(question=ctx.question.strip())}],
        enable_thinking=False,
    )
    for _ in range(MAX_SEARCHES + 1):
        try:
            outputs = await ctx.generate(
                prompt=prompt, max_tokens=STEP_MAX_TOKENS, stop=["</search>", "</answer>"]
            )
        except BudgetExceeded:
            return await force_answer(ctx, prompt)
        step = outputs[0].text
        if outputs[0].finish_reason == "stop" and "<answer>" in step:
            answer = step.split("<answer>")[-1]
            ctx.log(f"answer: {answer.strip()}")
            return answer.strip()
        if "<search>" in step:
            query = step.split("<search>")[-1].strip()
            prompt += step + "</search>\n"
            if not query:
                continue
            try:
                passages = await ctx.retrieve(query, k=TOP_K)
            except BudgetExceeded:
                return await force_answer(ctx, prompt)
            ctx.log(f"search: {query}")
            prompt += f"<information>\n{format_passages(passages)}\n</information>\n"
            continue
        # Neither a search nor an answer: keep the text and ask for the answer directly.
        prompt += step
        break
    return await force_answer(ctx, prompt)
