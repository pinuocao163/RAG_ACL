"""Operator entry point that reuses recorded first answers and shown passages."""

from __future__ import annotations

import json
import os
from pathlib import Path

from audit import audit_review
from program import FirstAnswer, ShownEvidence
from rag_env import Passage, QuestionContext
from rag_env.budget import BudgetUsage

with Path(os.environ["RAG_PAR_REVIEW_CHECKPOINTS"]).open(encoding="utf-8") as stream:
    CHECKPOINTS = {row["qid"]: row for row in map(json.loads, stream)}


async def solve(ctx: QuestionContext) -> str:
    record = CHECKPOINTS[ctx.qid]
    if record["question"] != ctx.question:
        raise ValueError("review checkpoint does not match the evaluation question")
    ctx.budget.usage = BudgetUsage(**record["usage"])
    ctx._calls = ctx.budget.usage.llm_calls
    tracker = ShownEvidence(ctx.question.strip())
    tracker.add_passages([Passage(**row, score=0.0) for row in record["passages"]])
    first = FirstAnswer("", record["answer"], record["forced"], tracker, tuple(tracker.passages.values()))
    return await audit_review(ctx, first, run_reference=False)
