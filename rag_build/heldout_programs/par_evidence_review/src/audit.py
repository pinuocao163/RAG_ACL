"""Operator entry point for paired review interventions on one natural first answer.

The primary evaluator output is the reference PAR continuation. The other arms
are recorded in the trace under separate copies of the first-answer budget; the
combined runtime is the cost of the audit, not the cost of one policy.
"""

from __future__ import annotations

import asyncio
import json
from copy import copy, deepcopy

from program import FirstAnswer, eligible, first_answer, reference_review, retrieve_probe, review_evidence
from rag_env import QuestionContext


def fork(ctx: QuestionContext) -> QuestionContext:
    branch = copy(ctx)
    branch.budget = deepcopy(ctx.budget)
    branch.rng = copy(ctx.rng)
    branch.trace = []
    return branch


async def review_route(ctx: QuestionContext, first: FirstAnswer, *, include_answer: bool) -> list[dict]:
    probe = await retrieve_probe(ctx, first, include_answer=include_answer)
    hidden, visible = fork(ctx), fork(ctx)
    reviews = await asyncio.gather(
        review_evidence(hidden, first, probe, show_answer=False),
        review_evidence(visible, first, probe, show_answer=True),
    )
    route = "answer" if include_answer else "question"
    return [
        {
            "arm": f"{route}_{exposure}",
            "answer": review.selected.strip()[:300],
            "proposal": review.proposal.strip()[:300],
            "probe_pids": [passage.pid for passage in probe],
            "usage": branch.budget.usage.as_dict(),
        }
        for exposure, branch, review in zip(("hidden", "visible"), (hidden, visible), reviews, strict=True)
    ]


async def audit_review(ctx: QuestionContext, first: FirstAnswer, *, run_reference: bool) -> str:
    in_study = eligible(ctx, first)
    case = {
        "first": first.answer.strip()[:300],
        "eligible": in_study,
        "matched": bool(first.answer) and first.tracker.grounded(first.answer),
        "forced": first.forced,
        "first_usage": ctx.budget.usage.as_dict(),
        "reference": "par" if run_reference else "first",
    }
    ctx.log("par_audit_case: " + json.dumps(case, ensure_ascii=False))
    if not in_study:
        return first.answer

    routes = (
        review_route(fork(ctx), first, include_answer=False),
        review_route(fork(ctx), first, include_answer=True),
    )
    if run_reference:
        question_arms, answer_arms, reference = await asyncio.gather(*routes, reference_review(ctx, first))
    else:
        question_arms, answer_arms = await asyncio.gather(*routes)
        reference = first.answer
    for record in question_arms + answer_arms:
        ctx.log("par_audit_arm: " + json.dumps(record, ensure_ascii=False))
    return reference


async def solve(ctx: QuestionContext) -> str:
    return await audit_review(ctx, await first_answer(ctx), run_reference=True)
