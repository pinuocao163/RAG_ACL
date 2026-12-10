"""Replay a locked 2×2 review design or run two paired end-to-end replicates."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
from dataclasses import asdict
from pathlib import Path

from par_budget_study import (
    HERE,
    MAX_ANSWER_TOKENS,
    PROBE_K,
    budget_eligible,
    evidence_for,
    initial_budget,
    load_records,
    prompt_for,
    proposal_matched,
)
from evaluate import load_program, load_questions
from rag_env import BudgetLimits, QuestionContext
from rag_env.budget import BudgetUsage
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect, run_offline

REPLICATE_SEEDS = (2028, 2029)
COSTS = ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")


def order_key(seed: int, qid: str) -> bytes:
    return hashlib.sha256(f"{seed}/{qid}".encode()).digest()


def make_context(row, llm, retrieval, seed):
    return QuestionContext(qid=row["qid"], question=row["question"], llm=llm, retrieval=retrieval,
                           limits=BudgetLimits(), base_seed=seed)


async def run_factorial(args, llm, retrieval) -> None:
    records = load_records(args.native / "checkpoints.jsonl")
    questions = {row["qid"]: row["question"] for row in load_questions(args.questions)}
    if records.keys() != questions.keys() or any(questions[qid] != row["question"] or row["error"]
                                                for qid, row in records.items()):
        raise ValueError("The factorial study requires complete first-answer states on its question split")
    eligible = {qid: records[qid] for qid in sorted(records, key=lambda qid: order_key(3027, qid))
                if budget_eligible(records[qid])}

    async def evaluate(record):
        async def route(use_answer):
            question = record["question"].strip()
            query = f"{question} {record['answer']}" if use_answer else question
            probe_ctx = make_context(record, llm, retrieval, BASE_SEED)
            probe_ctx.budget = initial_budget(record)
            passages = await probe_ctx.retrieve(query, k=PROBE_K)
            after_probe = probe_ctx.budget.usage.as_dict()
            evidence = evidence_for(record, passages)

            async def review(show_first):
                ctx = make_context(record, llm, retrieval, BASE_SEED)
                ctx.budget.usage = BudgetUsage(**after_probe)
                prompt = prompt_for(llm.tokenizer, record, evidence, show_first=show_first)
                results = await ctx.generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
                proposal = results[0].text.strip()
                accepted = proposal_matched(proposal, evidence)
                usage = ctx.budget.usage.as_dict()
                return ("visible" if show_first else "hidden"), {
                    "proposal": proposal, "proposal_matched": accepted,
                    "answer": (proposal if accepted else record["answer"]).strip()[:MAX_ANSWER_CHARS],
                    **{key: usage[key] - record["usage"][key] for key in COSTS},
                }

            exposures = (True, False) if order_key(3027, record["qid"])[1] & 1 else (False, True)
            reviews = await asyncio.gather(*(review(exposure) for exposure in exposures))
            return ("answer" if use_answer else "question"), [asdict(passage) for passage in passages], dict(reviews)

        routes = (True, False) if order_key(3027, record["qid"])[0] & 1 else (False, True)
        results = await asyncio.gather(*(route(use_answer) for use_answer in routes))
        return {"qid": record["qid"], "probes": {name: passages for name, passages, _ in results},
                "reviews": {f"{name}_{exposure}": row for name, _, reviews in results
                            for exposure, row in reviews.items()}}

    await collect(eligible, args.output / "factorial.jsonl", "Factorial review", args.concurrent, evaluate)


async def run_replicates(args, llm, retrieval) -> None:
    programs = {mode: load_program(HERE / f"heldout_programs/{program}/src/program.py")
                for mode, program in (("seed", "seed"), ("par", "par_full"))}
    questions = load_questions(args.questions)
    for index, seed in enumerate(REPLICATE_SEEDS):
        inputs = {row["qid"]: {"qid": row["qid"], "question": row["question"]}
                  for row in sorted(questions, key=lambda row: order_key(seed, row["qid"]))}
        order = ("seed", "par") if index == 0 else ("par", "seed")
        for mode in order:
            solve = programs[mode]

            async def evaluate(row):
                ctx = make_context(row, llm, retrieval, seed)
                answer = (await solve(ctx)).strip()[:MAX_ANSWER_CHARS]
                first = answer
                if mode == "par":
                    first = next(line.removeprefix("answer: ") for line in ctx.trace if line.startswith("answer: "))
                    first = first.strip()[:MAX_ANSWER_CHARS]
                return {"qid": ctx.qid, "question": ctx.question, "answer": answer, "first": first,
                        "usage": ctx.budget.usage.as_dict(), "trace": ctx.trace,
                        "review_rounds": sum(line.startswith("review_round: ") for line in ctx.trace)}

            await collect(inputs, args.output / f"{mode}_{seed}.jsonl", f"{mode} replicate {seed}",
                          args.concurrent, evaluate)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("factorial", "replicates"))
    parser.add_argument("questions", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--native", type=Path, help="Complete native first-answer run for the factorial study")
    parser.add_argument("--concurrent", type=int, default=128)
    args = parser.parse_args()
    if args.mode == "factorial" and args.native is None:
        parser.error("factorial requires --native")
    if args.concurrent < 1:
        parser.error("--concurrent must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    run_offline(args, run_factorial if args.mode == "factorial" else run_replicates)


if __name__ == "__main__":
    main()
