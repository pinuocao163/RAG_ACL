"""Run fresh seed trajectories with generation-time confidence and share one review per eligible case."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import math
import os
import tempfile
import time
from dataclasses import asdict
from pathlib import Path
from statistics import mean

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

from evaluate import configure_offline_environment, load_program, load_questions, summarize, write_outputs
from rag_env import BudgetLimits, QuestionContext

BASE_SEED = 2027
MAX_ANSWER_CHARS = 300


class RecordedSeedContext(QuestionContext):
    """Record only returned observations and native tokens, leaving the seed policy in place."""

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.passages = []
        self.last_generation = None

    async def generate(self, *args, **kwargs):
        outputs = await super().generate(*args, **kwargs, logprobs=0)
        self.last_generation = outputs[0]
        return outputs

    async def retrieve(self, query, k=PROBE_K):
        passages = await super().retrieve(query, k)
        self.passages.extend({"pid": p.pid, "title": p.title, "text": p.text} for p in passages)
        return passages


def answer_token_scores(generation, tokenizer, answer: str, forced: bool) -> list[dict]:
    if not answer:
        return []
    if not generation or not generation.token_ids or not generation.logprobs:
        raise ValueError("The generated answer has no token log probabilities")
    text = generation.text
    start = 0 if forced else text.rindex("<answer>") + len("<answer>")
    start += len(text[start:]) - len(text[start:].lstrip())
    end = start + len(answer)
    if text[start:end] != answer:
        raise ValueError("The stored answer does not align with the original generation")

    pieces = [score.token for score in generation.logprobs]
    offsets = [0]
    buffered = set()
    if "".join(pieces).startswith(text):
        for piece in pieces:
            offsets.append(offsets[-1] + len(piece))
    else:
        # Some non-ASCII fragments are represented as separate byte tokens.
        ids = generation.token_ids
        options = {"skip_special_tokens": True, "clean_up_tokenization_spaces": False}
        if not tokenizer.decode(ids, **options).startswith(text):
            raise ValueError("Tokenizer output does not align with the decoded generation")
        special_ids = set(tokenizer.all_special_ids)
        for i in range(1, len(ids) + 1):
            prefix = tokenizer.decode(ids[:i], **options)
            offset = len(os.path.commonprefix((prefix, text)))
            if offset == offsets[-1] and ids[i - 1] not in special_ids and prefix[offset:].startswith("\ufffd"):
                buffered.add(i - 1)
            offsets.append(offset)
    scores = []
    pending = []
    for i, (token, score) in enumerate(zip(generation.token_ids, generation.logprobs, strict=True)):
        value = {"token_id": token, "logprob": score.logprob}
        if i in buffered:
            pending.append(value)
            continue
        if max(start, offsets[i]) < min(end, offsets[i + 1]):
            scores.extend(pending)
            scores.append(value)
        if offsets[i] != offsets[i + 1]:
            pending.clear()
    if any(not math.isfinite(score["logprob"]) for score in scores):
        raise ValueError("Missing log probability for a sampled answer token")
    if not scores:
        raise ValueError("No generated token overlaps the stored answer")
    return scores


async def collect(items, path: Path, name: str, concurrency: int, evaluate_item) -> dict:
    existing = load_records(path) if path.exists() else {}
    if existing.keys() - items.keys():
        raise ValueError(f"{path}: contains questions outside this experiment")
    semaphore = asyncio.Semaphore(concurrency)
    started = time.monotonic()
    with path.open("a", encoding="utf-8") as stream:
        async def one(qid: str, item: dict) -> None:
            async with semaphore:
                try:
                    result = await evaluate_item(item)
                except Exception as exc:
                    raise RuntimeError(f"{name}: {qid}: {exc}") from exc
                stream.write(json.dumps({"qid": qid, **result}, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                existing[qid] = result
                if len(existing) % 100 == 0 or len(existing) == len(items):
                    print(f"{name} {len(existing)}/{len(items)} in {time.monotonic()-started:.0f}s", flush=True)

        async with asyncio.TaskGroup() as group:
            for qid, item in items.items():
                if qid not in existing:
                    group.create_task(one(qid, item))
    return existing


async def run(args, llm, retrieval, *, solve=None, record_confidence=True) -> None:
    limits = BudgetLimits()
    questions = load_questions(args.questions)
    # A fresh, fixed submission order; ground-truth answers are only read by summarize below.
    questions.sort(key=lambda row: hashlib.sha256(f"{BASE_SEED}/{row['qid']}".encode()).digest())
    inputs = {item["qid"]: {"qid": item["qid"], "question": item["question"]} for item in questions}
    if solve is None:
        solve = load_program(HERE / "heldout_programs/seed/src/program.py")
    def make_context(item, cls=QuestionContext):
        return cls(qid=item["qid"], question=item["question"], llm=llm, retrieval=retrieval,
                   limits=limits, base_seed=BASE_SEED)

    async def first(item: dict) -> dict:
        ctx = make_context(item, RecordedSeedContext)
        t0 = time.monotonic()
        answer = (await solve(ctx)).strip()[:MAX_ANSWER_CHARS]
        forced = not any(line.startswith("answer: ") for line in ctx.trace)
        scores = answer_token_scores(ctx.last_generation, llm.tokenizer, answer, forced) if record_confidence else []
        return {
            "qid": ctx.qid, "question": ctx.question, "answer": answer,
            "forced": forced, "passages": ctx.passages, "usage": ctx.budget.usage.as_dict(),
            "answer_token_scores": scores, "mean_logprob": mean(s["logprob"] for s in scores) if scores else None,
            "trace": ctx.trace, "error": None, "seconds": round(time.monotonic() - t0, 2),
        }

    started = time.monotonic()
    checkpoints = await collect(inputs, args.output / "checkpoints.jsonl", "First answers", args.concurrent, first)
    records = [checkpoints[item["qid"]] for item in questions]
    metrics, correct, message = summarize(questions, records, {"questions": time.monotonic() - started})
    write_outputs(args.output, questions, records, metrics, correct, message)
    (args.output / "metrics.json").replace(args.output / "seed_metrics.json")
    eligible = {qid: record for qid, record in checkpoints.items() if budget_eligible(record)}
    if args.seed_only:
        return

    async def review(record: dict) -> dict:
        ctx = make_context(record)
        ctx.budget = initial_budget(record)
        passages = await ctx.retrieve(f"{record['question'].strip()} {record['answer']}", k=PROBE_K)
        evidence = evidence_for(record, passages)
        prompt = prompt_for(llm.tokenizer, record, evidence, show_first=True)
        generations = await ctx.generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
        proposal = generations[0].text.strip()
        matched = proposal_matched(proposal, evidence)
        usage = ctx.budget.usage.as_dict()
        return {
            "qid": ctx.qid, "mode": "probe", "passages": [asdict(p) for p in passages],
            "proposal": proposal, "proposal_matched": matched,
            "answer": (proposal if matched else record["answer"]).strip()[:MAX_ANSWER_CHARS],
            **{key: usage[key] - record["usage"][key]
               for key in ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")},
        }

    await collect(eligible, args.output / "outcomes.jsonl", "Reviews", args.concurrent, review)


async def with_services(args, evaluate=run) -> None:
    from rag_env.llm import LLMService
    from rag_env.placement import check_devices, wait_for_placement
    from rag_env.retriever import DenseRetriever, RetrievalService, index_layout

    placement = wait_for_placement(*index_layout(args.assets), allow_host_index=True)
    print(placement.describe(), flush=True)
    check_devices(placement)
    dense = DenseRetriever(args.assets, device="cuda:1", spill_device="cuda:0",
                           spill_rows=placement.spill_rows, stream_index=placement.stream_index)
    llm = LLMService(args.model.parent, seed=BASE_SEED, gpu_memory_utilization=placement.llm_gpu_memory_utilization)
    service = RetrievalService(dense)
    service.start()
    try:
        await evaluate(args, llm, service)
    finally:
        await service.close()
        llm.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--concurrent", type=int, default=256)
    parser.add_argument("--seed-only", action="store_true")
    args = parser.parse_args()
    if args.concurrent < 1:
        parser.error("--concurrent must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    run_offline(args, run)


def run_offline(args, evaluate) -> None:
    from rag_env import llm

    llm.LLM_SUBDIR = str(args.model.resolve())
    with (args.output / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A PAR study already owns {args.output}") from exc
        with tempfile.TemporaryDirectory(prefix="par-review-") as scratch:
            configure_offline_environment(Path(scratch))
            asyncio.run(with_services(args, evaluate))


if __name__ == "__main__":
    main()
