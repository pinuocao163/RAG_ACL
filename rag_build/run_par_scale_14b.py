"""Experiment E3: 500-question stratified 14B scale & model-family generalization (Qwen3-14B & Qwen2.5-14B-Instruct)."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from analyze_par_matched_budgets import apportion
from analyze_par_routing import write_json
from evaluate import configure_offline_environment, load_program, load_questions, summarize, write_outputs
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
from rag_env import BudgetLimits, Passage, QuestionContext
from rag_env.scoring import exact_match, token_f1
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, RecordedSeedContext, answer_token_scores, collect, with_services
from run_par_reasoning_review import SHORT_SUFFIX, parse_thinking

SCALE_SALT = "par-scale-14b-500-v1"
THINKING_CAP = 2048


def prepare(source_questions_dir: Path, output: Path, count: int = 500) -> None:
    if (output / "protocol.json").exists():
        raise ValueError("E3 14B scale protocol already frozen in this directory")
    q_out = output / "questions_500"
    q_out.mkdir(parents=True, exist_ok=True)

    raw_by_ds: dict[str, list[tuple[str, dict]]] = {}
    for path in sorted(source_questions_dir.glob("*.jsonl")):
        ds = path.stem
        rows = []
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                qid = hashlib.sha1(f"{ds}/{row['id']}".encode()).hexdigest()[:16]
                rows.append((qid, row))
        raw_by_ds[ds] = rows

    quotas = apportion(count, {ds: len(rows) for ds, rows in raw_by_ds.items()})

    def by_hash(item: tuple[str, dict]):
        qid = item[0]
        return hashlib.sha256(f"{SCALE_SALT}/{qid}".encode()).digest(), qid

    selected_qids = []
    strata = []
    for ds, quota in sorted(quotas.items()):
        picked = sorted(raw_by_ds[ds], key=by_hash)[:quota]
        with (q_out / f"{ds}.jsonl").open("w", encoding="utf-8") as out:
            for qid, row in picked:
                out.write(json.dumps(row, ensure_ascii=False) + "\n")
                selected_qids.append(qid)
        strata.append({"dataset": ds, "pool": len(raw_by_ds[ds]), "sampled": len(picked)})

    report = {
        "cohort": "500-question stratified sample from disjoint Confirmation-3,125",
        "source_dir": source_questions_dir.name,
        "salt": SCALE_SALT,
        "questions": len(selected_qids),
        "strata": strata,
        "question_ids": sorted(selected_qids),
        "models": ["Qwen3-14B", "Qwen2.5-14B-Instruct"],
        "arms": ["no_probe", "q_show", "q_hide", "qa_show", "qa_hide", "q_show_thinking (Qwen3-14B)"],
        "seed": BASE_SEED,
    }
    write_json(output / "protocol.json", report)
    print(f"Prepared E3 14B protocol: {len(selected_qids)} questions across {len(strata)} datasets -> {q_out}", flush=True)


async def run_model(args, llm, retrieval) -> None:
    limits = BudgetLimits()
    questions = load_questions(args.questions)
    questions.sort(key=lambda row: hashlib.sha256(f"{BASE_SEED}/{row['qid']}".encode()).digest())
    q_map = {item["qid"]: item for item in questions}
    inputs = {item["qid"]: {"qid": item["qid"], "question": item["question"]} for item in questions}
    solve = load_program(HERE / "heldout_programs/seed/src/program.py")

    def make_context(item, cls=QuestionContext):
        return cls(
            qid=item["qid"],
            question=item["question"],
            llm=llm,
            retrieval=retrieval,
            limits=limits,
            base_seed=BASE_SEED,
        )

    # 1. Natural Search-R1 trajectories
    async def first(item: dict) -> dict:
        ctx = make_context(item, RecordedSeedContext)
        t0 = time.monotonic()
        answer = (await solve(ctx)).strip()[:MAX_ANSWER_CHARS]
        forced = not any(line.startswith("answer: ") for line in ctx.trace)
        try:
            scores = answer_token_scores(ctx.last_generation, llm.tokenizer, answer, forced)
        except Exception:
            scores = []
        return {
            "qid": ctx.qid,
            "question": ctx.question,
            "answer": answer,
            "forced": forced,
            "passages": ctx.passages,
            "usage": ctx.budget.usage.as_dict(),
            "answer_token_scores": scores,
            "mean_logprob": mean(s["logprob"] for s in scores) if scores else None,
            "trace": ctx.trace,
            "error": None,
            "seconds": round(time.monotonic() - t0, 2),
        }

    started = time.monotonic()
    checkpoints = await collect(inputs, args.output / "checkpoints.jsonl", "First answers", args.concurrent, first)
    records = [checkpoints[item["qid"]] for item in questions]
    metrics, correct, message = summarize(questions, records, {"questions": time.monotonic() - started})
    write_outputs(args.output, questions, records, metrics, correct, message)
    if (args.output / "metrics.json").exists():
        (args.output / "metrics.json").replace(args.output / "seed_metrics.json")

    eligible = {qid: rec for qid, rec in checkpoints.items() if budget_eligible(rec)}
    print(f"E3 {args.output.name}: {len(eligible)}/{len(checkpoints)} eligible for paired reviews.", flush=True)

    # 2. Retrieve Q and Q+A top-3 probes once (shared across Show/Hide and Short/Thinking)
    async def fetch_probes(rec: dict) -> dict:
        ctx_q = make_context(rec)
        ctx_q.budget = initial_budget(rec)
        q_ps = await ctx_q.retrieve(rec["question"].strip(), k=PROBE_K)
        ctx_qa = make_context(rec)
        ctx_qa.budget = initial_budget(rec)
        qa_ps = await ctx_qa.retrieve(f"{rec['question'].strip()} {rec['answer']}", k=PROBE_K)
        return {
            "q_passages": [asdict(p) for p in q_ps],
            "qa_passages": [asdict(p) for p in qa_ps],
        }

    probes = await collect(eligible, args.output / "probes.jsonl", "Probes(Q & Q+A)", args.concurrent, fetch_probes)

    def make_review_arm(arm_name: str, route: str | None, show_first: bool, thinking: bool = False):
        think_end_id = None
        if thinking:
            ids = llm.tokenizer.encode("</think>", add_special_tokens=False)
            think_end_id = ids[0]

        async def _eval(rec: dict) -> dict:
            qid = rec["qid"]
            seen = {p["pid"] for p in rec["passages"]}
            if route is None:
                new_ps = []
            else:
                raw_ps = probes[qid]["q_passages"] if route == "question_only" else probes[qid]["qa_passages"]
                new_ps = [
                    Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                    for p in raw_ps
                    if p["pid"] not in seen
                ]
            ev = evidence_for(rec, new_ps)
            short_p = prompt_for(llm.tokenizer, rec, ev, show_first=show_first)
            if thinking:
                if not short_p.endswith(SHORT_SUFFIX):
                    raise ValueError(f"Unexpected Qwen3 thinking-off template for {args.model}")
                prompt = short_p.removesuffix(SHORT_SUFFIX)
                prompt_ids = llm.encode(prompt)
                gens = await llm.generate(
                    prompt_ids,
                    max_tokens=THINKING_CAP,
                    temperature=0.0,
                    top_p=1.0,
                    n=1,
                    stop=None,
                    logprobs=0,
                    seed=BASE_SEED,
                )
                o = gens[0]
                proposal, thought_tokens, closed = parse_thinking(llm.tokenizer, list(o.token_ids or ()), think_end_id)
                proposal = proposal[:MAX_ANSWER_CHARS]
            else:
                prompt_ids = llm.encode(short_p)
                gens = await llm.generate(
                    prompt_ids,
                    max_tokens=MAX_ANSWER_TOKENS,
                    temperature=0.0,
                    top_p=1.0,
                    n=1,
                    stop=["</answer>"],
                    logprobs=None,
                    seed=BASE_SEED,
                )
                o = gens[0]
                proposal = o.text.strip()[:MAX_ANSWER_CHARS]
                thought_tokens = 0
                closed = True

            matched = bool(proposal) and proposal_matched(proposal, ev)
            returned = proposal if matched else rec["answer"]
            gold = q_map[qid]["golden_answers"]
            return {
                "qid": qid,
                "arm": arm_name,
                "route": route or "no_probe",
                "show_first": show_first,
                "thinking": thinking,
                "n_new_passages": len(new_ps),
                "proposal": proposal,
                "proposal_matched": matched,
                "answer": returned,
                "closed": closed,
                "thought_tokens": thought_tokens,
                "prompt_tokens": o.prompt_tokens,
                "generated_tokens": o.generated_tokens,
                "f1": float(token_f1(returned, gold)),
                "em": int(exact_match(returned, gold)),
            }

        return _eval

    arm_specs = [
        ("no_probe", None, True, False),
        ("q_show", "question_only", True, False),
        ("q_hide", "question_only", False, False),
        ("qa_show", "question_and_answer", True, False),
        ("qa_hide", "question_and_answer", False, False),
    ]
    if args.thinking:
        arm_specs.append(("q_show_thinking", "question_only", True, True))

    for arm_name, route, show_first, thinking in arm_specs:
        conc = min(args.concurrent, 64) if thinking else args.concurrent
        await collect(
            eligible,
            args.output / f"{arm_name}.jsonl",
            f"Arm:{arm_name}",
            conc,
            make_review_arm(arm_name, route, show_first, thinking),
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_prep = sub.add_parser("prepare")
    p_prep.add_argument("source_questions", type=Path)
    p_prep.add_argument("output", type=Path)
    p_prep.add_argument("--questions", type=int, default=500)

    p_run = sub.add_parser("run")
    p_run.add_argument("questions", type=Path)
    p_run.add_argument("model", type=Path)
    p_run.add_argument("assets", type=Path)
    p_run.add_argument("output", type=Path)
    p_run.add_argument("--concurrent", type=int, default=128)
    p_run.add_argument("--thinking", action="store_true")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prepare":
        prepare(args.source_questions, args.output, args.questions)
        return

    from rag_env import llm
    llm.LLM_SUBDIR = str(args.model.resolve())
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix="par-e3-") as scratch:
            configure_offline_environment(Path(scratch))
            asyncio.run(with_services(args, run_model))


if __name__ == "__main__":
    main()
