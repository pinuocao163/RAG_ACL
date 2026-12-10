"""Freeze a disjoint sample and test first-answer states from trained Search-R1."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from functools import partial
from pathlib import Path

from analyze_par_matched_budgets import apportion
from analyze_par_routing import write_json
from evaluate import configure_offline_environment, load_program, load_questions
from par_budget_study import HERE, load_records
from prepare_par_confirmation import fingerprint
from run_par_action_validation import locked_json, validate_actions, with_tensor_services
from run_par_native_study import run as run_seed

MODEL = "PeterJinGo/SearchR1-nq_hotpotqa_train-qwen2.5-7b-it-em-ppo"
REVISION = "74d46a43224daa612b5f27174e1c58b35587ee92"
N_EVAL = 500
N_INDEPENDENT = 1800
SALT = "par-search-r1-confirmation-20261202"
INSTRUCTION = (
    "Answer the question below. Reason in <think> and </think> whenever you receive evidence. "
    "Use <search> query </search> to request missing facts. Retrieved passages arrive in <information> tags. "
    "Finish with a brief answer in <answer> and </answer>.\nQuestion: {question}\n"
)
SHORT_ANSWER_EXAMPLE = (
    "Answer the given question. Each time you get new information, reason first inside <think> and </think>. "
    "When you need more facts, request them with <search> query </search>. Results appear within <information> tags. "
    "When you have enough information, return only the concise answer, with no explanation, in <answer> and </answer>, "
    "for example <answer> Beijing </answer>. Question: {question}\n"
)


def prepare(source, destination, output, prompt_format):
    rows = load_questions(source)
    groups = defaultdict(list)
    for row in rows:
        groups[row["dataset"]].append(row)
    quotas = apportion(N_EVAL, {d: len(v) for d, v in groups.items()})
    chosen = [row for d, records in sorted(groups.items()) for row in sorted(
        records, key=lambda r: hashlib.sha256(f"{SALT}/{r['qid']}".encode()).digest())[:quotas[d]]]
    destination.mkdir(parents=True, exist_ok=True)
    for d in groups:
        payload = "".join(json.dumps({"id": r["source_id"], "question": r["question"], "golden_answers": r["golden_answers"]},
                                     ensure_ascii=False) + "\n" for r in chosen if r["dataset"] == d)
        path = destination / f"{d}.jsonl"
        if path.exists() and path.read_text() != payload:
            raise ValueError(f"The locked subset changed at {path}")
        if not path.exists():
            path.write_text(payload, encoding="utf-8")
    instruction = INSTRUCTION if prompt_format == "pilot" else SHORT_ANSWER_EXAMPLE
    extra = {} if prompt_format == "pilot" else {
        "prompt_source": "https://github.com/PeterGriffinJin/Search-R1/blob/main/infer.py",
        "purpose": "Sensitivity to answer formatting after the pilot generated many sentence-length drafts.",
    }
    locked_json(output / "protocol.json", {"questions": N_EVAL, "ids": sorted(row["qid"] for row in chosen),
                "dataset_counts": quotas, "subset_of_manifest": fingerprint(source / "manifest.json"),
                "generating_checkpoint": MODEL, "revision": REVISION, "search_instruction": instruction,
                "reviewer": "Qwen3-8B with the fixed short-review prompt",
                "controls": "Shared E5 index and matched search cap, greedy decoding, same draft in each paired review.",
                **extra})


def prepare_independent(questions, output):
    manifest = questions / "manifest.json"
    rows = load_questions(questions)
    if len(rows) != N_INDEPENDENT or sorted({r["dataset"] for r in rows}) != [
        "2wikimultihopqa", "hotpotqa", "musique", "nq", "popqa", "triviaqa",
    ]:
        raise ValueError("Use the locked six-dataset, 1,800-question split")
    quotas = {dataset: sum(r["dataset"] == dataset for r in rows) for dataset in sorted({r["dataset"] for r in rows})}
    if set(quotas.values()) != {300} or len(set(r["qid"] for r in rows)) != N_INDEPENDENT:
        raise ValueError("The heldout split requires 300 unique questions per dataset")
    locked_json(output / "protocol.json", {
        "questions": N_INDEPENDENT,
        "ids": sorted(r["qid"] for r in rows),
        "dataset_counts": quotas,
        "split_manifest_sha256": fingerprint(manifest),
        "generating_checkpoint": MODEL,
        "revision": REVISION,
        "search_instruction": SHORT_ANSWER_EXAMPLE,
        "prompt_source": "https://github.com/PeterGriffinJin/Search-R1/blob/main/infer.py",
        "reviewer": "Qwen3-8B with the fixed short-review prompt",
        "all_eligible": True,
        "primary_population": "At least one first-answer retrieval and no lexical match in question or history, among eligible states",
        "primary_outcome": "Paired macro token F1 of Retrieve minus Reread using lexical acceptance",
        "secondary": ["Absolute Keep, Reread, and Retrieve macro-F1 with EM fixes and breaks at depths 0, 1, and 2+",
                      "Paired Reread and Retrieve relative to Keep in each group", "Fixed 10% lexical allocation"],
        "review": {"draft": "show", "query": "question only", "top_k": 3, "max_generated_tokens": 32},
        "sample_size": "300 new questions per dataset. The 43/500 pilot target rate projects about 155 prior-search unmatched states.",
    })


async def collect_seed(args, llm, retrieval):
    args.seed_only = True
    path = HERE / "heldout_programs/seed/src/program.py"
    solve = partial(load_program(path), instruction=args._instruction)
    started = time.monotonic()
    await run_seed(args, llm, retrieval, solve=solve)
    write_json(args.output / "seed_session.json", {"layout": args._layout, "seconds": time.monotonic() - started})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("prepare", "seed", "review"))
    parser.add_argument("--source", type=Path)
    parser.add_argument("--prompt-format", choices=("pilot", "short-example"), default="pilot")
    parser.add_argument("--independent", action="store_true", help="Freeze the 1,800-question all-eligible protocol")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--concurrent", type=int, default=24)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.phase == "prepare":
        if args.independent:
            prepare_independent(args.questions, args.output)
        elif args.source is None:
            parser.error("--source is required when freezing the subset")
        else:
            prepare(args.source, args.questions, args.output, args.prompt_format)
        return
    plan = json.loads((args.output / "protocol.json").read_text())
    args._instruction = plan["search_instruction"]
    args._all_eligible = plan.get("all_eligible", False)
    if sorted(r["qid"] for r in load_questions(args.questions)) != plan["ids"] or args.model is None:
        parser.error("Supply the locked questions and local model")
    if args._all_eligible and fingerprint(args.questions / "manifest.json") != plan["split_manifest_sha256"]:
        raise ValueError("The heldout sample manifest changed")
    if args.phase == "review":
        if args.model.name != "Qwen3-8B":
            parser.error("Use Qwen3-8B as the constant reviewer")
        if len(load_records(args.output / "checkpoints.jsonl")) != plan["questions"] or not (args.output / "predictions.jsonl").is_file():
            raise ValueError("Complete the Search-R1 first-answer run before reviewing")
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
            configure_offline_environment(Path(scratch))
            asyncio.run(with_tensor_services(args, collect_seed if args.phase == "seed" else validate_actions,
                                             allow_single=True))


if __name__ == "__main__":
    main()
