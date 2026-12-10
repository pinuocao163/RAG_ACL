"""Generate disjoint first-answer states and the two fixed-input short-review actions."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import itertools
import json
import os
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from analyze_par_matched_budgets import LEXICAL_TIE_SEED, apportion
from analyze_par_routing import write_json
from evaluate import configure_offline_environment, load_questions
from par_budget_study import (
    HERE, MAX_ANSWER_TOKENS, PROBE_K, budget_eligible, evidence_for, initial_budget, load_records,
    prompt_for, proposal_matched,
)
from prepare_par_confirmation import fingerprint
from rag_env import BudgetLimits, Passage, QuestionContext
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect, run as run_seed

N_QUESTIONS = 2700
REVIEW_PERCENT = 10
PRIMARY = "searched_unmatched"


def input_groups(checkpoints):
    groups = {}
    for qid, record in checkpoints.items():
        if budget_eligible(record):
            depth = "searched" if record["usage"]["retrieval_calls"] else "zero"
            match = "matched" if evidence_for(record).grounded(record["answer"]) else "unmatched"
            groups[qid] = f"{depth}_{match}"
    return groups


def allocations(checkpoints, metadata, *, all_eligible=False):
    if checkpoints.keys() != metadata.keys():
        raise ValueError("The fresh checkpoint cohort is incomplete")
    if any(r["error"] or r["question"] != metadata[q]["question"] for q, r in checkpoints.items()):
        raise ValueError("A checkpoint failed or has the wrong question")
    groups = input_groups(checkpoints)
    n = len(checkpoints)
    dataset_counts = Counter(r["dataset"] for r in metadata.values())
    seats = apportion((n * REVIEW_PERCENT + 50) // 100, dataset_counts)
    strata = defaultdict(list)
    for q in groups:
        strata[metadata[q]["dataset"], checkpoints[q]["forced"]].append(q)
    lexical = set()
    for dataset, count in seats.items():
        for forced, quota in apportion(count, {f: len(strata[dataset, f]) for f in (False, True)}).items():
            order = sorted(strata[dataset, forced],
                           key=lambda q: (groups[q].endswith("_matched"),
                                          hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest(), q))
            lexical.update(order[:quota])
    target = set(groups) if all_eligible else {q for q, group in groups.items() if group in ("searched_unmatched", "zero_unmatched")}
    return {"eligible": len(groups), "groups": dict(sorted(Counter(groups.values()).items())),
            "lexical": sorted(lexical), "reviewed": sorted(lexical | target)}


def plan_for(questions):
    return {
        "queries": N_QUESTIONS,
        "split_manifest_sha256": fingerprint(questions / "manifest.json"),
        "model": "Qwen3-8B",
        "scaffold": "Existing greedy Search-R1-style seed scaffold",
        "seed": BASE_SEED,
        "primary_population": PRIMARY,
        "primary_outcome": "Returned token Macro-F1, question-only retrieval minus history reread under lexical acceptance",
        "secondary": ["Proposal quality with substantive acceptance", "Zero-search unmatched subgroup",
                      "Fixed 10% lexical allocation on the cohort"],
        "review": {"draft": "show", "query": "question only", "retrieval_k": PROBE_K,
                   "max_output_tokens": MAX_ANSWER_TOKENS, "temperature": 0, "fallback": "empty or UNKNOWN"},
        "allocation": {"percent": REVIEW_PERCENT, "strata": "dataset, then emitted/forced first answer", "tie_seed": LEXICAL_TIE_SEED},
        "sample_size": "2700 questions (450 per dataset); original 350/3124 searched-and-unmatched rate predicts about 302 states",
    }


def locked_json(path, value):
    if path.exists():
        if json.loads(path.read_text()) != value:
            raise ValueError(f"Frozen input changed: {path}")
    else:
        write_json(path, value)


async def validate_actions(args, llm, retrieval):
    out = args.output
    checkpoints_path = out / "checkpoints.jsonl"
    metadata = {record["qid"]: record for record in load_questions(args.questions)}
    present = len(load_records(checkpoints_path)) if checkpoints_path.exists() else 0
    if present != len(metadata) or not (out / "predictions.jsonl").exists():
        args.seed_only = True
        started = time.monotonic()
        await run_seed(args, llm, retrieval)
        write_json(out / "seed_session.json", {"layout": args._layout, "concurrent": args.concurrent,
                                              "previous_checkpoints": present, "seconds": time.monotonic() - started})
    states = load_records(checkpoints_path)
    allocation = allocations(states, metadata, all_eligible=getattr(args, "_all_eligible", False))
    locked_json(out / "allocations.json", allocation)
    print(f"Frozen primary sample: {allocation['groups'].get(PRIMARY, 0)} of {len(states)}", flush=True)
    subset = {q: states[q] for q in allocation["reviewed"]}

    def context(record):
        ctx = QuestionContext(qid=record["qid"], question=record["question"], llm=llm, retrieval=retrieval,
                              limits=BudgetLimits(), base_seed=BASE_SEED)
        ctx.budget = initial_budget(record)
        return ctx

    async def probe(record):
        docs = await context(record).retrieve(record["question"], k=PROBE_K)
        return {"passages": [asdict(p) for p in docs]}

    probe_start = time.monotonic()
    probes = await collect(subset, out / "probes.jsonl", "New Q-only retrieval", args.concurrent, probe)
    ret_seconds = time.monotonic() - probe_start
    inputs, references = {}, defaultdict(dict)
    for qid, record in subset.items():
        new_docs = [Passage(**p) for p in probes[qid]["passages"]]
        for arm, docs in (("reread", []), ("retrieve", new_docs)):
            evidence = evidence_for(record, docs)
            prompt = prompt_for(llm.tokenizer, record, evidence, show_first=True)
            key = hashlib.sha256(f"{qid}\n{prompt}".encode()).hexdigest()
            inputs.setdefault(key, (record, prompt))
            references[arm][qid] = key

    async def decode(spec):
        record, prompt = spec
        generation, = await context(record).generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
        return {"proposal": generation.text.strip(), "prompt_tokens": generation.prompt_tokens,
                "generated_tokens": generation.generated_tokens, "finish_reason": generation.finish_reason}

    t0 = time.monotonic()
    decoded = await collect(inputs, out / "decodes.jsonl", "Short review prompts", args.concurrent, decode)
    for arm, by_qid in references.items():
        path = out / f"{arm}.jsonl"
        with tempfile.NamedTemporaryFile(mode="w", dir=out, prefix=f".{arm}-", encoding="utf-8", delete=False) as stream:
            for qid, key in by_qid.items():
                record = states[qid]
                docs = probes[qid]["passages"] if arm == "retrieve" else []
                evidence = evidence_for(record, [Passage(**p) for p in docs])
                generation = {**decoded[key]}
                generation.pop("qid", None)
                proposal = generation["proposal"]
                accepted = proposal_matched(proposal, evidence)
                outcome = {"qid": qid, **generation, "prompt_key": key, "passages": docs,
                           "proposal_matched": accepted, "answer": (proposal if accepted else record["answer"]).strip()[:MAX_ANSWER_CHARS],
                           "llm_calls": 1, "retrieval_calls": int(arm == "retrieve"),
                           "new_passages": len(evidence.passages) - len(evidence_for(record).passages)}
                stream.write(json.dumps(outcome, ensure_ascii=False, allow_nan=False) + "\n")
        Path(stream.name).replace(path)
    write_json(out / "review_session.json", {"layout": args._layout, "probe_seconds": ret_seconds,
                                            "combined_review_seconds": time.monotonic() - t0,
                                            "distinct_prompts": len(inputs), "action_rows": 2 * len(subset)})


async def with_tensor_services(args, evaluate, *, use_retrieval=True, allow_single=False):
    """Fit a BF16 reviewer to the available GPU memory."""
    from rag_env.llm import LLMService
    from rag_env.placement import GIB, visible_gpus
    from rag_env.retriever import DenseRetriever, RetrievalService

    deadline = time.monotonic() + 3600
    while True:
        devices = sorted(visible_gpus(), key=lambda g: g.free, reverse=True)[:2]
        if allow_single and devices and devices[0].free >= 25 * GIB:
            devices = devices[:1]
            break
        if len(devices) == 2 and devices[0].free >= (14 if use_retrieval else 11.5) * GIB and devices[1].free >= 11.5 * GIB:
            break
        if time.monotonic() > deadline:
            raise RuntimeError("No two GPUs had sufficient free memory for BF16 tensor parallelism")
        print("Waiting for enough free memory on both GPUs", flush=True)
        await asyncio.sleep(45)
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=",".join(str(g.index) for g in devices),
                      VLLM_USE_V1="1", VLLM_WORKER_MULTIPROC_METHOD="spawn")
    tp = len(devices)
    args._layout = f"tp{tp}_v1_eager_stream"
    args.concurrent = min(args.concurrent, 24)
    retriever = DenseRetriever(args.assets, device="cuda:0", stream_index=True, score_chunk_rows=250_000) if use_retrieval else None
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    model = str(args.model.resolve())
    service = object.__new__(LLMService)
    service.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    service.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=model, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=0.41 if tp == 1 else 0.202,
        tensor_parallel_size=tp, disable_custom_all_reduce=True, enforce_eager=True,
        max_num_seqs=args.concurrent, max_num_batched_tokens=2048,
        enable_chunked_prefill=True, enable_prefix_caching=True, seed=BASE_SEED, disable_log_stats=True))
    service._ids = itertools.count()
    service.failures = 0
    retrieval = RetrievalService(retriever) if retriever else None
    if retrieval:
        retrieval.start()
    try:
        await evaluate(args, service, retrieval)
    finally:
        if retrieval:
            await retrieval.close()
        service.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--concurrent", type=int, default=64)
    parser.add_argument("--placement", choices=("auto", "tensor"), default="auto")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    questions = load_questions(args.questions)
    if len(questions) != N_QUESTIONS or len({r["qid"] for r in questions}) != N_QUESTIONS:
        parser.error(f"The sealed split must have {N_QUESTIONS} unique questions")
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        locked_json(args.output / "protocol.json", plan_for(args.questions))
        if args.model is None:
            print("Frozen the disjoint action-validation protocol.", flush=True)
            return
        if args.model.name != "Qwen3-8B" or not args.model.is_dir() or args.concurrent < 1:
            parser.error("Supply the local Qwen3-8B model and positive concurrency")
        from rag_env import llm
        from run_par_repeated_e2e_runs import with_flexible_services

        llm.LLM_SUBDIR = str(args.model.resolve())
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
            configure_offline_environment(Path(scratch))
            launch = with_tensor_services if args.placement == "tensor" else with_flexible_services
            asyncio.run(launch(args, validate_actions))


if __name__ == "__main__":
    main()
