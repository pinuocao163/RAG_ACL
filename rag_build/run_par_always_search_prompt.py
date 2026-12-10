"""Prompt-level alternative to the zero-search runtime trigger (locked New validation, Qwen3-8B, 2,700 questions).

Reruns the seed agent end to end with one added instruction sentence that requires at least one search before
answering, everything else identical to action_validation (greedy, same budgets, same e5-base-v2 index).  The
comparison with the archived run is end to end, so it carries trajectory noise (Table 1); we report the
zero-search rate, the macro-F1 change on originally zero-search and originally searched questions, and costs.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import functools
import itertools
import json
import os
import tempfile
import time
from pathlib import Path

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment, load_program
from par_budget_study import HERE, load_records
from prepare_par_confirmation import fingerprint
from rag_env.scoring import exact_match
from run_par_native_study import BASE_SEED, run as run_seed

SEED_PROGRAM = HERE / "heldout_programs/seed/src/program.py"
QUESTIONS = HERE / "heldout/action_validation2700"
ADDED = "You can search as many times as you want."
REQUIREMENT = " You must call the search engine at least once before giving the final answer."


def instructed(base: str) -> str:
    if base.count(ADDED) != 1:
        raise ValueError("Seed instruction changed; refusing to patch")
    return base.replace(ADDED, ADDED + REQUIREMENT)


def prepare(runs: Path, output: Path) -> dict:
    import importlib.util
    spec = importlib.util.spec_from_file_location("seed_program_text", SEED_PROGRAM)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    plan = {
        "cohort": "Locked New validation (2,700 questions, 450 per benchmark), same IDs and order as action_validation",
        "questions_manifest_sha256": fingerprint(QUESTIONS / "manifest.json"),
        "reference_checkpoints_sha256": fingerprint(runs / "action_validation/checkpoints.jsonl"),
        "model": "Qwen3-8B", "precision": "BF16 (vLLM)", "seed": BASE_SEED, "greedy": True,
        "instruction": instructed(module.INSTRUCTION),
        "change": REQUIREMENT.strip(),
        "primary": "Zero-search rate and macro-F1 change versus the archived action_validation run (end to end)",
    }
    path = output / "protocol.json"
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != plan:
            raise ValueError("Protocol changed since it was frozen")
    else:
        write_json(path, plan)
    return plan


async def with_colocated_services(args, evaluate) -> None:
    from rag_env.llm import LLMService
    from rag_env.retriever import DenseRetriever, RetrievalService
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    dense = DenseRetriever(args.assets, device=args.retriever_device, stream_index=True, score_chunk_rows=250_000)
    llm = object.__new__(LLMService)
    model_dir = str(args.model.resolve())
    llm.tokenizer = AutoTokenizer.from_pretrained(model_dir)
    llm.gpu_memory_utilization = args.gpu_memory_utilization
    llm.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=model_dir, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=args.gpu_memory_utilization,
        tensor_parallel_size=1, enable_chunked_prefill=True, enable_prefix_caching=True, enforce_eager=False,
        max_num_seqs=48, max_num_batched_tokens=4096, seed=BASE_SEED, disable_log_stats=True,
    ))
    llm._ids = itertools.count()
    llm.failures = 0
    args._layout = f"colocated_gpu_util{args.gpu_memory_utilization}"
    service = RetrievalService(dense)
    service.start()
    try:
        await evaluate(args, llm, service)
    finally:
        await service.close()
        llm.shutdown()


async def run_instructed(args, llm, retrieval) -> None:
    plan = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    base_solve = load_program(SEED_PROGRAM)
    solve = functools.partial(base_solve, instruction=plan["instruction"])
    args.questions, args.seed_only = QUESTIONS, True
    started = time.monotonic()
    await run_seed(args, llm, retrieval, solve=solve)
    write_json(args.output / "seed_session.json", {"layout": args._layout, "seconds": time.monotonic() - started})


def analyze(runs: Path, output: Path) -> dict:
    ref_cp = load_records(runs / "action_validation/checkpoints.jsonl")
    ref_pr = load_records(runs / "action_validation/predictions.jsonl")
    new_cp = load_records(output / "checkpoints.jsonl")
    new_pr = load_records(output / "predictions.jsonl")
    if ref_pr.keys() != new_pr.keys():
        raise ValueError("Instructed run covers different questions")
    ids = sorted(ref_pr)
    d0 = [q for q in ids if ref_cp[q]["usage"]["retrieval_calls"] == 0]
    searched = [q for q in ids if q not in set(d0)]
    delta = {q: float(new_pr[q]["f1"]) - float(ref_pr[q]["f1"]) for q in ids}
    runtime = runs / "depth0_runtime_newval"
    arms = {name: load_records(runtime / f"{name}.jsonl") for name in ("pre_forced_searchr1", "thinking_q_show", "short_q_show")}
    vecs = {"instructed_minus_original": delta,
            "instructed_minus_original_on_zero_search": {q: delta[q] if q in set(d0) else 0.0 for q in ids},
            "instructed_minus_original_on_searched": {q: delta[q] if q not in set(d0) else 0.0 for q in ids}}
    for name, rows in arms.items():
        rule = {q: (float(rows[q]["f1"]) - float(ref_pr[q]["f1"])) if q in set(d0) else 0.0 for q in ids}
        vecs[f"instructed_minus_{name}_rule"] = {q: delta[q] - rule[q] for q in ids}
    eff = paired_effects(vecs, datasets(ref_pr, ids))
    eff_d0 = paired_effects({"instructed_minus_original": {q: delta[q] for q in d0}}, datasets(ref_pr, d0))

    def em(pr, q):
        return int(exact_match(pr[q]["answer"], pr[q]["golden_answers"]))

    def flips(qs):
        return {"fix": sum(em(ref_pr, q) == 0 and em(new_pr, q) == 1 for q in qs),
                "break": sum(em(ref_pr, q) == 1 and em(new_pr, q) == 0 for q in qs)}

    n = len(ids)
    usage = lambda cp: {k: sum(cp[q]["usage"][k] for q in ids) / n for k in ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")}
    by_ds = {}
    for ds, qs in sorted(datasets(ref_pr, ids).items()):
        by_ds[ds] = {"original": sum(ref_cp[q]["usage"]["retrieval_calls"] == 0 for q in qs) / len(qs),
                     "instructed": sum(new_cp[q]["usage"]["retrieval_calls"] == 0 for q in qs) / len(qs)}
    return {
        "n": n,
        "zero_search_original": len(d0),
        "zero_search_instructed": sum(new_cp[q]["usage"]["retrieval_calls"] == 0 for q in ids),
        "originally_zero_still_zero": sum(new_cp[q]["usage"]["retrieval_calls"] == 0 for q in d0),
        "zero_search_by_dataset": by_ds,
        "answer_changed_on_searched": sum(new_pr[q]["answer"] != ref_pr[q]["answer"] for q in searched) / len(searched),
        "effects": eff,
        "effect_conditional_on_zero_search": eff_d0["instructed_minus_original"],
        "flips_zero_search": flips(d0), "flips_searched": flips(searched),
        "costs": {"original": usage(ref_cp), "instructed": usage(new_cp)},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027 directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("prepare", "run", "analyze"))
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--concurrent", type=int, default=48)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--retriever-device", default="cuda:0", help="Torch device for the streamed index, e.g. cuda:1")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.runs, args.output)
        if args.phase == "run":
            with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
                configure_offline_environment(Path(scratch))
                asyncio.run(with_colocated_services(args, run_instructed))
        elif args.phase == "analyze":
            report = analyze(args.runs, args.output)
            write_json(args.output / "analysis.json", report)
            e = report["effects"]
            print(f"Zero-search: {report['zero_search_original']} -> {report['zero_search_instructed']} "
                  f"(still zero {report['originally_zero_still_zero']})")
            for k, v in e.items():
                print(f"  {k}: {100*v['estimate']:+.2f} [{100*v['ci95'][0]:+.2f}, {100*v['ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
