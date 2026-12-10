"""Multi-run independent E2E replication of Original vs. Always-search + paired PAR on 500 locked New-validation questions.

Addresses cross-run replication of:
  1. Prompt-level "always search" vs. Original prompt across 3 independent greedy vLLM runs
     (Run 0 archived from action_validation / always_search_prompt + Runs 1 & 2 fresh),
     reporting run-by-run macro-F1, zero-search rates, fixes, and breaks (total, on original
     zero-search stops, and on already-searched questions).
  2. Paired 10% budgeted Keep/Reread/Retrieve and zero-search runtime rules (Show, short vs.
     Hide, short) on all 3 independent Original runs.
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import hashlib
import itertools
import json
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment, load_program, load_questions
from par_budget_study import (
    HERE, MAX_ANSWER_TOKENS, PROBE_K, budget_eligible, evidence_for, initial_budget,
    load_records, prompt_for, proposal_matched,
)
from rag_env import BudgetLimits, Passage, QuestionContext
from rag_env.scoring import exact_match
from run_par_action_validation import allocations, input_groups
from run_par_always_search_prompt import SEED_PROGRAM, instructed
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect, run as run_seed

SRC_QUESTIONS = HERE / "heldout/action_validation2700"
SUB_QUESTIONS = HERE / "heldout/action_validation500"
RUNS_ROOT = HERE / "eval_runs/par_acl2027"
OUT_ROOT = RUNS_ROOT / "multirun_newval500"
SALT = "par-multirun-newval-500-v1"
TARGET_PER_DS = {
    "2wikimultihopqa": 84,
    "hotpotqa": 84,
    "musique": 83,
    "nq": 83,
    "popqa": 83,
    "triviaqa": 83,
}


def prepare_locked_500() -> list[str]:
    """Create deterministic stratified 500-question subset of action_validation2700 once and lock it."""
    proto_path = OUT_ROOT / "protocol.json"
    SUB_QUESTIONS.mkdir(parents=True, exist_ok=True)
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    # Check if already valid raw JSONL with "id" field
    if proto_path.is_file() and (SUB_QUESTIONS / "manifest.json").is_file():
        sample_line = (SUB_QUESTIONS / "nq.jsonl").read_text(encoding="utf-8").splitlines()[0]
        if '"id"' in sample_line:
            return json.loads(proto_path.read_text(encoding="utf-8"))["question_ids"]

    selected_ids: list[str] = []
    strata = []
    for ds in sorted(TARGET_PER_DS):
        k = TARGET_PER_DS[ds]
        raw_rows = []
        for line in (SRC_QUESTIONS / f"{ds}.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            qid = hashlib.sha1(f"{ds}/{row['id']}".encode()).hexdigest()[:16]
            raw_rows.append((qid, line))
        pool = sorted(raw_rows, key=lambda pair: hashlib.sha256(f"{SALT}/{pair[0]}".encode()).hexdigest())
        chosen = pool[:k]
        out_file = SUB_QUESTIONS / f"{ds}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for _, raw_line in chosen:
                f.write(raw_line.rstrip("\n") + "\n")
        selected_ids.extend(qid for qid, _ in chosen)
        strata.append({"dataset": ds, "pool": len(pool), "sampled": len(chosen)})

    manifest = {
        "questions": len(selected_ids),
        "source": "heldout/action_validation2700",
        "salt": SALT,
        "strata": strata,
    }
    write_json(SUB_QUESTIONS / "manifest.json", manifest)
    plan = {
        **manifest,
        "question_ids": sorted(selected_ids),
        "runs": ["orig_run0 (archived)", "orig_run1", "orig_run2", "always_run0 (archived)", "always_run1", "always_run2"],
    }
    write_json(proto_path, plan)
    return plan["question_ids"]


async def run_reviews_for_checkpoints(
    run_dir: Path, llm, retrieval, concurrency: int = 24
) -> None:
    """Run paired Reread (Show), Retrieve (Show), and Retrieve (Hide) on all review targets + zero-search stops."""
    cp = load_records(run_dir / "checkpoints.jsonl")
    pr = load_records(run_dir / "predictions.jsonl")
    alloc = allocations(cp, pr)
    d0 = {q for q, r in cp.items() if r["usage"]["retrieval_calls"] == 0 and budget_eligible(r)}
    targets = sorted(set(alloc["reviewed"]) | d0)
    write_json(run_dir / "allocations.json", {**alloc, "zero_search_eligible": sorted(d0), "targets": targets})

    limits = BudgetLimits()
    target_map = {q: cp[q] for q in targets}

    async def probe_q(record: dict) -> dict:
        ctx = QuestionContext(
            qid=record["qid"], question=record["question"], llm=llm, retrieval=retrieval,
            limits=limits, base_seed=BASE_SEED,
        )
        ctx.budget = initial_budget(record)
        passages = await ctx.retrieve(record["question"].strip(), k=PROBE_K)
        seen = {p["pid"] for p in record["passages"]}
        new_ps = [p for p in passages if p.pid not in seen]
        return {"passages": [asdict(p) for p in passages], "new_passages": [asdict(p) for p in new_ps]}

    probes = await collect(target_map, run_dir / "probes_q.jsonl", "Probes(Q)", concurrency, probe_q)

    async def run_arm(name: str, use_new: bool, show_first: bool) -> None:
        async def eval_one(record: dict) -> dict:
            q = record["qid"]
            new_ps = (
                [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                 for p in probes[q]["passages"]]
                if use_new else []
            )
            ev = evidence_for(record, new_ps)
            prompt = prompt_for(llm.tokenizer, record, ev, show_first=show_first)
            ctx = QuestionContext(
                qid=q, question=record["question"], llm=llm, retrieval=retrieval,
                limits=limits, base_seed=BASE_SEED,
            )
            ctx.budget = initial_budget(record)
            gens = await ctx.generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
            proposal = gens[0].text.strip()[:MAX_ANSWER_CHARS]
            matched = proposal_matched(proposal, ev)
            usage = ctx.budget.usage.as_dict()
            return {
                "proposal": proposal,
                "proposal_matched": matched,
                "answer": (proposal if matched else record["answer"]).strip()[:MAX_ANSWER_CHARS],
                "prompt_tokens": usage["prompt_tokens"] - record["usage"]["prompt_tokens"],
                "generated_tokens": usage["generated_tokens"] - record["usage"]["generated_tokens"],
            }
        await collect(target_map, run_dir / f"{name}.jsonl", f"Review({name})", concurrency, eval_one)

    await run_arm("reread_show", False, True)
    await run_arm("retrieve_q_show", True, True)
    await run_arm("retrieve_q_hide", True, False)


async def execute_runs(args, run_names: list[str]) -> None:
    prepare_locked_500()

    from rag_env.llm import LLMService
    from rag_env.retriever import DenseRetriever, RetrievalService
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    import importlib.util
    import run_par_native_study as rns
    from evaluate import summarize, write_outputs

    # Load vLLM on cuda:0 first, and place DenseRetriever on retriever_device (cuda:1 by default) to avoid VRAM contention.
    llm = object.__new__(LLMService)
    model_dir = str(args.model.resolve())
    llm.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    llm.gpu_memory_utilization = args.gpu_util
    llm.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=model_dir, dtype="bfloat16", max_model_len=12288, gpu_memory_utilization=args.gpu_util,
        tensor_parallel_size=1, enable_chunked_prefill=True, enable_prefix_caching=False,
        enforce_eager=False, max_num_seqs=args.max_seqs, max_num_batched_tokens=4096,
        seed=BASE_SEED, disable_log_stats=True,
    ))
    llm._ids = itertools.count()
    llm.failures = 0
    dense = DenseRetriever(args.assets, device=args.retriever_device, stream_index=True, score_chunk_rows=250_000)
    service = RetrievalService(dense)
    service.start()
    try:
        spec = importlib.util.spec_from_file_location("seed_prog_mr", SEED_PROGRAM)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        base_solve = load_program(SEED_PROGRAM)
        always_solve = functools.partial(base_solve, instruction=instructed(mod.INSTRUCTION))
        limits = BudgetLimits()

        for run_name in run_names:
            run_dir = OUT_ROOT / run_name
            run_dir.mkdir(parents=True, exist_ok=True)
            is_always = run_name.startswith("always_")
            run_idx = int(run_name[-1])
            solve = always_solve if is_always else base_solve
            t0 = time.monotonic()

            if not (run_dir / "predictions.jsonl").is_file():
                questions = load_questions(SUB_QUESTIONS)
                questions.sort(key=lambda row: hashlib.sha256(f"{SALT}/{run_name}/run{run_idx}/{row['qid']}".encode()).digest())
                inputs = {item["qid"]: {"qid": item["qid"], "question": item["question"]} for item in questions}

                async def first(item: dict, _solve=solve) -> dict:
                    ctx = rns.RecordedSeedContext(
                        qid=item["qid"], question=item["question"], llm=llm, retrieval=service,
                        limits=limits, base_seed=BASE_SEED,
                    )
                    s0 = time.monotonic()
                    answer = (await _solve(ctx)).strip()[:MAX_ANSWER_CHARS]
                    forced = not any(line.startswith("answer: ") for line in ctx.trace)
                    return {
                        "qid": ctx.qid, "question": ctx.question, "answer": answer,
                        "forced": forced, "passages": ctx.passages, "usage": ctx.budget.usage.as_dict(),
                        "answer_token_scores": [], "mean_logprob": None,
                        "trace": ctx.trace, "error": None, "seconds": round(time.monotonic() - s0, 2),
                    }

                cps = await collect(inputs, run_dir / "checkpoints.jsonl", f"{run_name} First", args.concurrent, first)
                records = [cps[item["qid"]] for item in questions]
                metrics, correct, message = summarize(questions, records, {"questions": time.monotonic() - t0})
                write_outputs(run_dir, questions, records, metrics, correct, message)
                (run_dir / "metrics.json").replace(run_dir / "seed_metrics.json")
                write_json(run_dir / "seed_session.json", {"run": run_name, "seconds": round(time.monotonic() - t0, 2)})

            if not is_always:
                await run_reviews_for_checkpoints(run_dir, llm, service, concurrency=args.concurrent)
    finally:
        await service.close()
        llm.shutdown()


def fb_counts(ref_pr: dict, new_ans: dict[str, str], qids: list[str]) -> tuple[int, int]:
    fix = brk = 0
    for q in qids:
        old_em = int(ref_pr[q]["em"])
        new_em = int(exact_match(new_ans[q], ref_pr[q]["golden_answers"]))
        if old_em == 0 and new_em == 1:
            fix += 1
        elif old_em == 1 and new_em == 0:
            brk += 1
    return fix, brk


def analyze_all() -> dict:
    qids = sorted(prepare_locked_500())
    qset = set(qids)

    # Load Run 0 (archived) + Runs 1 & 2 (fresh)
    orig_runs = {}
    always_runs = {}

    # Run 0 from archived full 2,700 runs
    av = RUNS_ROOT / "action_validation"
    asp = RUNS_ROOT / "always_search_prompt"
    d0nv = RUNS_ROOT / "depth0_runtime_newval"
    orig_runs["run0"] = {
        "cp": {q: r for q, r in load_records(av / "checkpoints.jsonl").items() if q in qset},
        "pr": {q: r for q, r in load_records(av / "predictions.jsonl").items() if q in qset},
        "rr": {q: r for q, r in load_records(av / "reread.jsonl").items() if q in qset},
        "rt_show": {q: r for q, r in load_records(av / "retrieve.jsonl").items() if q in qset},
        "d0_show": {q: r for q, r in load_records(d0nv / "short_q_show.jsonl").items() if q in qset},
        "d0_hide": {q: r for q, r in load_records(d0nv / "short_q_hide.jsonl").items() if q in qset},
    }
    always_runs["run0"] = {
        "cp": {q: r for q, r in load_records(asp / "checkpoints.jsonl").items() if q in qset},
        "pr": {q: r for q, r in load_records(asp / "predictions.jsonl").items() if q in qset},
    }

    for idx in (1, 2):
        od = OUT_ROOT / f"orig_run{idx}"
        ad = OUT_ROOT / f"always_run{idx}"
        if (od / "predictions.jsonl").is_file():
            orig_runs[f"run{idx}"] = {
                "cp": load_records(od / "checkpoints.jsonl"),
                "pr": load_records(od / "predictions.jsonl"),
                "rr": load_records(od / "reread_show.jsonl"),
                "rt_show": load_records(od / "retrieve_q_show.jsonl"),
                "d0_show": load_records(od / "retrieve_q_show.jsonl"),
                "d0_hide": load_records(od / "retrieve_q_hide.jsonl"),
            }
        if (ad / "predictions.jsonl").is_file():
            always_runs[f"run{idx}"] = {
                "cp": load_records(ad / "checkpoints.jsonl"),
                "pr": load_records(ad / "predictions.jsonl"),
            }

    ds_map = datasets(orig_runs["run0"]["pr"], qids)
    def macro_f1(pr_map: dict) -> float:
        by_ds = defaultdict(list)
        for q in qids:
            by_ds[pr_map[q]["dataset"]].append(float(pr_map[q]["f1"]))
        return fmean(fmean(v) for v in by_ds.values())

    report: dict = {"n": len(qids), "orig_runs": {}, "always_runs": {}, "matched_pairs": {}, "cross_pairs": []}

    # Per-run Original summaries + paired PAR replication
    for rname, dat in sorted(orig_runs.items()):
        cp, pr = dat["cp"], dat["pr"]
        d0_ids = sorted(q for q in qids if cp[q]["usage"]["retrieval_calls"] == 0)
        d0_set = set(d0_ids)
        alloc = allocations(cp, pr)
        seats = set(alloc["lexical"])
        s_rr = score_answers(pr, dat["rr"])
        s_rt = score_answers(pr, dat["rt_show"])
        s_d0_show = score_answers(pr, dat["d0_show"])
        s_d0_hide = score_answers(pr, dat["d0_hide"])

        eff_10 = paired_effects({
            "T_K_all": {q: s_rt[q]["f1"] if q in seats else 0.0 for q in qids},
            "T_R_all": {q: (s_rt[q]["f1"] - s_rr[q]["f1"]) if q in seats else 0.0 for q in qids},
            "T_K_zero": {q: s_rt[q]["f1"] if (q in seats and q in d0_set) else 0.0 for q in qids},
            "T_K_srch": {q: s_rt[q]["f1"] if (q in seats and q not in d0_set) else 0.0 for q in qids},
        }, ds_map)
        eff_rt = paired_effects({
            "Show_K": {q: s_d0_show[q]["f1"] if (q in d0_set and q in s_d0_show) else 0.0 for q in qids},
            "Hide_K": {q: s_d0_hide[q]["f1"] if (q in d0_set and q in s_d0_hide) else 0.0 for q in qids},
            "Show_Hide": {q: (s_d0_show[q]["f1"] - s_d0_hide[q]["f1"]) if (q in d0_set and q in s_d0_show and q in s_d0_hide) else 0.0 for q in qids},
        }, ds_map)

        show_ans = {q: (dat["d0_show"][q]["answer"] if (q in d0_set and q in dat["d0_show"]) else pr[q]["answer"]) for q in qids}
        hide_ans = {q: (dat["d0_hide"][q]["answer"] if (q in d0_set and q in dat["d0_hide"]) else pr[q]["answer"]) for q in qids}
        sf, sb = fb_counts(pr, show_ans, qids)
        hf, hb = fb_counts(pr, hide_ans, qids)
        seat_ans = {q: (dat["rt_show"][q]["answer"] if q in seats else pr[q]["answer"]) for q in qids}
        t10f, t10b = fb_counts(pr, seat_ans, qids)

        report["orig_runs"][rname] = {
            "macro_f1": macro_f1(pr),
            "zero_search_n": len(d0_ids),
            "zero_search_rate": len(d0_ids) / len(qids),
            "seats_zero": sum(1 for q in seats if q in d0_set),
            "seats_searched": sum(1 for q in seats if q not in d0_set),
            "budget10_effects": eff_10,
            "budget10_fb": {"fix": t10f, "break": t10b},
            "runtime_effects": eff_rt,
            "show_short_fb": {"fix": sf, "break": sb, "brk_per_1k_q": 1000 * sb / len(qids), "brk_per_1k_stops": 1000 * sb / max(1, len(d0_ids))},
            "hide_short_fb": {"fix": hf, "break": hb, "brk_per_1k_q": 1000 * hb / len(qids), "brk_per_1k_stops": 1000 * hb / max(1, len(d0_ids))},
            "mean_ret_q": fmean(cp[q]["usage"]["retrieval_calls"] for q in qids),
        }

    for rname, dat in sorted(always_runs.items()):
        cp, pr = dat["cp"], dat["pr"]
        d0_n = sum(1 for q in qids if cp[q]["usage"]["retrieval_calls"] == 0)
        report["always_runs"][rname] = {
            "macro_f1": macro_f1(pr),
            "zero_search_n": d0_n,
            "zero_search_rate": d0_n / len(qids),
            "mean_ret_q": fmean(cp[q]["usage"]["retrieval_calls"] for q in qids),
        }

    # Matched-index pairs (run0 vs run0, run1 vs run1, run2 vs run2) AND all 9 cross-run pairs
    for oname, odat in sorted(orig_runs.items()):
        ocp, opr = odat["cp"], odat["pr"]
        d0_ids = [q for q in qids if ocp[q]["usage"]["retrieval_calls"] == 0]
        srch_ids = [q for q in qids if ocp[q]["usage"]["retrieval_calls"] > 0]
        d0_set = set(d0_ids)
        for aname, adat in sorted(always_runs.items()):
            apr = adat["pr"]
            delta = {q: float(apr[q]["f1"]) - float(opr[q]["f1"]) for q in qids}
            eff = paired_effects({
                "all": delta,
                "orig_d0": {q: delta[q] if q in d0_set else 0.0 for q in qids},
                "orig_searched": {q: delta[q] if q not in d0_set else 0.0 for q in qids},
            }, ds_map)
            a_ans = {q: apr[q]["answer"] for q in qids}
            f_all, b_all = fb_counts(opr, a_ans, qids)
            f_d0, b_d0 = fb_counts(opr, a_ans, d0_ids)
            f_sr, b_sr = fb_counts(opr, a_ans, srch_ids)
            churn_sr = sum(1 for q in srch_ids if apr[q]["answer"].strip().lower() != opr[q]["answer"].strip().lower()) / len(srch_ids)
            entry = {
                "orig": oname, "always": aname,
                "orig_d0_n": len(d0_ids),
                "effects": eff,
                "fb_all": {"fix": f_all, "break": b_all, "brk_per_1k_q": 1000 * b_all / len(qids)},
                "fb_orig_d0": {"fix": f_d0, "break": b_d0, "brk_per_1k_q": 1000 * b_d0 / len(qids), "brk_per_1k_stops": 1000 * b_d0 / max(1, len(d0_ids))},
                "fb_orig_searched": {"fix": f_sr, "break": b_sr, "brk_per_1k_q": 1000 * b_sr / len(qids)},
                "searched_answer_change_rate": churn_sr,
            }
            report["cross_pairs"].append(entry)
            if oname == aname:
                report["matched_pairs"][oname] = entry

    # Within-arm E2E noise across Orig runs and Always runs
    orig_keys = sorted(orig_runs)
    always_keys = sorted(always_runs)
    report["within_orig_pairs"] = []
    for i in range(len(orig_keys)):
        for j in range(i + 1, len(orig_keys)):
            a, b = orig_keys[i], orig_keys[j]
            pa, pb = orig_runs[a]["pr"], orig_runs[b]["pr"]
            flips = sum(1 for q in qids if pa[q]["answer"].strip().lower() != pb[q]["answer"].strip().lower()) / len(qids)
            f_ab, b_ab = fb_counts(pa, {q: pb[q]["answer"] for q in qids}, qids)
            report["within_orig_pairs"].append({
                "pair": f"{a}_vs_{b}",
                "delta_f1": macro_f1(pb) - macro_f1(pa),
                "answer_flip_rate": flips,
                "fix": f_ab, "break": b_ab, "brk_per_1k": 1000 * b_ab / len(qids),
            })

    # Summary stats across 3 runs
    if len(report["matched_pairs"]) >= 2:
        mp = list(report["matched_pairs"].values())
        or_list = list(report["orig_runs"].values())
        report["summary_across_runs"] = {
            "n_runs": len(mp),
            "orig_f1_mean": fmean(x["macro_f1"] for x in or_list),
            "orig_f1_sd": stdev(x["macro_f1"] for x in or_list),
            "always_f1_mean": fmean(x["macro_f1"] for x in report["always_runs"].values()),
            "always_f1_sd": stdev(x["macro_f1"] for x in report["always_runs"].values()),
            "always_minus_orig_all_9pairs_mean": fmean(x["effects"]["all"]["estimate"] for x in report["cross_pairs"]),
            "always_minus_orig_all_9pairs_sd": stdev(x["effects"]["all"]["estimate"] for x in report["cross_pairs"]),
            "always_orig_d0_breaks_mean": fmean(x["fb_orig_d0"]["break"] for x in mp),
            "always_total_breaks_mean": fmean(x["fb_all"]["break"] for x in mp),
            "always_searched_churn_mean": fmean(x["searched_answer_change_rate"] for x in mp),
            "show_short_f1_gain_mean": fmean(x["runtime_effects"]["Show_K"]["estimate"] for x in or_list),
            "show_short_f1_gain_sd": stdev(x["runtime_effects"]["Show_K"]["estimate"] for x in or_list),
            "show_short_breaks_mean": fmean(x["show_short_fb"]["break"] for x in or_list),
            "hide_short_f1_gain_mean": fmean(x["runtime_effects"]["Hide_K"]["estimate"] for x in or_list),
            "hide_short_breaks_mean": fmean(x["hide_short_fb"]["break"] for x in or_list),
            "budget10_tk_mean": fmean(x["budget10_effects"]["T_K_all"]["estimate"] for x in or_list),
            "budget10_tk_sd": stdev(x["budget10_effects"]["T_K_all"]["estimate"] for x in or_list),
            "budget10_zero_tk_mean": fmean(x["budget10_effects"]["T_K_zero"]["estimate"] for x in or_list),
        }

    write_json(OUT_ROOT / "analysis.json", report)
    print(json.dumps({
        "orig_runs": {k: {kk: round(vv, 4) if isinstance(vv, float) else vv for kk, vv in v.items() if kk in ("macro_f1", "zero_search_n", "show_short_fb", "hide_short_fb", "budget10_fb")} for k, v in report["orig_runs"].items()},
        "always_runs": report["always_runs"],
        "matched_pairs_compact": {k: {"dF1_all": round(100*v["effects"]["all"]["estimate"], 2), "fb_all": v["fb_all"], "fb_d0": v["fb_orig_d0"], "fb_srch": v["fb_orig_searched"], "churn": round(100*v["searched_answer_change_rate"], 1)} for k, v in report["matched_pairs"].items()},
        "summary": report.get("summary_across_runs"),
    }, indent=2))
    return report


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-name", choices=["orig_run1", "orig_run2", "always_run1", "always_run2", "all"])
    ap.add_argument("--analyze", action="store_true")
    ap.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    ap.add_argument("--assets", type=Path, default=HERE / "assets")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--retriever-gpu", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.41)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--concurrent", type=int, default=24)
    args = ap.parse_args()
    if args.analyze:
        analyze_all()
        return
    if not args.run_name:
        ap.error("Specify --run-name or --analyze")
    if args.retriever_gpu == args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        args.retriever_device = "cuda:0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.gpu},{args.retriever_gpu}"
        args.retriever_device = "cuda:1"
    run_names = ["orig_run1", "orig_run2", "always_run1", "always_run2"] if args.run_name == "all" else [args.run_name]
    with tempfile.TemporaryDirectory(prefix="par-multirun-") as scratch:
        configure_offline_environment(Path(scratch))
        asyncio.run(execute_runs(args, run_names))
    analyze_all()


if __name__ == "__main__":
    main()
