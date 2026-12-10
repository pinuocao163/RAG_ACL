"""Cross-family and cross-scale replication of paired PAR on the locked 500-question New-validation subset.

Evaluates additional model families / scales (e.g., Mistral-7B-Instruct-v0.3, Qwen3-4B, InternLM3-8B-Instruct)
under the identical Search-R1 agent loop, identical E5 wiki-18 dense retrieval index, and identical paired
3-arm short review (Keep / Reread / Retrieve Show & Hide, query Q, 32-token cap, lexical guard).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import itertools
import json
import os
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_revision_controls import datasets
from analyze_par_revision_round2 import hop
from analyze_par_routing import write_json
from evaluate import configure_offline_environment, load_program, load_questions, summarize, write_outputs
from par_budget_study import (
    HERE, MAX_ANSWER_TOKENS, PROBE_K, budget_eligible, evidence_for, initial_budget,
    load_records, prompt_for, proposal_matched,
)
from rag_env import BudgetLimits, Passage, QuestionContext
from rag_env.scoring import exact_match
from run_par_action_validation import allocations, input_groups
from run_par_always_search_prompt import SEED_PROGRAM
from run_par_multirun_newval500 import SUB_QUESTIONS, fb_counts, prepare_locked_500
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, RecordedSeedContext, collect

OUT_ROOT = HERE / "eval_runs/par_acl2027/cross_family_500"


async def run_model(args) -> None:
    prepare_locked_500()
    out_dir = OUT_ROOT / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)

    from rag_env.llm import LLMService
    from rag_env.retriever import DenseRetriever, RetrievalService
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    llm = object.__new__(LLMService)
    model_dir = str(args.model.resolve())
    llm.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=args.trust_remote_code)
    llm.gpu_memory_utilization = args.gpu_util
    llm.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=model_dir, dtype="bfloat16", max_model_len=args.max_model_len, gpu_memory_utilization=args.gpu_util,
        tensor_parallel_size=1, enable_chunked_prefill=True, enable_prefix_caching=True,
        enforce_eager=False, max_num_seqs=args.max_seqs, max_num_batched_tokens=4096,
        seed=BASE_SEED, disable_log_stats=True, trust_remote_code=args.trust_remote_code,
    ))
    llm._ids = itertools.count()
    llm.failures = 0
    dense = DenseRetriever(args.assets, device=args.retriever_device, stream_index=True, score_chunk_rows=250_000)
    service = RetrievalService(dense)
    service.start()
    try:
        t0 = time.monotonic()
        limits = BudgetLimits()
        solve = load_program(SEED_PROGRAM)
        if not (out_dir / "predictions.jsonl").is_file():
            questions = load_questions(SUB_QUESTIONS)
            questions.sort(key=lambda row: hashlib.sha256(f"{BASE_SEED}/{row['qid']}".encode()).digest())
            inputs = {item["qid"]: {"qid": item["qid"], "question": item["question"]} for item in questions}

            async def first(item: dict) -> dict:
                ctx = RecordedSeedContext(
                    qid=item["qid"], question=item["question"], llm=llm, retrieval=service,
                    limits=limits, base_seed=BASE_SEED,
                )
                s0 = time.monotonic()
                answer = (await solve(ctx)).strip()[:MAX_ANSWER_CHARS]
                forced = not any(line.startswith("answer: ") for line in ctx.trace)
                return {
                    "qid": ctx.qid, "question": ctx.question, "answer": answer,
                    "forced": forced, "passages": ctx.passages, "usage": ctx.budget.usage.as_dict(),
                    "answer_token_scores": [], "mean_logprob": None,
                    "trace": ctx.trace, "error": None, "seconds": round(time.monotonic() - s0, 2),
                }

            cps = await collect(inputs, out_dir / "checkpoints.jsonl", f"{args.tag} First", args.concurrent, first)
            records = [cps[item["qid"]] for item in questions]
            metrics, correct, message = summarize(questions, records, {"questions": time.monotonic() - t0})
            write_outputs(out_dir, questions, records, metrics, correct, message)
            (out_dir / "metrics.json").replace(out_dir / "seed_metrics.json")
            write_json(out_dir / "seed_session.json", {"tag": args.tag, "model": model_dir, "seconds": round(time.monotonic() - t0, 2)})

        # Paired 3-arm short review on all review targets + all zero-search stops
        cp = load_records(out_dir / "checkpoints.jsonl")
        pr = load_records(out_dir / "predictions.jsonl")
        alloc = allocations(cp, pr)
        d0 = {q for q, r in cp.items() if r["usage"]["retrieval_calls"] == 0 and budget_eligible(r)}
        targets = sorted(set(alloc["reviewed"]) | d0)
        write_json(out_dir / "allocations.json", {**alloc, "zero_search_eligible": sorted(d0), "targets": targets})
        target_map = {q: cp[q] for q in targets}

        async def probe_q(record: dict) -> dict:
            ctx = QuestionContext(
                qid=record["qid"], question=record["question"], llm=llm, retrieval=service,
                limits=limits, base_seed=BASE_SEED,
            )
            ctx.budget = initial_budget(record)
            passages = await ctx.retrieve(record["question"].strip(), k=PROBE_K)
            seen = {p["pid"] for p in record["passages"]}
            new_ps = [p for p in passages if p.pid not in seen]
            return {"passages": [asdict(p) for p in passages], "new_passages": [asdict(p) for p in new_ps]}

        probes = await collect(target_map, out_dir / "probes_q.jsonl", f"{args.tag} Probes(Q)", args.concurrent, probe_q)

        for name, use_new, show_first in (
            ("reread_show", False, True),
            ("retrieve_q_show", True, True),
            ("retrieve_q_hide", True, False),
        ):
            async def eval_one(record: dict, _use_new=use_new, _show=show_first) -> dict:
                q = record["qid"]
                new_ps = (
                    [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                     for p in probes[q]["passages"]]
                    if _use_new else []
                )
                ev = evidence_for(record, new_ps)
                prompt = prompt_for(llm.tokenizer, record, ev, show_first=_show)
                ctx = QuestionContext(
                    qid=q, question=record["question"], llm=llm, retrieval=service,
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
            await collect(target_map, out_dir / f"{name}.jsonl", f"{args.tag} {name}", args.concurrent, eval_one)
    finally:
        await service.close()
        llm.shutdown()


def analyze_tag(tag: str) -> dict:
    out_dir = OUT_ROOT / tag
    cp = load_records(out_dir / "checkpoints.jsonl")
    pr = load_records(out_dir / "predictions.jsonl")
    rr = load_records(out_dir / "reread_show.jsonl")
    rt_s = load_records(out_dir / "retrieve_q_show.jsonl")
    rt_h = load_records(out_dir / "retrieve_q_hide.jsonl")
    qids = sorted(pr)
    ds_map = datasets(pr, qids)

    by_ds_f1, by_ds_em = defaultdict(list), defaultdict(list)
    for q in qids:
        by_ds_f1[pr[q]["dataset"]].append(float(pr[q]["f1"]))
        by_ds_em[pr[q]["dataset"]].append(float(pr[q]["em"]))
    base_f1 = fmean(fmean(v) for v in by_ds_f1.values())
    base_em = fmean(fmean(v) for v in by_ds_em.values())

    d0_all = sorted(q for q in qids if cp[q]["usage"]["retrieval_calls"] == 0)
    d0_set = set(d0_all)
    single_ids = [q for q in qids if hop(pr[q]["dataset"]) == "single"]
    multi_ids = [q for q in qids if hop(pr[q]["dataset"]) == "multi"]

    alloc = allocations(cp, pr)
    seats = set(alloc["lexical"])
    groups = input_groups(cp)
    s_rr = score_answers(pr, rr)
    s_rs = score_answers(pr, rt_s)
    s_rh = score_answers(pr, rt_h)

    eff10 = paired_effects({
        "R_K_all": {q: s_rr[q]["f1"] if q in seats else 0.0 for q in qids},
        "T_K_all": {q: s_rs[q]["f1"] if q in seats else 0.0 for q in qids},
        "T_R_all": {q: (s_rs[q]["f1"] - s_rr[q]["f1"]) if q in seats else 0.0 for q in qids},
        "T_K_zero": {q: s_rs[q]["f1"] if (q in seats and q in d0_set) else 0.0 for q in qids},
        "T_K_srch": {q: s_rs[q]["f1"] if (q in seats and q not in d0_set) else 0.0 for q in qids},
    }, ds_map)

    cond = {}
    for gname in ("zero_unmatched", "searched_unmatched"):
        sub = sorted(q for q, g in groups.items() if g == gname)
        if sub:
            ef = paired_effects({
                "R_K": {q: s_rr[q]["f1"] for q in sub},
                "T_K": {q: s_rs[q]["f1"] for q in sub},
                "T_R": {q: s_rs[q]["f1"] - s_rr[q]["f1"] for q in sub},
            }, datasets(pr, sub))
            rf, rb = fb_counts(pr, {q: rr[q]["answer"] for q in sub}, sub)
            tf, tb = fb_counts(pr, {q: rt_s[q]["answer"] for q in sub}, sub)
            cond[gname] = {"n": len(sub), "effects": ef, "r_fb": [rf, rb], "t_fb": [tf, tb]}

    d0_elig = [q for q in d0_all if q in rt_s and q in rt_h]
    d0_es = set(d0_elig)
    eff_rt = paired_effects({
        "Show_K": {q: s_rs[q]["f1"] if q in d0_es else 0.0 for q in qids},
        "Hide_K": {q: s_rh[q]["f1"] if q in d0_es else 0.0 for q in qids},
        "Show_Hide": {q: (s_rs[q]["f1"] - s_rh[q]["f1"]) if q in d0_es else 0.0 for q in qids},
    }, ds_map)
    show_ans = {q: (rt_s[q]["answer"] if q in d0_es else pr[q]["answer"]) for q in qids}
    hide_ans = {q: (rt_h[q]["answer"] if q in d0_es else pr[q]["answer"]) for q in qids}
    sf, sb = fb_counts(pr, show_ans, qids)
    hf, hb = fb_counts(pr, hide_ans, qids)
    seat_ans = {q: (rt_s[q]["answer"] if q in seats else pr[q]["answer"]) for q in qids}
    t10f, t10b = fb_counts(pr, seat_ans, qids)

    res = {
        "tag": tag, "n": len(qids),
        "base_f1": base_f1, "base_em": base_em,
        "zero_search_n": len(d0_all), "zero_search_rate": len(d0_all) / len(qids),
        "zero_search_single_rate": sum(1 for q in single_ids if q in d0_set) / len(single_ids),
        "zero_search_multi_rate": sum(1 for q in multi_ids if q in d0_set) / len(multi_ids),
        "seats_total": len(seats),
        "seats_zero": sum(1 for q in seats if q in d0_set),
        "seats_searched": sum(1 for q in seats if q not in d0_set),
        "budget10_effects": eff10,
        "budget10_fb": {"fix": t10f, "break": t10b},
        "conditional": cond,
        "runtime_d0_n": len(d0_elig),
        "runtime_effects": eff_rt,
        "show_short_fb": {"fix": sf, "break": sb, "brk_per_1k": 1000 * sb / len(qids), "tok_stop": fmean(rt_s[q]["generated_tokens"] for q in d0_elig) if d0_elig else 0.0},
        "hide_short_fb": {"fix": hf, "break": hb, "brk_per_1k": 1000 * hb / len(qids), "tok_stop": fmean(rt_h[q]["generated_tokens"] for q in d0_elig) if d0_elig else 0.0},
    }
    write_json(out_dir / "analysis.json", res)
    print(f"=== {tag} ===")
    print(f"  Base F1/EM={100*base_f1:.2f}/{100*base_em:.2f}, d0={len(d0_all)}/{len(qids)} ({100*len(d0_all)/len(qids):.1f}%; single={100*res['zero_search_single_rate']:.1f}%, multi={100*res['zero_search_multi_rate']:.1f}%)")
    for k in ("R_K_all", "T_K_all", "T_R_all", "T_K_zero", "T_K_srch"):
        e = eff10[k]
        print(f"  10% {k:10s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]")
    print(f"  10% T F/B={t10f}/{t10b}, seats zero/srch={res['seats_zero']}/{res['seats_searched']}")
    for k in ("Show_K", "Hide_K", "Show_Hide"):
        e = eff_rt[k]
        print(f"  d0 {k:10s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]")
    print(f"  d0 Show F/B={sf}/{sb} ({res['show_short_fb']['brk_per_1k']:.1f}/1k)  Hide F/B={hf}/{hb} ({res['hide_short_fb']['brk_per_1k']:.1f}/1k)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    ap.add_argument("--model", type=Path)
    ap.add_argument("--assets", type=Path, default=HERE / "assets")
    ap.add_argument("--gpu", type=int, default=0)
    ap.add_argument("--retriever-gpu", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.39)
    ap.add_argument("--max-model-len", type=int, default=12288)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--concurrent", type=int, default=24)
    ap.add_argument("--trust-remote-code", action="store_true")
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        analyze_tag(args.tag)
        return
    if not args.model:
        ap.error("--model required unless --analyze-only")
    if args.retriever_gpu == args.gpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
        args.retriever_device = "cuda:0"
    else:
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{args.gpu},{args.retriever_gpu}"
        args.retriever_device = "cuda:1"
    with tempfile.TemporaryDirectory(prefix=f"par-{args.tag}-") as scratch:
        configure_offline_environment(Path(scratch))
        asyncio.run(run_model(args))
    analyze_tag(args.tag)


if __name__ == "__main__":
    main()
