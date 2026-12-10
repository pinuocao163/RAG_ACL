"""Repeated fresh end-to-end Search-R1 + locked 10% budget review runs (R=3 independent trajectories, N=500)."""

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
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import mean

from analyze_par_layer_b import (
    PRE_15_NO_NLI,
    _post_lex_cols,
    fit_ridge_post,
    post_retrieval_feature_map,
    predict_ridge_post,
    select_two_stage,
    tie_hash,
)
from analyze_par_matched_budgets import MODEL_DIRS
from analyze_par_routing import write_json
from analyze_par_submission import QUESTION_QUERY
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

THINKING_CAP = 2048
RUN_SPECS = (
    ("run0", 2027),
    ("run1", 2028),
    ("run2", 2029),
)


def fit_locked_models(native_dir: Path, runs_dir: Path):
    """Fit frozen 0-NLI Pre-15 and Post-Lex (15+6=21) Ridge models strictly on Original-3,125 Qwen3-8B short reviews."""
    q_folder = MODEL_DIRS["qwen"]
    o_cp = load_records(native_dir / q_folder / "checkpoints.jsonl")
    o_pred = load_records(native_dir / q_folder / "predictions.jsonl")
    o_q = load_records(runs_dir / "query_only" / q_folder / "question_only.jsonl")
    o_hnli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / q_folder / "nli_scores.jsonl").items()}
    o_nnli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/original_Qwen3-8B.jsonl")
    o_elig = sorted(q for q, r in o_cp.items() if budget_eligible(r))
    o_feats = post_retrieval_feature_map(o_cp, o_q, o_nnli, QUESTION_QUERY, o_hnli, o_elig)
    o_gains = {q: token_f1(o_q[q]["answer"], o_pred[q]["golden_answers"]) - o_pred[q]["f1"] for q in o_elig}
    m_pre15 = fit_ridge_post(o_feats, o_gains, list(PRE_15_NO_NLI))
    m_postlex = fit_ridge_post(o_feats, o_gains, list(PRE_15_NO_NLI) + _post_lex_cols())
    return m_pre15, m_postlex


async def run_one_fresh_e2e(args, llm, retrieval, m_pre15, m_postlex) -> None:
    limits = BudgetLimits()
    run_dir = args.output / args.run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    questions = load_questions(args.questions)
    # Distinct deterministic question batch permutation per independent run to trigger realistic vLLM batching variance
    questions.sort(key=lambda row: hashlib.sha256(f"e2e-perm-{args.perm_seed}/{row['qid']}".encode()).digest())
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

    # 1. Fresh natural Search-R1 first-answer trajectories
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

    t_seed0 = time.monotonic()
    checkpoints = await collect(inputs, run_dir / "checkpoints.jsonl", f"{args.run_id} First answers", args.concurrent, first)
    seed_elapsed = time.monotonic() - t_seed0
    records = [checkpoints[item["qid"]] for item in questions]
    metrics, correct, message = summarize(questions, records, {"questions": seed_elapsed})
    write_outputs(run_dir, questions, records, metrics, correct, message)
    if (run_dir / "metrics.json").exists():
        (run_dir / "metrics.json").replace(run_dir / "seed_metrics.json")

    elig = sorted(q for q, r in checkpoints.items() if budget_eligible(r))
    ds_map: dict[str, list[str]] = defaultdict(list)
    for item in questions:
        ds_map[item["dataset"]].append(item["qid"])
    ds_map = dict(sorted(ds_map.items()))
    forced = {q: checkpoints[q]["forced"] for q in elig}
    elig_set = set(elig)

    # Pre-retrieval rankings (zero retrieval required)
    ord_lex = {q: (int(not evidence_for(checkpoints[q]).grounded(checkpoints[q]["answer"])), tie_hash("e2e_lex", q)) for q in elig}
    ord_d0 = {q: (1 if checkpoints[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("e2e_d0", q)) for q in elig}
    dummy_probes = {q: {"passages": []} for q in elig}
    dummy_nli = {q: {"history": [], QUESTION_QUERY: []} for q in elig}
    dummy_hnli = {q: 0.0 for q in elig}
    pre_feats = post_retrieval_feature_map(checkpoints, dummy_probes, dummy_nli, QUESTION_QUERY, dummy_hnli, elig)
    ord_pre15 = {q: (predict_ridge_post(pre_feats[q], m_pre15), tie_hash("e2e_p15", q)) for q in elig}

    # Exact locked 10% selections for pre-retrieval gates & Stage-1 p=30% pool
    _, sel_prelex_10 = select_two_stage(ord_lex, ord_lex, ds_map, forced, elig_set, 10, 10)
    _, sel_d0_10 = select_two_stage(ord_d0, ord_d0, ds_map, forced, elig_set, 10, 10)
    _, sel_pre15_10 = select_two_stage(ord_pre15, ord_pre15, ds_map, forced, elig_set, 10, 10)
    pool_30, _ = select_two_stage(ord_lex, ord_lex, ds_map, forced, elig_set, 30, 10)
    p30_list = sorted(pool_30)

    # 2. Timed per-policy E5-base-v2 retrieval (separate unshared batches for exact review-stage wall-clock!)
    async def fetch_k(qids_list: list[str], k: int, label: str, out_file: Path) -> tuple[dict, float]:
        t0 = time.monotonic()
        subset = {q: checkpoints[q] for q in qids_list}

        async def _r(rec: dict) -> dict:
            ctx = make_context(rec)
            ctx.budget = initial_budget(rec)
            ps = await ctx.retrieve(rec["question"].strip(), k=k)
            return {"passages": [asdict(p) for p in ps]}

        res = await collect(subset, out_file, f"{args.run_id} {label}", args.concurrent, _r)
        return res, time.monotonic() - t0

    probes_prelex, t_ret_prelex = await fetch_k(sorted(sel_prelex_10), PROBE_K, "E5 pre_lex k=3", run_dir / "probes_pre_lex_k3.jsonl")
    probes_d0, t_ret_d0 = await fetch_k(sorted(sel_d0_10), PROBE_K, "E5 depth0 k=3", run_dir / "probes_depth0_k3.jsonl")
    probes_k9, t_ret_k9_10 = await fetch_k(sorted(sel_pre15_10), 9, "E5 pre15 k=9", run_dir / "probes_pre15_top9.jsonl")
    probes_pool30, t_ret_pool30 = await fetch_k(p30_list, PROBE_K, "E5 pool30 k=3", run_dir / "probes_pool30_k3.jsonl")

    # 3. Post-retrieval scoring (0-NLI) inside locked Stage-1 p=30% pool (timed)
    t_feat0 = time.monotonic()
    post_feats_30 = post_retrieval_feature_map(checkpoints, probes_pool30, dummy_nli, QUESTION_QUERY, dummy_hnli, p30_list)
    ord_qcov = {q: (post_feats_30[q]["q_cov_gain"] if q in post_feats_30 else -1e9, tie_hash("e2e_qcov", q)) for q in elig}
    ord_postlex = {q: (predict_ridge_post(post_feats_30[q], m_postlex) if q in post_feats_30 else -1e9, tie_hash("e2e_pl", q)) for q in elig}
    _, sel_qcov_10 = select_two_stage(ord_lex, ord_qcov, ds_map, forced, elig_set, 30, 10)
    _, sel_postlex_10 = select_two_stage(ord_lex, ord_postlex, ds_map, forced, elig_set, 30, 10)
    t_feat_elapsed = time.monotonic() - t_feat0

    selections = {
        "pre_lex_k3": sorted(sel_prelex_10),
        "depth0_k3": sorted(sel_d0_10),
        "pre15_top9": sorted(sel_pre15_10),
        "qcov_p30_k3": sorted(sel_qcov_10),
        "postlex_p30_k3": sorted(sel_postlex_10),
        "stage1_pool_30": p30_list,
    }
    write_json(run_dir / "selections.json", selections)

    # 4. Timed Qwen3-8B Thinking (2,048) review decoding per policy (separate batches for true policy wall-clock!)
    think_end_id = llm.tokenizer.encode("</think>", add_special_tokens=False)[0]

    async def eval_policy_reviews(pname: str, sel_qids: list[str], probe_store: dict) -> tuple[dict, float]:
        out_file = run_dir / f"reviews_{pname}.jsonl"
        subset = {q: checkpoints[q] for q in sel_qids}
        t0 = time.monotonic()

        async def _rev(rec: dict) -> dict:
            qid = rec["qid"]
            seen = {p["pid"] for p in rec["passages"]}
            new_ps = [
                Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                for p in probe_store[qid]["passages"]
                if p["pid"] not in seen
            ]
            ev = evidence_for(rec, new_ps)
            short_p = prompt_for(llm.tokenizer, rec, ev, show_first=True)
            if not short_p.endswith(SHORT_SUFFIX):
                raise ValueError("Unexpected Qwen3 template")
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
            matched = bool(proposal) and proposal_matched(proposal, ev)
            answer = proposal if matched else rec["answer"]
            gold = q_map[qid]["golden_answers"]
            return {
                "qid": qid,
                "policy": pname,
                "proposal": proposal,
                "proposal_matched": matched,
                "answer": answer,
                "closed": closed,
                "thought_tokens": thought_tokens,
                "prompt_tokens": o.prompt_tokens,
                "generated_tokens": o.generated_tokens,
                "new_passages": len(new_ps),
                "f1": float(token_f1(answer, gold)),
                "em": int(exact_match(answer, gold)),
            }

        res = await collect(subset, out_file, f"{args.run_id} Think {pname}", min(args.concurrent, 64), _rev)
        return res, time.monotonic() - t0

    policy_timings = {
        "layout": getattr(args, "_layout", "single_gpu"),
        "seed_seconds": seed_elapsed,
        "ret_pre_lex_k3_seconds": t_ret_prelex,
        "ret_depth0_k3_seconds": t_ret_d0,
        "ret_pre15_top9_seconds": t_ret_k9_10,
        "ret_pool30_k3_seconds": t_ret_pool30,
        "feature_scoring_seconds": t_feat_elapsed,
    }
    for pname, sel_qids, pstore in (
        ("pre_lex_k3", selections["pre_lex_k3"], probes_prelex),
        ("depth0_k3", selections["depth0_k3"], probes_d0),
        ("pre15_top9", selections["pre15_top9"], probes_k9),
        ("qcov_p30_k3", selections["qcov_p30_k3"], probes_pool30),
        ("postlex_p30_k3", selections["postlex_p30_k3"], probes_pool30),
    ):
        _, dt = await eval_policy_reviews(pname, sel_qids, pstore)
        policy_timings[f"llm_{pname}_seconds"] = dt
    write_json(run_dir / "timings.json", policy_timings)
    print(f"Completed fresh E2E {args.run_id}: timings={policy_timings}", flush=True)


async def with_flexible_services(args, evaluate) -> None:
    """Use standard single-GPU placement when available; else fall back cleanly to PP=2 eager + host-streamed E5."""
    from rag_env.llm import LLMService
    from rag_env.placement import GIB, check_devices, plan, visible_gpus
    from rag_env.retriever import DenseRetriever, RetrievalService, index_layout

    rows, row_bytes = index_layout(args.assets)
    deadline = time.time() + 7200
    polls = 0
    while True:
        gpus = visible_gpus()
        if len(gpus) < 2:
            raise RuntimeError(f"needs 2 visible GPUs, found {len(gpus)}")
        placement = plan(gpus, rows, row_bytes)
        if placement is not None:
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = f"{placement.llm_gpu.index},{placement.retriever_gpu.index}"
            print(placement.describe(), flush=True)
            check_devices(placement)
            args._layout = "single_gpu"
            dense = DenseRetriever(args.assets, device="cuda:1", spill_device="cuda:0",
                                   spill_rows=placement.spill_rows, stream_index=placement.stream_index)
            safe_u = min(0.75, placement.llm_gpu_memory_utilization)
            llm_svc = LLMService(args.model.parent, seed=BASE_SEED, gpu_memory_utilization=safe_u)
            break
        top2 = sorted(gpus, key=lambda g: g.free, reverse=True)[:2]
        if top2[0].free >= int(22.0 * GIB) and (top2[1].free >= int(3.8 * GIB) or top2[0].free >= int(25.0 * GIB)):
            colocate = top2[1].free < int(3.8 * GIB)
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = str(top2[0].index) if colocate else f"{top2[0].index},{top2[1].index}"
            ret_dev = "cuda:0" if colocate else "cuda:1"
            reserve = int(5.5 * GIB) if colocate else int(3.0 * GIB)
            safe_util = round(min(0.41, (top2[0].free - reserve) / top2[0].total), 3)
            print(
                f"[e2e] Single GPU LLM on GPU {top2[0].index} ({top2[0].free / GIB:.1f} GiB, util={safe_util}) + "
                f"streamed E5 on {ret_dev} (GPU {top2[0].index if colocate else top2[1].index})",
                flush=True,
            )
            args._layout = "single_gpu_stream"
            args.concurrent = min(args.concurrent, 48)
            dense = DenseRetriever(args.assets, device=ret_dev, stream_index=True)
            from transformers import AutoTokenizer
            from vllm import AsyncEngineArgs, AsyncLLMEngine

            llm_svc = object.__new__(LLMService)
            model_dir = str(args.model.resolve())
            llm_svc.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            llm_svc.gpu_memory_utilization = safe_util
            llm_svc.engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(
                    model=model_dir,
                    dtype="bfloat16",
                    max_model_len=12288,
                    gpu_memory_utilization=safe_util,
                    tensor_parallel_size=1,
                    pipeline_parallel_size=1,
                    enable_chunked_prefill=True,
                    enable_prefix_caching=True,
                    enforce_eager=False,
                    max_num_seqs=48,
                    max_num_batched_tokens=4096,
                    seed=BASE_SEED,
                    disable_log_stats=True,
                )
            )
            llm_svc._ids = itertools.count()
            llm_svc.failures = 0
            break
        if top2[0].free >= int(14.5 * GIB) and top2[1].free >= int(10.5 * GIB):
            os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
            os.environ["CUDA_VISIBLE_DEVICES"] = f"{top2[0].index},{top2[1].index}"
            avail_llm = min(top2[0].free - int(3.2 * GIB), top2[1].free) - int(1.2 * GIB)
            safe_util = round(min(0.205, max(0.185, avail_llm / top2[0].total)), 3)
            print(
                f"[e2e] PP=2 eager + streamed E5 on GPUs {top2[0].index},{top2[1].index} "
                f"({top2[0].free / GIB:.1f}/{top2[1].free / GIB:.1f} GiB free), util={safe_util}",
                flush=True,
            )
            args._layout = "pp2_eager_stream"
            args.concurrent = min(args.concurrent, 24)
            dense = DenseRetriever(args.assets, device="cuda:0", stream_index=True)
            from transformers import AutoTokenizer
            from vllm import AsyncEngineArgs, AsyncLLMEngine

            llm_svc = object.__new__(LLMService)
            model_dir = str(args.model.resolve())
            llm_svc.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            llm_svc.gpu_memory_utilization = safe_util
            llm_svc.engine = AsyncLLMEngine.from_engine_args(
                AsyncEngineArgs(
                    model=model_dir,
                    dtype="bfloat16",
                    max_model_len=12288,
                    gpu_memory_utilization=safe_util,
                    tensor_parallel_size=1,
                    pipeline_parallel_size=2,
                    enable_chunked_prefill=True,
                    enable_prefix_caching=True,
                    enforce_eager=True,
                    max_num_seqs=24,
                    max_num_batched_tokens=2048,
                    seed=BASE_SEED,
                    disable_log_stats=True,
                )
            )
            llm_svc._ids = itertools.count()
            llm_svc.failures = 0
            break
        free_s = ", ".join(f"GPU {g.index}: {g.free / GIB:.1f}" for g in gpus)
        if time.time() > deadline:
            raise RuntimeError(f"GPUs stayed too busy for 120 min ({free_s})")
        if polls % 10 == 0:
            print(f"[e2e] GPUs busy (free GiB {free_s}); waiting", flush=True)
        polls += 1
        time.sleep(30)

    service = RetrievalService(dense)
    service.start()
    try:
        await evaluate(args, llm_svc, service)
    finally:
        await service.close()
        llm_svc.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("questions", type=Path)
    parser.add_argument("output", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_run = sub.add_parser("run")
    p_run.add_argument("run_id", choices=("run0", "run1", "run2"))
    p_run.add_argument("perm_seed", type=int)
    p_run.add_argument("model", type=Path)
    p_run.add_argument("--assets", type=Path, default=HERE / "assets")
    p_run.add_argument("--concurrent", type=int, default=64)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prepare":
        questions = load_questions(args.questions)
        report = {
            "cohort": "500-question stratified Confirmation sample (reused from 14B protocol; disjoint from Original-3,125 training set)",
            "questions": len(questions),
            "question_ids": sorted(q["qid"] for q in questions),
            "runs": [{"run_id": rid, "perm_seed": ps} for rid, ps in RUN_SPECS],
            "policies": ["pre_lex_k3", "depth0_k3", "pre15_top9", "qcov_p30_k3", "postlex_p30_k3"],
            "review_rate_pct": 10,
            "stage1_pool_pct": 30,
            "thinking_cap": THINKING_CAP,
            "seed": BASE_SEED,
        }
        write_json(args.output / "protocol.json", report)
        print(f"Prepared repeated fresh E2E protocol: {len(questions)} questions x {len(RUN_SPECS)} independent runs.", flush=True)
        return

    m_pre15, m_postlex = fit_locked_models(args.native, args.runs)
    from rag_env import llm
    llm.LLM_SUBDIR = str(args.model.resolve())

    async def _entry(run_args, llm_svc, ret_svc) -> None:
        await run_one_fresh_e2e(run_args, llm_svc, ret_svc, m_pre15, m_postlex)

    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with tempfile.TemporaryDirectory(prefix=f"par-g1-{args.run_id}-") as scratch:
            configure_offline_environment(Path(scratch))
            asyncio.run(with_flexible_services(args, _entry))


if __name__ == "__main__":
    main()
