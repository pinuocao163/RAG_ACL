"""Compare original-question retrieval (Q) against evidence-conditioned follow-up query rewriting on prior-search unmatched states."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import itertools
import json
import os
import re
import tempfile
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

from analyze_par_budget_interventions import paired_effects, read, score_answers
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import (
    HERE, MAX_ANSWER_TOKENS, PROBE_K, evidence_for, initial_budget, load_records, prompt_for, proposal_matched,
)
from prepare_par_confirmation import fingerprint
from rag_env import BudgetLimits, Passage, QuestionContext
from rag_env.scoring import normalize_answer
from run_par_action_validation import PRIMARY, input_groups, locked_json
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect

MAX_QUERY_TOKENS = 32
REWRITE_INSTRUCTION = (
    "You have already searched Wikipedia for the question below and received the evidence passages. "
    "Identify what missing fact, bridge entity, or unresolved sub-question is still needed to answer the question, "
    "and write one concise Wikipedia search query (at most 12 words) to retrieve that missing information. "
    "Do not repeat a query that cannot add new facts. Output only the search query inside <search> and </search>."
)


def rewrite_prompt_for(tokenizer, record, evidence) -> str:
    blocks = []
    for idx, p in enumerate(evidence.passages.values(), 1):
        title = f"{p.title}: " if p.title else ""
        blocks.append(f"[{idx}] {title}{p.text}")
    info = "\n".join(blocks)
    user = (
        f"{REWRITE_INSTRUCTION}\n\n"
        f"Question: {record['question']}\n\n"
        f"<information>\n{info}\n</information>"
    )
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return prefix + "<search>"


def clean_query(raw: str, fallback: str) -> tuple[str, bool]:
    text = raw.split("</search>", 1)[0]
    text = re.sub(r"</?search>", " ", text, flags=re.I)
    text = re.sub(r"\s+", " ", text).strip().strip('"').strip("'")
    if not text or len(text) < 2:
        return fallback, True
    return text[:200], False


def build_llm(model_path: Path, concurrent: int):
    from rag_env.llm import LLMService
    from rag_env.placement import GIB, visible_gpus
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    devices = sorted(visible_gpus(), key=lambda g: g.free, reverse=True)
    if len(devices) >= 2 and devices[0].free >= 11.5 * GIB and devices[1].free >= 11.5 * GIB:
        chosen = devices[:2]
        tp, util = 2, 0.202
    elif devices and devices[0].free >= 18.0 * GIB:
        chosen = devices[:1]
        # Reserve conservatively (~17.1 GiB on 48 GiB GPU = 0.356), leaving >=1.5 GiB headroom
        util = min(0.36, max(0.34, (devices[0].free / GIB - 1.5) / (devices[0].total / GIB)))
        tp = 1
    else:
        raise RuntimeError(f"Insufficient GPU memory for BF16 Qwen3-8B: {[(g.index, round(g.free/GIB, 1)) for g in devices]}")

    os.environ.update(
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES=",".join(str(g.index) for g in chosen),
        VLLM_USE_V1="1",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
    )
    resolved = str(model_path.resolve())
    service = object.__new__(LLMService)
    service.tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    max_len = 12288 if tp == 2 else 8192
    service.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=resolved, dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=util,
        tensor_parallel_size=tp, disable_custom_all_reduce=True, enforce_eager=True,
        max_num_seqs=min(concurrent, 16 if tp == 1 else 24), max_num_batched_tokens=2048,
        enable_chunked_prefill=True, enable_prefix_caching=True, seed=BASE_SEED, disable_log_stats=True,
    ))
    service._ids = itertools.count()
    service.failures = 0
    return service, f"tp{tp}_util{util:.3f}_gpu{','.join(str(g.index) for g in chosen)}"


def load_cohorts(runs: Path):
    cohorts = {}
    for key, dirname in (("new_qwen", "action_validation"), ("ppo_search_r1", "search_r1_independent")):
        src = runs / dirname
        states = load_records(src / "checkpoints.jsonl")
        preds = load_records(src / "predictions.jsonl")
        reread = load_records(src / "reread.jsonl")
        retrieve = load_records(src / "retrieve.jsonl")
        groups = input_groups(states)
        ids = sorted(q for q, g in groups.items() if g == PRIMARY)
        cohorts[key] = {
            "dirname": dirname, "ids": ids,
            "states": {q: states[q] for q in ids},
            "predictions": {q: preds[q] for q in ids},
            "reread": {q: reread[q] for q in ids},
            "retrieve": {q: retrieve[q] for q in ids},
            "checkpoints_sha256": fingerprint(src / "checkpoints.jsonl"),
        }
    return cohorts


async def phase_rewrite(args, cohorts):
    llm, layout = build_llm(args.model, args.concurrent)
    t0 = time.monotonic()
    try:
        items = {}
        for ckey, data in cohorts.items():
            for q in data["ids"]:
                rec = data["states"][q]
                ev = evidence_for(rec)
                prompt = rewrite_prompt_for(llm.tokenizer, rec, ev)
                items[f"{ckey}::{q}"] = (ckey, q, rec, prompt)

        async def gen_query(spec):
            ckey, q, rec, prompt = spec
            ctx = QuestionContext(qid=q, question=rec["question"], llm=llm, retrieval=None,
                                  limits=BudgetLimits(), base_seed=BASE_SEED)
            ctx.budget = initial_budget(rec)
            out, = await ctx.generate(prompt=prompt, max_tokens=MAX_QUERY_TOKENS, stop=["</search>"])
            query, used_fallback = clean_query(out.text, rec["question"])
            return {
                "cohort": ckey, "orig_qid": q, "raw_query": out.text.strip(), "query": query,
                "used_fallback": used_fallback,
                "same_as_question": normalize_answer(query) == normalize_answer(rec["question"]),
                "rewrite_prompt_tokens": out.prompt_tokens, "rewrite_generated_tokens": out.generated_tokens,
                "finish_reason": out.finish_reason,
            }

        await collect(items, args.output / "rewrites.jsonl", "Evidence-conditioned query rewrites", min(args.concurrent, 16), gen_query)
        write_json(args.output / "rewrite_session.json", {"layout": layout, "seconds": time.monotonic() - t0, "n": len(items)})
    finally:
        llm.shutdown()


async def phase_retrieve(args, cohorts):
    from rag_env.placement import GIB, visible_gpus
    from rag_env.retriever import DenseRetriever, RetrievalService

    devices = sorted(visible_gpus(), key=lambda g: g.free, reverse=True)
    if not devices or devices[0].free < 5 * GIB:
        raise RuntimeError(f"Insufficient GPU memory for DenseRetriever: {[(g.index, round(g.free/GIB, 1)) for g in devices]}")
    os.environ.update(CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=str(devices[0].index))
    retriever = DenseRetriever(args.assets, device="cuda:0", stream_index=True, score_chunk_rows=250_000)
    service = RetrievalService(retriever)
    service.start()
    t0 = time.monotonic()
    try:
        rewrites = load_records(args.output / "rewrites.jsonl")

        async def fetch(row):
            q = row["orig_qid"]
            rec = cohorts[row["cohort"]]["states"][q]
            ctx = QuestionContext(qid=q, question=rec["question"], llm=None, retrieval=service,
                                  limits=BudgetLimits(), base_seed=BASE_SEED)
            ctx.budget = initial_budget(rec)
            docs = await ctx.retrieve(row["query"], k=PROBE_K)
            return {"cohort": row["cohort"], "orig_qid": q, "query": row["query"], "passages": [asdict(p) for p in docs]}

        await collect(rewrites, args.output / "probes.jsonl", "Rewritten-query E5 retrieval", 16, fetch)
        write_json(args.output / "retrieval_session.json", {"gpu": devices[0].index, "seconds": time.monotonic() - t0, "n": len(rewrites)})
    finally:
        await service.close()


async def phase_review(args, cohorts):
    llm, layout = build_llm(args.model, args.concurrent)
    t0 = time.monotonic()
    try:
        probes = load_records(args.output / "probes.jsonl")
        rewrites = load_records(args.output / "rewrites.jsonl")
        items = {}
        for k, prow in probes.items():
            ckey, q = prow["cohort"], prow["orig_qid"]
            rec = cohorts[ckey]["states"][q]
            docs = [Passage(**p) for p in prow["passages"]]
            ev = evidence_for(rec, docs)
            prompt = prompt_for(llm.tokenizer, rec, ev, show_first=True)
            pkey = hashlib.sha256(f"{q}\n{prompt}".encode()).hexdigest()
            items[k] = (ckey, q, rec, prow["passages"], ev, prompt, pkey, rewrites[k])

        async def decode(spec):
            ckey, q, rec, docs, ev, prompt, pkey, rw = spec
            ctx = QuestionContext(qid=q, question=rec["question"], llm=llm, retrieval=None,
                                  limits=BudgetLimits(), base_seed=BASE_SEED)
            ctx.budget = initial_budget(rec)
            out, = await ctx.generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
            proposal = out.text.strip()
            accepted = proposal_matched(proposal, ev)
            return {
                "cohort": ckey, "orig_qid": q, "query": rw["query"], "prompt_key": pkey,
                "passages": docs,
                "new_passages": len(ev.passages) - len(evidence_for(rec).passages),
                "proposal": proposal, "proposal_matched": accepted,
                "answer": (proposal if accepted else rec["answer"]).strip()[:MAX_ANSWER_CHARS],
                "finish_reason": out.finish_reason,
                "prompt_tokens": out.prompt_tokens, "generated_tokens": out.generated_tokens,
                "rewrite_prompt_tokens": rw["rewrite_prompt_tokens"],
                "rewrite_generated_tokens": rw["rewrite_generated_tokens"],
                "llm_calls": 2, "retrieval_calls": 1,
            }

        await collect(items, args.output / "reviews.jsonl", "Rewritten-query BF16 review", min(args.concurrent, 16), decode)
        write_json(args.output / "review_session.json", {"layout": layout, "seconds": time.monotonic() - t0, "n": len(items)})
    finally:
        llm.shutdown()


def analyze(runs: Path, output: Path):
    cohorts = load_cohorts(runs)
    rewrites = load_records(output / "rewrites.jsonl")
    reviews = load_records(output / "reviews.jsonl")
    report = {"cohorts": {}}
    for ckey, data in cohorts.items():
        ids = data["ids"]
        states, preds = data["states"], data["predictions"]
        rr, rt_q = data["reread"], data["retrieve"]
        rt_rw = {q: reviews[f"{ckey}::{q}"] for q in ids}
        rw_meta = {q: rewrites[f"{ckey}::{q}"] for q in ids}
        strata = datasets(preds, ids)

        # Replay lexical, permissive, and old-history guard across Reread, Q, and Q_rewrite
        def old_guard_rows(rows):
            out = {}
            for q, row in rows.items():
                acc = proposal_matched(row["proposal"], evidence_for(states[q]))
                ans = (row["proposal"] if acc else states[q]["answer"]).strip()[:MAX_ANSWER_CHARS]
                out[q] = {**row, "proposal_matched": acc, "answer": ans}
            return out

        modes = {}
        for mode, use_lex, wrap in (
            ("lexical", True, lambda r: r),
            ("permissive", False, lambda r: r),
            ("old_history_guard", True, old_guard_rows),
        ):
            s_rr = score_answers(preds, wrap(rr), use_lexical=use_lex)
            s_q = score_answers(preds, wrap(rt_q), use_lexical=use_lex)
            s_rw = score_answers(preds, wrap(rt_rw), use_lexical=use_lex)
            vecs = {
                "reread_minus_keep": {q: s_rr[q]["f1"] for q in ids},
                "q_minus_keep": {q: s_q[q]["f1"] for q in ids},
                "rewrite_minus_keep": {q: s_rw[q]["f1"] for q in ids},
                "q_minus_reread": {q: s_q[q]["f1"] - s_rr[q]["f1"] for q in ids},
                "rewrite_minus_reread": {q: s_rw[q]["f1"] - s_rr[q]["f1"] for q in ids},
                "rewrite_minus_q": {q: s_rw[q]["f1"] - s_q[q]["f1"] for q in ids},
            }
            modes[mode] = {
                "contrasts": paired_effects(vecs, strata),
                "transitions": {
                    name: {k: sum(sc[q][k] for q in ids) for k in ("em_fix", "em_break", "accepted")}
                    for name, sc in (("reread", s_rr), ("q", s_q), ("rewrite", s_rw))
                },
            }

        # Novelty, gold-in-new, and per-dataset breakdown
        q_new_cnts, rw_new_cnts = Counter(), Counter()
        q_gold_new = rw_gold_new = same_query = fallback_cnt = 0
        per_ds = {}
        s_q_lex = score_answers(preds, rt_q, use_lexical=True)
        s_rw_lex = score_answers(preds, rt_rw, use_lexical=True)
        s_rr_lex = score_answers(preds, rr, use_lexical=True)
        for ds, dqs in sorted(strata.items()):
            per_ds[ds] = {
                "n": len(dqs),
                "q_minus_reread": sum(s_q_lex[q]["f1"] - s_rr_lex[q]["f1"] for q in dqs) / len(dqs),
                "rewrite_minus_reread": sum(s_rw_lex[q]["f1"] - s_rr_lex[q]["f1"] for q in dqs) / len(dqs),
                "rewrite_minus_q": sum(s_rw_lex[q]["f1"] - s_q_lex[q]["f1"] for q in dqs) / len(dqs),
            }
        for q in ids:
            old_pids = set(evidence_for(states[q]).passages)
            q_unseen = [p for p in rt_q[q]["passages"] if p["pid"] not in old_pids]
            rw_unseen = [p for p in rt_rw[q]["passages"] if p["pid"] not in old_pids]
            q_new_cnts[len(q_unseen)] += 1
            rw_new_cnts[len(rw_unseen)] += 1
            golds = [normalize_answer(g) for g in preds[q]["golden_answers"] if normalize_answer(g)]
            qt = " " + " ".join(normalize_answer(p["text"]) for p in q_unseen) + " "
            rwt = " " + " ".join(normalize_answer(p["text"]) for p in rw_unseen) + " "
            if any(f" {g} " in qt for g in golds):
                q_gold_new += 1
            if any(f" {g} " in rwt for g in golds):
                rw_gold_new += 1
            same_query += int(rw_meta[q]["same_as_question"])
            fallback_cnt += int(rw_meta[q]["used_fallback"])

        n = len(ids)
        costs = {
            "q": {
                "llm_calls": 1.0, "retrieval_calls": 1.0,
                "prompt_tokens": sum(rt_q[q]["prompt_tokens"] for q in ids) / n,
                "generated_tokens": sum(rt_q[q]["generated_tokens"] for q in ids) / n,
            },
            "rewrite": {
                "llm_calls": 2.0, "retrieval_calls": 1.0,
                "rewrite_prompt_tokens": sum(rt_rw[q]["rewrite_prompt_tokens"] for q in ids) / n,
                "rewrite_generated_tokens": sum(rt_rw[q]["rewrite_generated_tokens"] for q in ids) / n,
                "review_prompt_tokens": sum(rt_rw[q]["prompt_tokens"] for q in ids) / n,
                "review_generated_tokens": sum(rt_rw[q]["generated_tokens"] for q in ids) / n,
                "total_prompt_tokens": sum(rt_rw[q]["rewrite_prompt_tokens"] + rt_rw[q]["prompt_tokens"] for q in ids) / n,
                "total_generated_tokens": sum(rt_rw[q]["rewrite_generated_tokens"] + rt_rw[q]["generated_tokens"] for q in ids) / n,
            },
        }
        report["cohorts"][ckey] = {
            "n": n, "same_as_question": same_query, "empty_fallback": fallback_cnt,
            "q_mean_new_passages": sum(k * v for k, v in q_new_cnts.items()) / n,
            "rewrite_mean_new_passages": sum(k * v for k, v in rw_new_cnts.items()) / n,
            "q_zero_new_rate": q_new_cnts[0] / n,
            "rewrite_zero_new_rate": rw_new_cnts[0] / n,
            "q_gold_in_new_rate": q_gold_new / n,
            "rewrite_gold_in_new_rate": rw_gold_new / n,
            "costs": costs,
            "per_dataset": per_ds,
            "modes": modes,
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("all", "rewrite", "retrieve", "review", "analyze"))
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--concurrent", type=int, default=16)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        cohorts = load_cohorts(args.runs)
        locked_json(args.output / "protocol.json", {
            "cohorts": {k: {"dirname": v["dirname"], "n": len(v["ids"]), "checkpoints_sha256": v["checkpoints_sha256"]}
                        for k, v in cohorts.items()},
            "model": args.model.name, "precision": "BF16 (vLLM)",
            "rewrite_instruction": REWRITE_INSTRUCTION, "max_query_tokens": MAX_QUERY_TOKENS,
            "top_k": PROBE_K, "review": "Short Show prompt, 32-token cap, lexical acceptance",
            "primary_contrast": "Paired macro-F1 of evidence-conditioned follow-up rewrite minus original-question retrieval (Q)",
        })
        with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
            configure_offline_environment(Path(scratch))
            if args.phase in ("all", "rewrite"):
                asyncio.run(phase_rewrite(args, cohorts))
            if args.phase in ("all", "retrieve"):
                asyncio.run(phase_retrieve(args, cohorts))
            if args.phase in ("all", "review"):
                asyncio.run(phase_review(args, cohorts))
        if args.phase in ("all", "analyze"):
            report = analyze(args.runs, args.output)
            write_json(args.output / "analysis.json", report)
            for ckey, c in report["cohorts"].items():
                lex = c["modes"]["lexical"]
                rw_q = lex["contrasts"]["rewrite_minus_q"]
                rw_rr = lex["contrasts"]["rewrite_minus_reread"]
                rw_k = lex["contrasts"]["rewrite_minus_keep"]
                tr = lex["transitions"]
                print(f"[{ckey} n={c['n']}] new_pass: Q={c['q_mean_new_passages']:.2f}->{c['rewrite_mean_new_passages']:.2f}, "
                      f"gold_new: {100*c['q_gold_in_new_rate']:.1f}%->{100*c['rewrite_gold_in_new_rate']:.1f}% | "
                      f"RW-Q={100*rw_q['estimate']:+.2f}[{100*rw_q['ci95'][0]:+.2f},{100*rw_q['ci95'][1]:+.2f}] "
                      f"RW-RR={100*rw_rr['estimate']:+.2f}[{100*rw_rr['ci95'][0]:+.2f},{100*rw_rr['ci95'][1]:+.2f}] "
                      f"RW-K={100*rw_k['estimate']:+.2f}[{100*rw_k['ci95'][0]:+.2f},{100*rw_k['ci95'][1]:+.2f}] | "
                      f"Q F/B={tr['q']['em_fix']}/{tr['q']['em_break']} RW F/B={tr['rewrite']['em_fix']}/{tr['rewrite']['em_break']}", flush=True)


if __name__ == "__main__":
    main()
