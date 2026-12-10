"""Blinded dual-family semantic equivalence & factual-break audit.

Audits:
1. Table 3(b) New-val zero-search EM breaks: Show, short (8), Hide, short (34), Force search (44), Show, thinking (8).
2. Table 2(a) New-val 10% Retrieve EM flips: 12 fixes + 1 break (semantic answer check + passage relation support).
3. Mistral-7B-Instruct-v0.3 zero-search EM breaks: default self-review (29) + concise self-review (if present).

Runs TWO independent non-Qwen3 open model families sequentially in BF16 greedy decoding
(meta-llama/Llama-3.1-8B-Instruct and internlm/internlm3-8b-instruct), strictly blinded to arm names.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import os
import re
import tempfile
import time
from collections import Counter
from pathlib import Path

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import HERE, load_records
from rag_env.scoring import exact_match
from run_par_action_validation import allocations
from run_par_native_study import BASE_SEED, collect

RUNS = HERE / "eval_runs/par_acl2027"
OUT_DIR = RUNS / "semantic_break_audit"

SEMANTIC_RUBRIC = """You are grading answer equivalence in short-answer factual QA.
Given a Question, Accepted Reference Answers, and a Candidate Answer, decide whether the Candidate Answer is semantically equivalent to an Accepted Reference Answer as an answer to the Question.

Choose EXACTLY ONE label:
- equivalent: The candidate expresses the same factual answer as a reference (including valid aliases, full-name/short-name variants, or a verbose sentence that clearly and unambiguously gives the right answer without adding a contradicting claim).
- verbose_correct: The candidate is a multi-word sentence/explanation that contains the exact right answer but adds extra context or formatting instead of a concise phrase.
- partial: The candidate is only partially right (e.g., missing a required part, overly broad/narrow, or mixing correct and incorrect entities).
- factual_error: The candidate gives a factually different/wrong entity, date, number, or claim (or abstains/evades when an answer is required).

Respond in EXACTLY two lines:
LABEL: <equivalent|verbose_correct|partial|factual_error>
REASON: <one concise sentence>"""

VALID_SEM = ("equivalent", "verbose_correct", "partial", "factual_error")


def build_items() -> dict[str, dict]:
    av = RUNS / "action_validation"
    d0nv = RUNS / "depth0_runtime_newval"
    cp = load_records(av / "checkpoints.jsonl")
    pr = load_records(av / "predictions.jsonl")
    rt = load_records(av / "retrieve.jsonl")
    d0_qids = sorted(q for q, r in cp.items() if r["usage"]["retrieval_calls"] == 0)

    items: dict[str, dict] = {}

    # 1. Table 3b New-val breaks across Show short, Hide short, Force search, Show thinking
    for arm, fn in (
        ("t3b_show_short", d0nv / "short_q_show.jsonl"),
        ("t3b_hide_short", d0nv / "short_q_hide.jsonl"),
        ("t3b_force_search", d0nv / "pre_forced_searchr1.jsonl"),
        ("t3b_show_thinking", d0nv / "thinking_q_show.jsonl"),
    ):
        rec = load_records(fn)
        for q in d0_qids:
            if q in rec and pr[q]["em"] and not exact_match(rec[q]["answer"], pr[q]["golden_answers"]):
                key = f"{arm}__{q}"
                items[key] = {
                    "qid": key, "group": arm, "orig_qid": q, "dataset": pr[q]["dataset"],
                    "question": pr[q]["question"], "draft": pr[q]["answer"],
                    "candidate": rec[q]["answer"], "references": pr[q]["golden_answers"],
                }

    # 2. Table 2a New-val 10% EM flips (12 fixes + 1 break): judge BOTH draft & candidate
    seats = set(allocations(cp, pr)["lexical"])
    for q in sorted(seats):
        old_em = int(pr[q]["em"])
        new_em = int(exact_match(rt[q]["answer"], pr[q]["golden_answers"]))
        if old_em != new_em:
            kind = "fix" if new_em else "brk"
            for which, ans in (("draft", pr[q]["answer"]), ("new", rt[q]["answer"])):
                key = f"t2a_{kind}_{which}__{q}"
                items[key] = {
                    "qid": key, "group": f"t2a_{kind}_{which}", "orig_qid": q, "dataset": pr[q]["dataset"],
                    "question": pr[q]["question"], "draft": pr[q]["answer"],
                    "candidate": ans, "references": pr[q]["golden_answers"],
                }

    # 3. Mistral-7B self-review breaks (29) + concise self-review breaks (if available)
    cf = RUNS / "cross_family_500"
    m_cp = load_records(cf / "mistral_7b/checkpoints.jsonl")
    m_pr = load_records(cf / "mistral_7b/predictions.jsonl")
    m_d0 = sorted(q for q, r in m_cp.items() if r["usage"]["retrieval_calls"] == 0)
    for arm, pth in (
        ("mistral_self_show", cf / "mistral_7b/retrieve_q_show.jsonl"),
        ("mistral_concise_show", cf / "mistral_7b_concise_self/retrieve_q_show.jsonl"),
        ("mistral_concise_hide", cf / "mistral_7b_concise_self/retrieve_q_hide.jsonl"),
    ):
        if not pth.is_file():
            continue
        rec = load_records(pth)
        for q in m_d0:
            if q in rec and m_pr[q]["em"] and not exact_match(rec[q]["answer"], m_pr[q]["golden_answers"]):
                key = f"{arm}__{q}"
                items[key] = {
                    "qid": key, "group": arm, "orig_qid": q, "dataset": m_pr[q]["dataset"],
                    "question": m_pr[q]["question"], "draft": m_pr[q]["answer"],
                    "candidate": rec[q]["answer"], "references": m_pr[q]["golden_answers"],
                }
    return items


def parse_sem(raw: str) -> str:
    m = re.search(r"LABEL\s*:\s*([a-z_]+)", raw, flags=re.I)
    if m and m.group(1).lower() in VALID_SEM:
        return m.group(1).lower()
    low = raw.lower()
    for v in VALID_SEM:
        if v in low:
            return v
    return "factual_error"


async def run_judge(tag: str, model_path: Path, items: dict[str, dict], gpu_util: float, trust_remote_code: bool) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    from rag_env.llm import LLMService
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    llm = object.__new__(LLMService)
    resolved = str(model_path.resolve())
    llm.tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True, trust_remote_code=trust_remote_code)
    llm.gpu_memory_utilization = gpu_util
    llm.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=resolved, dtype="bfloat16", max_model_len=2048, gpu_memory_utilization=gpu_util,
        tensor_parallel_size=1, enable_chunked_prefill=True, enable_prefix_caching=True,
        enforce_eager=True, max_num_seqs=16, max_num_batched_tokens=2048,
        seed=BASE_SEED, disable_log_stats=True, trust_remote_code=trust_remote_code,
    ))
    llm._ids = itertools.count()
    llm.failures = 0
    try:
        async def judge_one(item: dict) -> dict:
            refs = "; ".join(item["references"][:8])
            user = (
                f"{SEMANTIC_RUBRIC}\n\n"
                f"Question: {item['question']}\n"
                f"Accepted Reference Answers: {refs}\n"
                f"Candidate Answer: {item['candidate']}\n"
            )
            prompt = llm.tokenizer.apply_chat_template(
                [{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True
            )
            resp = (await llm.generate(
                llm.encode(prompt), max_tokens=96, temperature=0.0, top_p=1.0, n=1,
                stop=None, logprobs=None, seed=BASE_SEED,
            ))[0]
            raw = resp.text.strip()
            lbl = parse_sem(raw)
            return {
                "qid": item["qid"], "group": item["group"], "orig_qid": item["orig_qid"],
                "label": lbl, "is_factual_break": lbl in ("factual_error", "partial"),
                "raw": raw, "draft": item["draft"], "candidate": item["candidate"],
            }

        await collect(items, OUT_DIR / f"judge_{tag}.jsonl", f"Judge {tag}", 24, judge_one)
    finally:
        llm.shutdown()


def analyze() -> dict:
    items = build_items()
    j1 = load_records(OUT_DIR / "judge_llama31_8b.jsonl")
    j2 = load_records(OUT_DIR / "judge_internlm3_8b.jsonl")
    groups = sorted({v["group"] for v in items.values()})
    summary = {}
    print("=== SEMANTIC BREAK AUDIT SUMMARY ===")
    for g in groups:
        keys = [k for k, v in items.items() if v["group"] == g]
        n = len(keys)
        c1 = Counter(j1[k]["label"] for k in keys if k in j1)
        c2 = Counter(j2[k]["label"] for k in keys if k in j2)
        both_true_brk = sum(1 for k in keys if j1[k]["label"] == "factual_error" and j2[k]["label"] == "factual_error")
        either_true_brk = sum(1 for k in keys if j1[k]["label"] == "factual_error" or j2[k]["label"] == "factual_error")
        both_non_equiv = sum(1 for k in keys if j1[k]["is_factual_break"] and j2[k]["is_factual_break"])
        either_non_equiv = sum(1 for k in keys if j1[k]["is_factual_break"] or j2[k]["is_factual_break"])
        both_equiv_or_verb = sum(1 for k in keys if (not j1[k]["is_factual_break"]) and (not j2[k]["is_factual_break"]))
        agree_bin = sum(1 for k in keys if j1[k]["is_factual_break"] == j2[k]["is_factual_break"])
        summary[g] = {
            "n": n, "llama_counts": dict(c1), "internlm_counts": dict(c2),
            "agree_binary": agree_bin, "agree_binary_rate": agree_bin / n if n else 0.0,
            "both_factual_error": both_true_brk, "either_factual_error": either_true_brk,
            "both_non_equiv": both_non_equiv, "either_non_equiv": either_non_equiv,
            "both_semantically_correct": both_equiv_or_verb,
        }
        print(f"  {g:22s} n={n:2d} | bin_agree={agree_bin:2d}/{n:2d} | "
              f"true_factual(both/either)={both_true_brk:2d}/{either_true_brk:2d} | "
              f"non_equiv(both/either)={both_non_equiv:2d}/{either_non_equiv:2d} | "
              f"sem_correct(both)={both_equiv_or_verb:2d} | L={dict(c1)} I={dict(c2)}")
    write_json(OUT_DIR / "analysis.json", summary)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--judge", choices=("llama31_8b", "internlm3_8b", "analyze"), required=True)
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.36)
    args = ap.parse_args()
    if args.judge == "analyze":
        analyze()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    items = build_items()
    print(f"Total audit items: {len(items)}")
    model_map = {
        "llama31_8b": (Path("/data/LLMs/Llama-3.1-8B-Instruct"), False),
        "internlm3_8b": (Path("/data/LLMs/InternLM3-8B-Instruct"), True),
    }
    mpath, trc = model_map[args.judge]
    with tempfile.TemporaryDirectory(prefix=f"par-sem-{args.judge}-") as scratch:
        configure_offline_environment(Path(scratch))
        asyncio.run(run_judge(args.judge, mpath, items, args.gpu_util, trc))


if __name__ == "__main__":
    main()
