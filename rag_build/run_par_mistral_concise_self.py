"""Controlled concise-format self-review on Mistral-7B-Instruct-v0.3's identical frozen checkpoints and cached probes.

Holds the generator AND reviewer model fixed (Mistral-7B-Instruct-v0.3), changing ONLY the review prompt to include
two concise-answer demonstrations and an explicit short-phrase constraint, thereby cleanly separating output conciseness
from reviewer capability (external Qwen3-8B).
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import os
import tempfile
import time
from pathlib import Path
from statistics import fmean

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import (
    HERE, MAX_ANSWER_TOKENS, evidence_for, load_records, proposal_matched,
)
from rag_env import Passage
from run_par_action_validation import allocations, input_groups
from run_par_multirun_newval500 import fb_counts
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect

BASE_DIR = HERE / "eval_runs/par_acl2027/cross_family_500/mistral_7b"
OUT_DIR = HERE / "eval_runs/par_acl2027/cross_family_500/mistral_7b_concise_self"

CONCISE_HEADER = (
    "Answer the question using ONLY the evidence below. "
    "Output ONLY the exact short answer phrase (1 to 4 words, no full sentence, no explanation). "
    "If the evidence is insufficient, write UNKNOWN.\n\n"
    "Example 1:\n"
    "Question: What is the capital of France?\n"
    "Evidence:\n[1] France: Paris is the capital and most populous city of France.\n"
    "Short answer: Paris\n\n"
    "Example 2:\n"
    "Question: When was the Eiffel Tower completed?\n"
    "Evidence:\n[1] Eiffel Tower: Constructed from 1887 to 1889 as the entrance arch to the 1889 World's Fair.\n"
    "Short answer: 1889\n\n"
    "Now answer the target question in the exact same short format.\n"
)


def concise_prompt_for(tokenizer, question: str, passages: list[Passage], earlier_answer: str | None) -> str:
    blocks = [f"[{i}] {(p.title + ': ') if p.title else ''}{p.text}" for i, p in enumerate(passages, 1)]
    info = "\n".join(blocks) if blocks else "(No passages retrieved.)"
    draft_line = f"\nEarlier answer (unverified): {earlier_answer}" if earlier_answer is not None else ""
    user = f"{CONCISE_HEADER}Question: {question}{draft_line}\nEvidence:\n{info}\nShort answer:"
    prefix = tokenizer.apply_chat_template(
        [{"role": "user", "content": user}],
        tokenize=False,
        add_generation_prompt=True,
    )
    return prefix


def clean_short(raw: str) -> str:
    txt = raw.split("</answer>", 1)[0].replace("<answer>", "").strip()
    txt = txt.splitlines()[0].strip()
    for pfx in ("Short answer:", "Answer:", "Final answer:"):
        if txt.lower().startswith(pfx.lower()):
            txt = txt[len(pfx):].strip()
    return txt.strip().strip('"').strip("'").rstrip(".")[:MAX_ANSWER_CHARS]


async def run_concise(args) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cp = load_records(BASE_DIR / "checkpoints.jsonl")
    pr = load_records(BASE_DIR / "predictions.jsonl")
    probes = load_records(BASE_DIR / "probes_q.jsonl")
    targets = sorted(probes)
    target_map = {q: cp[q] for q in targets}

    from rag_env.llm import LLMService
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    llm = object.__new__(LLMService)
    model_dir = str(args.model.resolve())
    llm.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    llm.gpu_memory_utilization = args.gpu_util
    llm.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=model_dir, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=args.gpu_util,
        tensor_parallel_size=1, enable_chunked_prefill=True, enable_prefix_caching=True,
        enforce_eager=False, max_num_seqs=args.max_seqs, max_num_batched_tokens=4096,
        seed=BASE_SEED, disable_log_stats=True,
    ))
    llm._ids = itertools.count()
    llm.failures = 0
    t0 = time.monotonic()
    try:
        async def do_review(record: dict, *, use_probe: bool, show: bool) -> dict:
            qid = record["qid"]
            def to_p(p: dict) -> Passage:
                return Passage(pid=p["pid"], title=p.get("title", ""), text=p["text"], score=float(p.get("score", 0.0)))
            hist_ps = [to_p(p) for p in record["passages"]]
            if use_probe:
                seen = {p.pid for p in hist_ps}
                new_ps = [to_p(p) for p in probes[qid]["new_passages"] if p["pid"] not in seen]
                ps = hist_ps + new_ps
            else:
                ps = hist_ps
            ev = evidence_for(record, ps)
            prompt = concise_prompt_for(llm.tokenizer, record["question"], ps, record["answer"] if show else None)
            resp = (await llm.generate(
                llm.encode(prompt), max_tokens=MAX_ANSWER_TOKENS, temperature=0.0, top_p=1.0, n=1,
                stop=["\n", "</answer>"], logprobs=None, seed=BASE_SEED,
            ))[0]
            raw = resp.text.strip()
            prop = clean_short(raw)
            is_unk = (not prop) or prop.upper().startswith("UNKNOWN")
            matched = (not is_unk) and proposal_matched(prop, ev)
            ans = prop if matched else record["answer"]
            return {
                "qid": qid, "raw": raw, "proposal": prop, "proposal_matched": matched, "answer": ans,
                "prompt_tokens": resp.prompt_tokens, "generated_tokens": resp.generated_tokens,
            }

        await collect(target_map, OUT_DIR / "reread_show.jsonl", "Mistral concise RR", args.concurrent,
                      lambda r: do_review(r, use_probe=False, show=True))
        await collect(target_map, OUT_DIR / "retrieve_q_show.jsonl", "Mistral concise T-Show", args.concurrent,
                      lambda r: do_review(r, use_probe=True, show=True))
        await collect(target_map, OUT_DIR / "retrieve_q_hide.jsonl", "Mistral concise T-Hide", args.concurrent,
                      lambda r: do_review(r, use_probe=True, show=False))
        write_json(OUT_DIR / "session.json", {"model": model_dir, "seconds": round(time.monotonic() - t0, 2)})
    finally:
        llm.shutdown()


def analyze() -> dict:
    cp = load_records(BASE_DIR / "checkpoints.jsonl")
    pr = load_records(BASE_DIR / "predictions.jsonl")
    rr = load_records(OUT_DIR / "reread_show.jsonl")
    rt_s = load_records(OUT_DIR / "retrieve_q_show.jsonl")
    rt_h = load_records(OUT_DIR / "retrieve_q_hide.jsonl")
    qids = sorted(pr)
    ds_map = datasets(pr, qids)
    d0_all = sorted(q for q in qids if cp[q]["usage"]["retrieval_calls"] == 0)
    d0_set = set(d0_all)
    alloc = allocations(cp, pr)
    seats = set(alloc["lexical"])
    groups = input_groups(cp)

    s_rr, s_rs, s_rh = score_answers(pr, rr), score_answers(pr, rt_s), score_answers(pr, rt_h)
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
    sf, sb = fb_counts(pr, {q: (rt_s[q]["answer"] if q in d0_es else pr[q]["answer"]) for q in qids}, qids)
    hf, hb = fb_counts(pr, {q: (rt_h[q]["answer"] if q in d0_es else pr[q]["answer"]) for q in qids}, qids)
    t10f, t10b = fb_counts(pr, {q: (rt_s[q]["answer"] if q in seats else pr[q]["answer"]) for q in qids}, qids)

    res = {
        "tag": "mistral_7b_concise_self", "n": len(qids), "zero_search_n": len(d0_all),
        "budget10_effects": eff10, "budget10_fb": {"fix": t10f, "break": t10b},
        "conditional": cond, "runtime_d0_n": len(d0_elig), "runtime_effects": eff_rt,
        "show_short_fb": {"fix": sf, "break": sb, "brk_per_1k": 1000 * sb / len(qids), "tok_stop": fmean(rt_s[q]["generated_tokens"] for q in d0_elig)},
        "hide_short_fb": {"fix": hf, "break": hb, "brk_per_1k": 1000 * hb / len(qids), "tok_stop": fmean(rt_h[q]["generated_tokens"] for q in d0_elig)},
    }
    write_json(OUT_DIR / "analysis.json", res)
    print("=== mistral_7b_concise_self ===")
    for k in ("T_K_all", "T_R_all", "T_K_zero", "T_K_srch"):
        e = eff10[k]
        print(f"  10% {k:10s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]")
    print(f"  10% F/B={t10f}/{t10b}")
    for gname in ("zero_unmatched", "searched_unmatched"):
        e = cond[gname]["effects"]["T_R"]
        print(f"  cond {gname} (n={cond[gname]['n']}) T-R: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}] T F/B={cond[gname]['t_fb']}")
    for k in ("Show_K", "Hide_K", "Show_Hide"):
        e = eff_rt[k]
        print(f"  d0 {k:10s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]")
    print(f"  d0 Show F/B={sf}/{sb} ({res['show_short_fb']['brk_per_1k']:.1f}/1k, {res['show_short_fb']['tok_stop']:.1f} tok)  "
          f"Hide F/B={hf}/{hb} ({res['hide_short_fb']['brk_per_1k']:.1f}/1k, {res['hide_short_fb']['tok_stop']:.1f} tok)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=Path("/data/LLMs/Mistral-7B-Instruct-v0.3"))
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.36)
    ap.add_argument("--max-seqs", type=int, default=32)
    ap.add_argument("--concurrent", type=int, default=24)
    ap.add_argument("--analyze-only", action="store_true")
    args = ap.parse_args()
    if args.analyze_only:
        analyze()
        return
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    with tempfile.TemporaryDirectory(prefix="par-mistral-concise-") as scratch:
        configure_offline_environment(Path(scratch))
        asyncio.run(run_concise(args))
    analyze()


if __name__ == "__main__":
    main()
