"""External Qwen3-8B review on the archived Mistral-7B-Instruct-v0.3 frozen stops (500 locked New-validation questions).

Tests whether Mistral-7B's negative self-review (-1.03 at 10%, -2.49 on d0) is caused by verbose self-review
formatting (22 tok/stop passing the lexical guard) rather than a lack of retrievable evidence at Mistral's
219 zero-search stops (43.8%). Uses the exact archived checkpoints and probes_q.jsonl from cross_family_500/mistral_7b.
"""

from __future__ import annotations

import argparse
import json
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
    HERE, MAX_ANSWER_TOKENS, evidence_for, load_records, prompt_for, proposal_matched,
)
from rag_env import Passage
from run_par_action_validation import allocations, input_groups
from run_par_multirun_newval500 import fb_counts
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS

MISTRAL_DIR = HERE / "eval_runs/par_acl2027/cross_family_500/mistral_7b"
OUT_DIR = HERE / "eval_runs/par_acl2027/cross_family_500/mistral_7b_ext_qwen3"


def run_ext_decode(model_path: Path, gpu_util: float) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cp = load_records(MISTRAL_DIR / "checkpoints.jsonl")
    probes = load_records(MISTRAL_DIR / "probes_q.jsonl")
    targets = sorted(probes)

    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    resolved = str(model_path.resolve())
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)

    arms = (
        ("reread_show", False, True),
        ("retrieve_q_show", True, True),
        ("retrieve_q_hide", True, False),
    )
    need = [a for a in arms if not (OUT_DIR / f"{a[0]}.jsonl").is_file()]
    if not need:
        return

    tasks = []
    for name, use_new, show_first in need:
        for q in targets:
            rec = cp[q]
            new_ps = (
                [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                 for p in probes[q]["passages"]]
                if use_new else []
            )
            ev = evidence_for(rec, new_ps)
            tasks.append((name, q, prompt_for(tok, rec, ev, show_first=show_first), ev))

    max_ptok = max(len(tok.encode(t[2], add_special_tokens=False)) for t in tasks)
    max_len = min(8192, max(2048, max_ptok + 64))
    llm = LLM(
        model=resolved, tokenizer=resolved, dtype="bfloat16",
        max_model_len=max_len, gpu_memory_utilization=gpu_util,
        max_num_seqs=32, enforce_eager=False, seed=BASE_SEED,
    )
    sp = SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"], seed=BASE_SEED)
    t0 = time.monotonic()
    outs = llm.generate([t[2] for t in tasks], sp)
    print(f"Decoded {len(tasks)} external Qwen3-8B prompts on Mistral-7B stops in {time.monotonic()-t0:.1f}s", flush=True)

    by_arm: dict[str, list[dict]] = {a[0]: [] for a in need}
    for (name, q, _, ev), out in zip(tasks, outs):
        o = out.outputs[0]
        proposal = o.text.strip()[:MAX_ANSWER_CHARS]
        matched = proposal_matched(proposal, ev)
        rec = cp[q]
        by_arm[name].append({
            "qid": q,
            "proposal": proposal,
            "proposal_matched": matched,
            "answer": (proposal if matched else rec["answer"]).strip()[:MAX_ANSWER_CHARS],
            "prompt_tokens": len(out.prompt_token_ids),
            "generated_tokens": len(o.token_ids),
        })
    for name, rows in by_arm.items():
        with (OUT_DIR / f"{name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


def analyze() -> dict:
    cp = load_records(MISTRAL_DIR / "checkpoints.jsonl")
    pr = load_records(MISTRAL_DIR / "predictions.jsonl")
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
    show_ans = {q: (rt_s[q]["answer"] if q in d0_es else pr[q]["answer"]) for q in qids}
    hide_ans = {q: (rt_h[q]["answer"] if q in d0_es else pr[q]["answer"]) for q in qids}
    sf, sb = fb_counts(pr, show_ans, qids)
    hf, hb = fb_counts(pr, hide_ans, qids)
    seat_ans = {q: (rt_s[q]["answer"] if q in seats else pr[q]["answer"]) for q in qids}
    t10f, t10b = fb_counts(pr, seat_ans, qids)

    res = {
        "tag": "mistral_7b_ext_qwen3", "n": len(qids), "zero_search_n": len(d0_all),
        "budget10_effects": eff10, "budget10_fb": {"fix": t10f, "break": t10b},
        "conditional": cond, "runtime_d0_n": len(d0_elig), "runtime_effects": eff_rt,
        "show_short_fb": {"fix": sf, "break": sb, "brk_per_1k": 1000 * sb / len(qids), "tok_stop": fmean(rt_s[q]["generated_tokens"] for q in d0_elig)},
        "hide_short_fb": {"fix": hf, "break": hb, "brk_per_1k": 1000 * hb / len(qids), "tok_stop": fmean(rt_h[q]["generated_tokens"] for q in d0_elig)},
    }
    write_json(OUT_DIR / "analysis.json", res)
    print("=== mistral_7b reviewed by external Qwen3-8B ===")
    for k in ("R_K_all", "T_K_all", "T_R_all", "T_K_zero", "T_K_srch"):
        e = eff10[k]
        print(f"  10% {k:10s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]")
    print(f"  10% T F/B={t10f}/{t10b}")
    for k in ("Show_K", "Hide_K", "Show_Hide"):
        e = eff_rt[k]
        print(f"  d0 {k:10s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f}, {100*e['ci95'][1]:+.2f}]")
    print(f"  d0 Show F/B={sf}/{sb} ({res['show_short_fb']['brk_per_1k']:.1f}/1k, {res['show_short_fb']['tok_stop']:.1f} tok)  Hide F/B={hf}/{hb} ({res['hide_short_fb']['brk_per_1k']:.1f}/1k, {res['hide_short_fb']['tok_stop']:.1f} tok)")
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    ap.add_argument("--gpu", type=int, default=1)
    ap.add_argument("--gpu-util", type=float, default=0.40)
    args = ap.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    with tempfile.TemporaryDirectory(prefix="par-mistral-ext-") as scratch:
        configure_offline_environment(Path(scratch))
        run_ext_decode(args.model, args.gpu_util)
    analyze()


if __name__ == "__main__":
    main()
