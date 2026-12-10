"""Stratified 200-stop sampled-thinking sensitivity check (T=0.6, top_p=0.95, top_k=20, 2 seeds, 2,048-token cap).

Tests Qwen3's recommended non-greedy thinking-mode sampling on a deterministic dataset-stratified sample of 200 locked
New-validation zero-search stops (same top-3 Q passages P_1, draft shown, lexical guard) against greedy Show-thinking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from statistics import fmean

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_budget_interventions import paired_effects
from analyze_par_matched_budgets import apportion
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import HERE, evidence_for, load_records, proposal_matched
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_cross_run_paired_check import write_jsonl
from run_par_depth0_branch_control import THINKING_CAP, review_prompt_vis
from run_par_depth0_runtime_newval import inputs, load_p1
from run_par_native_study import MAX_ANSWER_CHARS
from run_par_reasoning_review import THINK_END_ID, parse_thinking

SEEDS = (11, 23)
SAMPLING = {"temperature": 0.6, "top_p": 0.95, "top_k": 20}
SAMPLE_N = 200
SAMPLE_SALT = "sampled_thinking_newval_200"


def pick_best_gpu() -> tuple[int, float, float]:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in raw.strip().splitlines():
        idx_s, free_s, tot_s = [x.strip() for x in line.split(",")]
        rows.append((int(idx_s), float(free_s) / 1024.0, float(tot_s) / 1024.0))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows[0]


def stratified_sample(pr: dict, d0_ids: list[str], count: int) -> list[str]:
    by_ds = defaultdict(list)
    for q in d0_ids:
        by_ds[pr[q]["dataset"]].append(q)
    quotas = apportion(count, {ds: len(qs) for ds, qs in by_ds.items()})
    selected = []
    for ds, k in sorted(quotas.items()):
        ranked = sorted(by_ds[ds], key=lambda q: (hashlib.sha256(f"{SAMPLE_SALT}/{q}".encode()).digest(), q))
        selected.extend(ranked[:k])
    return sorted(selected)


def analyze(runs: Path, out_dir: Path, sample_ids: list[str]) -> dict:
    paths = inputs(runs)
    pr = load_records(paths["predictions"])
    greedy = load_records(runs / "depth0_runtime_newval/thinking_q_show.jsonl")
    forced = load_records(runs / "depth0_runtime_newval/pre_forced_searchr1.jsonl")
    rows = [json.loads(line) for line in (out_dir / "sampled_200.jsonl").open(encoding="utf-8")]

    strata = datasets(pr, sample_ids)
    n_wrong = sum(1 - int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in sample_ids)
    n_corr = sum(int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in sample_ids)

    def eval_arm(ans_map: dict[str, str]):
        d = {q: float(token_f1(ans_map[q], pr[q]["golden_answers"])) - float(pr[q]["f1"]) for q in sample_ids}
        fx = bk = 0
        for q in sample_ids:
            e0 = int(exact_match(pr[q]["answer"], pr[q]["golden_answers"]))
            e1 = int(exact_match(ans_map[q], pr[q]["golden_answers"]))
            fx += int(e0 == 0 and e1 == 1)
            bk += int(e0 == 1 and e1 == 0)
        return d, fx, bk

    d_greedy, fx_g, bk_g = eval_arm({q: greedy[q]["answer"] for q in sample_ids})
    d_forced, fx_f, bk_f = eval_arm({q: forced[q]["answer"] for q in sample_ids})
    g_eff = paired_effects({"greedy_minus_keep": d_greedy, "forced_minus_keep": d_forced}, strata)

    seeds_out = {}
    all_seed_deltas = []
    for seed in SEEDS:
        by_q = {r["qid"]: r for r in rows if r["seed"] == seed}
        d_s, fx_s, bk_s = eval_arm({q: by_q[q]["answer"] for q in sample_ids})
        all_seed_deltas.append(d_s)
        eff = paired_effects({
            "minus_keep": d_s,
            "minus_greedy": {q: d_s[q] - d_greedy[q] for q in sample_ids},
            "minus_forced": {q: d_s[q] - d_forced[q] for q in sample_ids},
        }, strata)
        seeds_out[str(seed)] = {
            **eff,
            "em_fix": fx_s, "em_break": bk_s,
            "fix_rate_wrong": fx_s / n_wrong, "break_rate_correct": bk_s / n_corr,
            "closed_rate": fmean(float(by_q[q]["closed"]) for q in sample_ids),
            "mean_gen_tokens": fmean(by_q[q]["generated_tokens"] for q in sample_ids),
            "agree_with_greedy": fmean(float(by_q[q]["answer"] == greedy[q]["answer"]) for q in sample_ids),
        }

    mean_d = {q: fmean(d[q] for d in all_seed_deltas) for q in sample_ids}
    mean_eff = paired_effects({
        "mean_sampled_minus_keep": mean_d,
        "mean_sampled_minus_greedy": {q: mean_d[q] - d_greedy[q] for q in sample_ids},
        "mean_sampled_minus_forced": {q: mean_d[q] - d_forced[q] for q in sample_ids},
    }, strata)

    return {
        "n_stops": len(sample_ids),
        "init_wrong": n_wrong, "init_correct": n_corr,
        "sampling": SAMPLING, "seeds_list": list(SEEDS),
        "greedy_on_sample": {
            "minus_keep": g_eff["greedy_minus_keep"],
            "em_fix": fx_g, "em_break": bk_g,
            "fix_rate_wrong": fx_g / n_wrong, "break_rate_correct": bk_g / n_corr,
            "closed_rate": fmean(float(greedy[q]["closed"]) for q in sample_ids),
            "mean_gen_tokens": fmean(greedy[q]["generated_tokens"] for q in sample_ids),
        },
        "forced_on_sample": {
            "minus_keep": g_eff["forced_minus_keep"],
            "em_fix": fx_f, "em_break": bk_f,
            "fix_rate_wrong": fx_f / n_wrong, "break_rate_correct": bk_f / n_corr,
        },
        "seeds": seeds_out,
        "mean_across_seeds": {
            **mean_eff,
            "mean_closed_rate": fmean(seeds_out[str(s)]["closed_rate"] for s in SEEDS),
            "mean_gen_tokens": fmean(seeds_out[str(s)]["mean_gen_tokens"] for s in SEEDS),
            "mean_em_fix": fmean(seeds_out[str(s)]["em_fix"] for s in SEEDS),
            "mean_em_break": fmean(seeds_out[str(s)]["em_break"] for s in SEEDS),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "eval_runs/par_acl2027")
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--output", type=Path, default=HERE / "eval_runs/par_acl2027/sampled_thinking_200")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    configure_offline_environment(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    paths = inputs(args.runs)
    cp = load_records(paths["checkpoints"])
    pr = load_records(paths["predictions"])
    p1 = load_p1(paths["rankings"])
    sample_ids = stratified_sample(pr, sorted(p1), SAMPLE_N)
    write_json(args.output / "sample_ids.json", {"n": len(sample_ids), "ids": sample_ids})

    cache_path = args.output / "sampled_200.jsonl"
    if not args.analyze_only:
        from transformers import AutoTokenizer
        resolved = str(args.model.resolve())
        tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)

        existing = {}
        if cache_path.exists():
            for line in cache_path.open(encoding="utf-8"):
                r = json.loads(line)
                existing[(r["qid"], r["seed"])] = r

        tasks = []
        ev_map = {}
        prompt_map = {}
        for q in sample_ids:
            ev = evidence_for(cp[q], [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in p1[q]])
            ev_map[q] = ev
            prompt_map[q] = review_prompt_vis(tok, cp[q], ev, "thinking", show_first=True)
            for seed in SEEDS:
                if (q, seed) not in existing:
                    tasks.append((q, seed))

        if tasks:
            gpu_idx, free_gib, tot_gib = pick_best_gpu()
            if free_gib < 16.5:
                raise RuntimeError(f"Need >=16.5 GiB free on one GPU for zero-offload vLLM V0, got GPU {gpu_idx} = {free_gib:.2f} GiB")
            os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
            usable = free_gib - 0.9
            mem_util = round(min(0.42, usable / tot_gib), 3)
            max_ptok = max(len(tok.encode(prompt_map[q], add_special_tokens=False)) for q in sample_ids)
            max_model_len = max_ptok + THINKING_CAP + 32
            print(f"Launching vLLM V0 sampled thinking on GPU {gpu_idx} (free={free_gib:.2f} GiB, util={mem_util}, max_len={max_model_len}, todo={len(tasks)})", flush=True)

            from vllm import LLM, SamplingParams
            llm = LLM(
                model=resolved,
                dtype="bfloat16",
                tensor_parallel_size=1,
                gpu_memory_utilization=mem_util,
                cpu_offload_gb=0,
                max_model_len=max_model_len,
                enforce_eager=True,
                max_num_seqs=6,
                enable_prefix_caching=True,
                enable_chunked_prefill=True,
                max_num_batched_tokens=1024,
                seed=SEEDS[0],
                disable_log_stats=True,
            )
            t0 = time.monotonic()
            chunk_size = 40
            for start in range(0, len(tasks), chunk_size):
                chunk = tasks[start:start + chunk_size]
                prompts_c = [prompt_map[q] for q, _ in chunk]
                params_c = [SamplingParams(max_tokens=THINKING_CAP, seed=seed, stop=["</answer>"], **SAMPLING) for _, seed in chunk]
                outs = llm.generate(prompts_c, params_c, use_tqdm=True)
                for (q, seed), out_obj in zip(chunk, outs):
                    seq = out_obj.outputs[0]
                    gen_ids = list(seq.token_ids)
                    prop, think_toks, closed = parse_thinking(tok, gen_ids, THINK_END_ID)
                    prop = prop.strip()[:MAX_ANSWER_CHARS]
                    matched = bool(prop) and proposal_matched(prop, ev_map[q])
                    existing[(q, seed)] = {
                        "qid": q, "seed": seed, "proposal": prop, "closed": closed,
                        "thought_tokens": think_toks, "generated_tokens": len(gen_ids),
                        "proposal_matched": matched,
                        "answer": prop if matched else cp[q]["answer"],
                    }
                write_jsonl(cache_path, [existing[k] for k in sorted(existing)])
                print(f"  [sampled_think200] {min(start + chunk_size, len(tasks))}/{len(tasks)} ({time.monotonic() - t0:.1f}s)", flush=True)

    rep = analyze(args.runs, args.output, sample_ids)
    write_json(args.output / "analysis.json", rep)
    g = rep["greedy_on_sample"]
    f = rep["forced_on_sample"]
    m = rep["mean_across_seeds"]
    print("\n=== SAMPLED THINKING (T=0.6, top_p=0.95, top_k=20) ON 200 NEW-VAL DEPTH-0 STOPS ===")
    print(f"  Greedy  : dF1={100*g['minus_keep']['estimate']:+.2f} [{100*g['minus_keep']['ci95'][0]:+.2f},{100*g['minus_keep']['ci95'][1]:+.2f}] F/B={g['em_fix']}/{g['em_break']} closed={100*g['closed_rate']:.1f}% tok={g['mean_gen_tokens']:.1f}")
    print(f"  Forced  : dF1={100*f['minus_keep']['estimate']:+.2f} [{100*f['minus_keep']['ci95'][0]:+.2f},{100*f['minus_keep']['ci95'][1]:+.2f}] F/B={f['em_fix']}/{f['em_break']}")
    for s in SEEDS:
        sd = rep["seeds"][str(s)]
        print(f"  Seed {s:2d} : dF1={100*sd['minus_keep']['estimate']:+.2f} [{100*sd['minus_keep']['ci95'][0]:+.2f},{100*sd['minus_keep']['ci95'][1]:+.2f}] vsGreedy={100*sd['minus_greedy']['estimate']:+.2f} [{100*sd['minus_greedy']['ci95'][0]:+.2f},{100*sd['minus_greedy']['ci95'][1]:+.2f}] F/B={sd['em_fix']}/{sd['em_break']} closed={100*sd['closed_rate']:.1f}% tok={sd['mean_gen_tokens']:.1f} agreeG={100*sd['agree_with_greedy']:.1f}%")
    print(f"  Mean 2s : dF1={100*m['mean_sampled_minus_keep']['estimate']:+.2f} [{100*m['mean_sampled_minus_keep']['ci95'][0]:+.2f},{100*m['mean_sampled_minus_keep']['ci95'][1]:+.2f}] vsGreedy={100*m['mean_sampled_minus_greedy']['estimate']:+.2f} [{100*m['mean_sampled_minus_greedy']['ci95'][0]:+.2f},{100*m['mean_sampled_minus_greedy']['ci95'][1]:+.2f}] closed={100*m['mean_closed_rate']:.1f}% tok={m['mean_gen_tokens']:.1f} F/B={m['mean_em_fix']:.1f}/{m['mean_em_break']:.1f}")
    os._exit(0)


if __name__ == "__main__":
    main()
