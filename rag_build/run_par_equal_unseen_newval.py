"""Equal-unseen-evidence control on ALL 317 locked New-validation Qwen3-8B searched unmatched stops (d_i >= 1).

Addresses the confounding between search depth and number of unseen passages added by standard top-3 retrieval:
zero-search stops always receive 3 unseen passages, whereas d_i >= 1 stops receive only 0--3 unseen passages
(mean 1.64 at d=1; 31/154 receive 0). Here, ONE single dense e5-base-v2 retrieval (top-40 for Q) filters out
all passages already in H_i and supplies EXACTLY 3 unseen passages to every d_i >= 1 unmatched stop, then runs
the identical BF16 Qwen3-8B short Show review (32-token cap) and evaluates under both deployed lexical guard
and shared permissive acceptance, broken down by depth ({0, 1, 2, 3+}) and hop type ({single, multi}).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import time
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_revision_round2 import hop
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import HERE, evidence_for, load_records, prompt_for, proposal_matched
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_action_validation import input_groups
from run_par_cross_run_paired_check import write_jsonl
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS

SEARCH_K = 40


def gold_in_passages(passages: list[dict], golds: list[str]) -> bool:
    from par_budget_study import normalize
    norm_golds = [normalize(g) for g in golds if normalize(g)]
    if not norm_golds:
        return False
    for p in passages:
        txt = normalize(p.get("title", "") + " " + p.get("text", ""))
        if any(g in txt for g in norm_golds):
            return True
    return False


def retrieve_unseen_3(runs: Path, assets: Path, out_dir: Path, device: str) -> dict[str, dict]:
    out_path = out_dir / "equal3_passages.jsonl"
    if out_path.is_file():
        return load_records(out_path)

    src = runs / "action_validation"
    cp = load_records(src / "checkpoints.jsonl")
    pr = load_records(src / "predictions.jsonl")
    rt = load_records(src / "retrieve.jsonl")
    groups = input_groups(cp)
    ids = sorted(q for q, g in groups.items() if g == "searched_unmatched" and q in rt)

    from rag_env.retriever import DenseRetriever
    retriever = DenseRetriever(assets, device=device, stream_index=True, score_chunk_rows=250_000)
    t0 = time.monotonic()
    rows = []
    for start in range(0, len(ids), 128):
        batch = ids[start:start + 128]
        ranked_list = retriever.search([pr[q]["question"] for q in batch], SEARCH_K)
        for q, ranked in zip(batch, ranked_list):
            seen = {p["pid"] for p in cp[q]["passages"]}
            unseen3 = [p for p in ranked if p.pid not in seen][:3]
            if len(unseen3) != 3:
                raise ValueError(f"Only {len(unseen3)} unseen passages in top-{SEARCH_K} for {q}")
            std_unseen = [p for p in rt[q]["passages"] if p["pid"] not in seen]
            rows.append({
                "qid": q,
                "depth": cp[q]["usage"]["retrieval_calls"],
                "dataset": pr[q]["dataset"],
                "hop": hop(pr[q]["dataset"]),
                "std_new_count": len(std_unseen),
                "equal3_new_count": len(unseen3),
                "passages": [asdict(p) for p in unseen3],
            })
        print(f"Equal-3 retrieval {min(start + 128, len(ids))}/{len(ids)} ({time.monotonic() - t0:.1f}s)", flush=True)
    write_jsonl(out_path, rows)
    del retriever
    gc.collect()
    import torch
    torch.cuda.empty_cache()
    return {r["qid"]: r for r in rows}


def decode_equal3(runs: Path, model_path: Path, out_dir: Path, equal3_map: dict[str, dict], gpu_idx: int) -> dict[str, dict]:
    out_path = out_dir / "equal3_reviews.jsonl"
    if out_path.is_file():
        return load_records(out_path)

    src = runs / "action_validation"
    cp = load_records(src / "checkpoints.jsonl")
    ids = sorted(equal3_map)

    os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_idx)
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    resolved = str(model_path.resolve())
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)

    prompts, ev_map = [], {}
    for q in ids:
        new_ps = [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in equal3_map[q]["passages"]]
        ev = evidence_for(cp[q], new_ps)
        ev_map[q] = ev
        prompts.append(prompt_for(tok, cp[q], ev, show_first=True))

    max_ptok = max(len(tok.encode(p, add_special_tokens=False)) for p in prompts)
    max_len = min(8192, max_ptok + 64)
    print(f"Launching vLLM V0 equal-3 short Show review on GPU {gpu_idx} (n={len(ids)}, max_ptok={max_ptok})", flush=True)
    llm = LLM(
        model=resolved,
        dtype="bfloat16",
        tensor_parallel_size=1,
        gpu_memory_utilization=0.39,
        cpu_offload_gb=0,
        max_model_len=max_len,
        enforce_eager=True,
        max_num_seqs=16,
        enable_prefix_caching=True,
        seed=BASE_SEED,
        disable_log_stats=True,
    )
    t0 = time.monotonic()
    outs = llm.generate(prompts, SamplingParams(temperature=0.0, max_tokens=32, stop=["</answer>"], seed=BASE_SEED), use_tqdm=True)
    rows = []
    for q, out_obj in zip(ids, outs):
        seq = out_obj.outputs[0]
        prop = seq.text.split("</answer>", 1)[0].strip()[:MAX_ANSWER_CHARS]
        matched = bool(prop) and proposal_matched(prop, ev_map[q])
        rows.append({
            "qid": q,
            "depth": equal3_map[q]["depth"],
            "dataset": equal3_map[q]["dataset"],
            "hop": equal3_map[q]["hop"],
            "std_new_count": equal3_map[q]["std_new_count"],
            "equal3_new_count": 3,
            "proposal": prop,
            "proposal_matched": matched,
            "answer": prop if matched else cp[q]["answer"],
            "prompt_tokens": len(out_obj.prompt_token_ids),
            "generated_tokens": len(seq.token_ids),
            "passages": equal3_map[q]["passages"],
        })
    write_jsonl(out_path, rows)
    write_json(out_dir / "session.json", {"n": len(ids), "seconds": round(time.monotonic() - t0, 2), "gpu": gpu_idx})
    return {r["qid"]: r for r in rows}


def analyze(runs: Path, out_dir: Path) -> dict:
    src = runs / "action_validation"
    cp = load_records(src / "checkpoints.jsonl")
    pr = load_records(src / "predictions.jsonl")
    rr = load_records(src / "reread.jsonl")
    rt = load_records(src / "retrieve.jsonl")
    eq3 = load_records(out_dir / "equal3_reviews.jsonl")
    groups = input_groups(cp)

    d0_ids = sorted(q for q, g in groups.items() if g == "zero_unmatched" and q in rt)
    searched_ids = sorted(eq3)

    # Check reproducibility on the subset where std_new_count == 3 (exact same 3 passages!)
    same3 = [q for q in searched_ids if eq3[q]["std_new_count"] == 3 and [p["pid"] for p in eq3[q]["passages"]] == [p["pid"] for p in rt[q]["passages"]]]
    same3_agree = sum(eq3[q]["proposal"] == rt[q]["proposal"] for q in same3)

    def eval_subset(sub_ids: list[str], use_eq3: bool) -> dict:
        if not sub_ids:
            return {}
        strata = datasets(pr, sub_ids)
        n_w = sum(1 - int(exact_match(cp[q]["answer"], pr[q]["golden_answers"])) for q in sub_ids)
        n_c = sum(int(exact_match(cp[q]["answer"], pr[q]["golden_answers"])) for q in sub_ids)

        # Gold-in-new stats
        gold_std = fmean(float(gold_in_passages([p for p in rt[q]["passages"] if p["pid"] not in {x["pid"] for x in cp[q]["passages"]}], pr[q]["golden_answers"])) for q in sub_ids)
        gold_eq3 = fmean(float(gold_in_passages(eq3[q]["passages"], pr[q]["golden_answers"])) for q in sub_ids) if use_eq3 else gold_std

        rules_res = {}
        for rule in ("lexical", "permissive"):
            d_rr, d_std, d_eq3 = {}, {}, {}
            fx_std = bk_std = fx_eq = bk_eq = 0
            for q in sub_ids:
                golds = pr[q]["golden_answers"]
                draft = cp[q]["answer"]
                e0 = int(exact_match(draft, golds))
                # Reread
                p_rr = rr[q]["proposal"].strip()[:MAX_ANSWER_CHARS]
                ok_rr = rr[q]["proposal_matched"] if rule == "lexical" else (p_rr.lower() not in {"", "unknown"})
                ans_rr = p_rr if ok_rr else draft
                d_rr[q] = float(token_f1(ans_rr, golds)) - float(pr[q]["f1"])
                # Standard top-3 Retrieve
                p_st = rt[q]["proposal"].strip()[:MAX_ANSWER_CHARS]
                ok_st = rt[q]["proposal_matched"] if rule == "lexical" else (p_st.lower() not in {"", "unknown"})
                ans_st = p_st if ok_st else draft
                d_std[q] = float(token_f1(ans_st, golds)) - float(pr[q]["f1"])
                e1_st = int(exact_match(ans_st, golds))
                fx_std += int(e0 == 0 and e1_st == 1)
                bk_std += int(e0 == 1 and e1_st == 0)
                # Equal-3 Retrieve
                if use_eq3:
                    p_eq = eq3[q]["proposal"].strip()[:MAX_ANSWER_CHARS]
                    ok_eq = eq3[q]["proposal_matched"] if rule == "lexical" else (p_eq.lower() not in {"", "unknown"})
                    ans_eq = p_eq if ok_eq else draft
                    d_eq3[q] = float(token_f1(ans_eq, golds)) - float(pr[q]["f1"])
                    e1_eq = int(exact_match(ans_eq, golds))
                    fx_eq += int(e0 == 0 and e1_eq == 1)
                    bk_eq += int(e0 == 1 and e1_eq == 0)
                else:
                    d_eq3[q] = d_std[q]
                    fx_eq, bk_eq = fx_std, bk_std

            vecs = {
                "std_t_minus_k": d_std,
                "std_t_minus_r": {q: d_std[q] - d_rr[q] for q in sub_ids},
                "eq3_t_minus_k": d_eq3,
                "eq3_t_minus_r": {q: d_eq3[q] - d_rr[q] for q in sub_ids},
                "eq3_minus_std": {q: d_eq3[q] - d_std[q] for q in sub_ids},
            }
            eff = paired_effects(vecs, strata)
            rules_res[rule] = {
                "contrasts": eff,
                "std_fb": {"fix": fx_std, "break": bk_std, "fixW": fx_std / max(1, n_w), "brkC": bk_std / max(1, n_c)},
                "eq3_fb": {"fix": fx_eq, "break": bk_eq, "fixW": fx_eq / max(1, n_w), "brkC": bk_eq / max(1, n_c)},
                "mean_df1_per_review_std": fmean(d_std.values()),
                "mean_df1_per_review_eq3": fmean(d_eq3.values()),
            }
        return {
            "n": len(sub_ids), "init_wrong": n_w, "init_correct": n_c,
            "mean_std_new": fmean(eq3[q]["std_new_count"] for q in sub_ids) if use_eq3 else 3.0,
            "mean_eq3_new": 3.0,
            "gold_in_new_std": gold_std,
            "gold_in_new_eq3": gold_eq3,
            "rules": rules_res,
        }

    def bucket_ids(ids: list[str], depth_fn, hop_filter: str) -> list[str]:
        return [q for q in ids if depth_fn(cp[q]["usage"]["retrieval_calls"]) and (hop_filter == "all" or hop(pr[q]["dataset"]) == hop_filter)]

    slices = {}
    for h in ("all", "single", "multi"):
        slices[f"{h}_d0"] = eval_subset(bucket_ids(d0_ids, lambda d: d == 0, h), use_eq3=False)
        slices[f"{h}_dge1"] = eval_subset(bucket_ids(searched_ids, lambda d: d >= 1, h), use_eq3=True)
        slices[f"{h}_d1"] = eval_subset(bucket_ids(searched_ids, lambda d: d == 1, h), use_eq3=True)
        slices[f"{h}_d2"] = eval_subset(bucket_ids(searched_ids, lambda d: d == 2, h), use_eq3=True)
        slices[f"{h}_d3+"] = eval_subset(bucket_ids(searched_ids, lambda d: d >= 3, h), use_eq3=True)

    # Also isolate the 186 stops that got <3 unseen passages originally (the strictly topped-up subset!)
    topped_ids = [q for q in searched_ids if eq3[q]["std_new_count"] < 3]
    zero_new_ids = [q for q in searched_ids if eq3[q]["std_new_count"] == 0]
    slices["topped_up_lt3"] = eval_subset(topped_ids, use_eq3=True)
    slices["originally_0new"] = eval_subset(zero_new_ids, use_eq3=True)

    return {
        "cohort": "New validation Qwen3-8B (2,700 total; 715 zero_unmatched + 317 searched_unmatched)",
        "same3_repro_check": {"n": len(same3), "exact_proposal_agree": same3_agree},
        "slices": slices,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "eval_runs/par_acl2027")
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--output", type=Path, default=HERE / "eval_runs/par_acl2027/equal_unseen_newval")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    configure_offline_environment(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        eq3_map = retrieve_unseen_3(args.runs, args.assets, args.output, device=f"cuda:{args.gpu}")
        decode_equal3(args.runs, args.model, args.output, eq3_map, gpu_idx=args.gpu)

    rep = analyze(args.runs, args.output)
    write_json(args.output / "analysis.json", rep)

    print(f"\n=== EQUAL-3 UNSEEN PASSAGE CONTROL (New val. Qwen3-8B) ===")
    print("Same-3 repro:", rep["same3_repro_check"])
    for rule in ("lexical", "permissive"):
        print(f"\n--- Rule: {rule} ---")
        for key in ("all_d0", "all_dge1", "all_d1", "all_d2", "all_d3+", "single_d0", "single_dge1", "single_d1", "multi_d0", "multi_dge1", "topped_up_lt3", "originally_0new"):
            s = rep["slices"].get(key)
            if not s:
                continue
            r = s["rules"][rule]
            c = r["contrasts"]
            def f(k):
                e = c[k]
                return f"{100*e['estimate']:+.2f}[{100*e['ci95'][0]:+.2f},{100*e['ci95'][1]:+.2f}]"
            print(
                f"  {key:15s} n={s['n']:3d} stdNew={s['mean_std_new']:.2f} gold={100*s['gold_in_new_std']:4.1f}->{100*s['gold_in_new_eq3']:4.1f}% | "
                f"Std T-R={f('std_t_minus_r'):20s} ({r['std_fb']['fix']}/{r['std_fb']['break']}) | "
                f"Eq3 T-R={f('eq3_t_minus_r'):20s} ({r['eq3_fb']['fix']}/{r['eq3_fb']['break']}) | "
                f"Eq3-Std={f('eq3_minus_std')} | perRev={100*r['mean_df1_per_review_eq3']:+5.2f}"
            )
    os._exit(0)


if __name__ == "__main__":
    main()
