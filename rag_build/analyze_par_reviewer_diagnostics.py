"""Deterministic CPU diagnostics addressing ARR review: reviewer x action DiD, full-2000 depth-0 deployable replay, reselection bootstrap & LOBO, and Table 8 dual break rates."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_layer_b import post_retrieval_feature_map, predict_ridge_post
from analyze_par_matched_budgets import LEXICAL_TIE_SEED, MODEL_DIRS, apportion
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from analyze_par_submission import QUESTION_QUERY
from par_budget_study import load_records
from rag_env.scoring import exact_match
from run_par_action_validation import PRIMARY, allocations, input_groups
from run_par_repeated_e2e_runs import fit_locked_models

BOOTSTRAP_DRAWS = 10_000
BOOTSTRAP_SEED = 2027


def _bootstrap_reselection(
    all_qids: list[str],
    ds_map: dict[str, str],
    forced_map: dict[str, bool],
    unmatched_map: dict[str, bool],
    eligible_set: set[str],
    rr_delta: dict[str, float],
    rt_delta: dict[str, float],
    review_percent: int = 10,
    draws: int = BOOTSTRAP_DRAWS,
    seed: int = BOOTSTRAP_SEED,
) -> dict:
    """Dataset-stratified bootstrap that re-apportions and re-selects 10% lexical-priority seats inside each draw."""
    by_ds = defaultdict(list)
    for q in all_qids:
        by_ds[ds_map[q]].append(q)
    ds_names = sorted(by_ds)
    n_total = len(all_qids)
    ds_counts = {ds: len(by_ds[ds]) for ds in ds_names}
    ds_quotas = apportion((n_total * review_percent + 50) // 100, ds_counts)

    # Precompute per-dataset arrays sorted in deterministic tie-break order
    # Priority key: (not unmatched, hash(seed/q), q)
    ds_arrays = {}
    for ds in ds_names:
        qs = sorted(by_ds[ds])
        rank_keys = [
            (0 if unmatched_map.get(q, False) else 1,
             hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest(), q)
            for q in qs
        ]
        # Map each q to an integer rank so sorting a resampled draw is fast
        order_idx = {q: r for r, (_, _, q) in enumerate(sorted(rank_keys))}
        ds_arrays[ds] = {
            "n": len(qs),
            "quota": ds_quotas[ds],
            "elig": np.array([1 if q in eligible_set else 0 for q in qs], dtype=np.int8),
            "forced": np.array([1 if forced_map[q] else 0 for q in qs], dtype=np.int8),
            "rank": np.array([order_idx[q] for q in qs], dtype=np.int32),
            "rr": np.array([rr_delta.get(q, 0.0) for q in qs], dtype=np.float64),
            "rt": np.array([rt_delta.get(q, 0.0) for q in qs], dtype=np.float64),
        }

    # Exact point estimate using the same largest-remainder selection
    def eval_sample(indices_by_ds):
        sum_tr = 0.0
        sum_tk = 0.0
        sum_rk = 0.0
        for ds in ds_names:
            arr = ds_arrays[ds]
            idx = indices_by_ds[ds]
            n_ds = arr["n"]
            quota = arr["quota"]
            elig = arr["elig"][idx]
            forced = arr["forced"][idx]
            ranks = arr["rank"][idx]
            rr = arr["rr"][idx]
            rt = arr["rt"][idx]

            e_false = np.flatnonzero((elig == 1) & (forced == 0))
            e_true = np.flatnonzero((elig == 1) & (forced == 1))
            n_f, n_t = len(e_false), len(e_true)
            tot_e = n_f + n_t
            if tot_e == 0 or quota == 0:
                continue
            q_eff = min(quota, tot_e)
            # Largest remainder for 2 strata (False, True)
            raw_f = q_eff * n_f / tot_e
            q_f = int(raw_f)
            q_t = int(q_eff * n_t / tot_e)
            rem = q_eff - (q_f + q_t)
            if rem == 1:
                if (raw_f - q_f) >= ((q_eff * n_t / tot_e) - q_t):
                    q_f += 1
                else:
                    q_t += 1
            q_f = min(q_f, n_f)
            q_t = min(q_t, n_t)

            ds_rr = 0.0
            ds_rt = 0.0
            if q_f > 0:
                if q_f < n_f:
                    sel = e_false[np.argpartition(ranks[e_false], q_f - 1)[:q_f]]
                else:
                    sel = e_false
                ds_rr += rr[sel].sum()
                ds_rt += rt[sel].sum()
            if q_t > 0:
                if q_t < n_t:
                    sel = e_true[np.argpartition(ranks[e_true], q_t - 1)[:q_t]]
                else:
                    sel = e_true
                ds_rr += rr[sel].sum()
                ds_rt += rt[sel].sum()
            sum_rk += ds_rr / n_ds
            sum_tk += ds_rt / n_ds
            sum_tr += (ds_rt - ds_rr) / n_ds
        k = len(ds_names)
        return sum_rk / k, sum_tk / k, sum_tr / k

    point_idx = {ds: np.arange(ds_arrays[ds]["n"], dtype=np.int32) for ds in ds_names}
    pt_rk, pt_tk, pt_tr = eval_sample(point_idx)

    # Also compute exact per-dataset and leave-one-benchmark-out (LOBO) contributions
    per_ds = {}
    for ds in ds_names:
        arr = ds_arrays[ds]
        quota = arr["quota"]
        elig = arr["elig"]
        forced = arr["forced"]
        ranks = arr["rank"]
        e_false = np.flatnonzero((elig == 1) & (forced == 0))
        e_true = np.flatnonzero((elig == 1) & (forced == 1))
        tot_e = len(e_false) + len(e_true)
        q_map = apportion(min(quota, tot_e), {False: len(e_false), True: len(e_true)}) if tot_e else {False: 0, True: 0}
        sel_all = []
        if q_map[False] > 0:
            sel_all.append(e_false[np.argsort(ranks[e_false])[:q_map[False]]])
        if q_map[True] > 0:
            sel_all.append(e_true[np.argsort(ranks[e_true])[:q_map[True]]])
        sel = np.concatenate(sel_all) if sel_all else np.array([], dtype=np.int64)
        ds_rk = float(arr["rr"][sel].sum() / arr["n"]) if len(sel) else 0.0
        ds_tk = float(arr["rt"][sel].sum() / arr["n"]) if len(sel) else 0.0
        per_ds[ds] = {"r_minus_k": ds_rk, "t_minus_k": ds_tk, "t_minus_r": ds_tk - ds_rk, "selected": int(len(sel))}

    lobo = {}
    for drop in ds_names:
        kept = [d for d in ds_names if d != drop]
        lobo[drop] = {
            "r_minus_k": sum(per_ds[d]["r_minus_k"] for d in kept) / len(kept),
            "t_minus_k": sum(per_ds[d]["t_minus_k"] for d in kept) / len(kept),
            "t_minus_r": sum(per_ds[d]["t_minus_r"] for d in kept) / len(kept),
        }

    rng = np.random.default_rng(seed)
    rk_draws = np.empty(draws, dtype=np.float64)
    tk_draws = np.empty(draws, dtype=np.float64)
    tr_draws = np.empty(draws, dtype=np.float64)
    for b in range(draws):
        idx_b = {ds: rng.integers(0, ds_arrays[ds]["n"], size=ds_arrays[ds]["n"]) for ds in ds_names}
        rk_draws[b], tk_draws[b], tr_draws[b] = eval_sample(idx_b)

    def ci(est, arr):
        lo, hi = np.quantile(arr, [0.025, 0.975])
        return {"estimate": float(est), "ci95": [float(lo), float(hi)]}

    return {
        "reselection_ci": {
            "reread_minus_keep": ci(pt_rk, rk_draws),
            "retrieve_minus_keep": ci(pt_tk, tk_draws),
            "retrieve_minus_reread": ci(pt_tr, tr_draws),
        },
        "per_benchmark": per_ds,
        "lobo": lobo,
        "lobo_range": {
            "t_minus_r": [min(v["t_minus_r"] for v in lobo.values()), max(v["t_minus_r"] for v in lobo.values())],
            "t_minus_k": [min(v["t_minus_k"] for v in lobo.values()), max(v["t_minus_k"] for v in lobo.values())],
        },
    }


def analyze_reviewer_interaction(runs: Path) -> dict:
    ext_dir = runs / "search_r1_independent"
    self_dir = runs / "search_r1_self_review"

    ext_cp = load_records(ext_dir / "checkpoints.jsonl")
    ext_pr = load_records(ext_dir / "predictions.jsonl")
    ext_rr = load_records(ext_dir / "reread.jsonl")
    ext_rt = load_records(ext_dir / "retrieve.jsonl")

    self_cp = load_records(self_dir / "checkpoints.jsonl")
    self_rr = load_records(self_dir / "reread.jsonl")
    self_rt = load_records(self_dir / "retrieve.jsonl")

    base_dir = runs / "search_r1_qwen25_base_review"
    has_base = (base_dir / "reread.jsonl").is_file() and (base_dir / "retrieve.jsonl").is_file()
    base_rr = load_records(base_dir / "reread.jsonl") if has_base else None
    base_rt = load_records(base_dir / "retrieve.jsonl") if has_base else None

    # Comparability checks
    same_qids = set(ext_rr) == set(self_rr) == set(ext_rt) == set(self_rt)
    same_drafts = all(ext_cp[q]["answer"] == self_cp[q]["answer"] for q in ext_rr)
    same_passages = all(
        [p["pid"] for p in ext_rt[q]["passages"]] == [p["pid"] for p in self_rt[q]["passages"]]
        for q in ext_rt
    )
    if has_base:
        same_qids = same_qids and (set(ext_rr) == set(base_rr) == set(base_rt))
        same_passages = same_passages and all(
            [p["pid"] for p in ext_rt[q]["passages"]] == [p["pid"] for p in base_rt[q]["passages"]]
            for q in ext_rt
        )
    assert same_qids and same_drafts and same_passages, (same_qids, same_drafts, same_passages)

    s_ext_rr = score_answers(ext_pr, ext_rr, use_lexical=True)
    s_ext_rt = score_answers(ext_pr, ext_rt, use_lexical=True)
    s_self_rr = score_answers(ext_pr, self_rr, use_lexical=True)
    s_self_rt = score_answers(ext_pr, self_rt, use_lexical=True)
    s_base_rr = score_answers(ext_pr, base_rr, use_lexical=True) if has_base else None
    s_base_rt = score_answers(ext_pr, base_rt, use_lexical=True) if has_base else None

    groups = input_groups(ext_cp)
    alloc = allocations(ext_cp, ext_pr, all_eligible=True)
    fixed_set = set(alloc["lexical"])
    all_qids = sorted(ext_pr)
    elig_qids = sorted(ext_rr)

    def summarize_subset(name: str, qids: list[str], *, fixed_mask: set[str] | None = None) -> dict:
        strata = datasets(ext_pr, qids)
        def get_delta(sc, q):
            if fixed_mask is not None and q not in fixed_mask:
                return 0.0
            return sc[q]["f1"]

        vecs = {
            "ext_r_minus_k": {q: get_delta(s_ext_rr, q) for q in qids},
            "ext_t_minus_k": {q: get_delta(s_ext_rt, q) for q in qids},
            "ext_t_minus_r": {q: get_delta(s_ext_rt, q) - get_delta(s_ext_rr, q) for q in qids},
            "self_r_minus_k": {q: get_delta(s_self_rr, q) for q in qids},
            "self_t_minus_k": {q: get_delta(s_self_rt, q) for q in qids},
            "self_t_minus_r": {q: get_delta(s_self_rt, q) - get_delta(s_self_rr, q) for q in qids},
            "did_t_minus_r": {
                q: (get_delta(s_ext_rt, q) - get_delta(s_ext_rr, q)) - (get_delta(s_self_rt, q) - get_delta(s_self_rr, q))
                for q in qids
            },
            "did_t_minus_k": {
                q: get_delta(s_ext_rt, q) - get_delta(s_self_rt, q)
                for q in qids
            },
            "did_r_minus_k": {
                q: get_delta(s_ext_rr, q) - get_delta(s_self_rr, q)
                for q in qids
            },
        }
        if has_base:
            vecs.update({
                "base_r_minus_k": {q: get_delta(s_base_rr, q) for q in qids},
                "base_t_minus_k": {q: get_delta(s_base_rt, q) for q in qids},
                "base_t_minus_r": {q: get_delta(s_base_rt, q) - get_delta(s_base_rr, q) for q in qids},
                "did_base_minus_self_tr": {
                    q: (get_delta(s_base_rt, q) - get_delta(s_base_rr, q)) - (get_delta(s_self_rt, q) - get_delta(s_self_rr, q))
                    for q in qids
                },
                "did_ext_minus_base_tr": {
                    q: (get_delta(s_ext_rt, q) - get_delta(s_ext_rr, q)) - (get_delta(s_base_rt, q) - get_delta(s_base_rr, q))
                    for q in qids
                },
                "did_base_minus_self_rk": {
                    q: get_delta(s_base_rr, q) - get_delta(s_self_rr, q)
                    for q in qids
                },
                "did_ext_minus_base_rk": {
                    q: get_delta(s_ext_rr, q) - get_delta(s_base_rr, q)
                    for q in qids
                },
                "did_base_minus_self_tk": {
                    q: get_delta(s_base_rt, q) - get_delta(s_self_rt, q)
                    for q in qids
                },
                "did_ext_minus_base_tk": {
                    q: get_delta(s_ext_rt, q) - get_delta(s_base_rt, q)
                    for q in qids
                },
            })
        effects = paired_effects(vecs, strata)
        active = sorted(fixed_mask) if fixed_mask is not None else qids
        arm_pairs = [
            ("ext_reread", s_ext_rr), ("ext_retrieve", s_ext_rt),
            ("self_reread", s_self_rr), ("self_retrieve", s_self_rt),
        ]
        if has_base:
            arm_pairs.extend([("base_reread", s_base_rr), ("base_retrieve", s_base_rt)])
        trans = {
            arm_name: {
                "em_fix": sum(sc[q]["em_fix"] for q in active),
                "em_break": sum(sc[q]["em_break"] for q in active),
            }
            for arm_name, sc in arm_pairs
        }
        return {
            "n_denominator": len(qids),
            "n_reviewed": len(active),
            "contrasts": effects,
            "transitions": trans,
        }

    subsets = {
        "all_eligible": summarize_subset("all_eligible", elig_qids),
        "zero_search": summarize_subset("zero_search", [q for q in elig_qids if groups[q].startswith("zero_")]),
        "prior_unmatched": summarize_subset("prior_unmatched", [q for q in elig_qids if groups[q] == PRIMARY]),
        "prior_matched": summarize_subset("prior_matched", [q for q in elig_qids if groups[q] == "searched_matched"]),
        "fixed_10": summarize_subset("fixed_10", all_qids, fixed_mask=fixed_set),
    }

    return {
        "comparability": {
            "identical_qids": same_qids,
            "identical_drafts": same_drafts,
            "identical_retrieved_passages": same_passages,
            "n_eligible": len(elig_qids),
            "external_reviewer": "Qwen3-8B (BF16 vLLM, short Show prompt, 32-tok cap)",
            "self_reviewer": "Search-R1 PPO Qwen2.5-7B-Instruct (BF16 vLLM, identical prompt and cap)",
        },
        "subsets": subsets,
    }


def analyze_full_2000_depth0(runs: Path) -> dict:
    s1_plan = json.loads((runs / "reasoning_review_2048/protocol.json").read_text(encoding="utf-8"))
    s2_plan = json.loads((runs / "fresh_cascade_eval/protocol.json").read_text(encoding="utf-8"))
    all_2000 = s1_plan["question_ids"] + s2_plan["question_ids"]
    assert len(all_2000) == 2000 and len(set(all_2000)) == 2000

    conf_dir = runs / "routing_study/confirmation/Qwen3-8B"
    cp = load_records(conf_dir / "checkpoints.jsonl")
    pr = load_records(conf_dir / "predictions.jsonl")

    d0_dir = runs / "depth0_branch_control"
    d0_plan = json.loads((d0_dir / "protocol.json").read_text(encoding="utf-8"))
    d0_ids = set(d0_plan["question_ids"])
    assert d0_ids == {q for q in all_2000 if cp[q]["usage"]["retrieval_calls"] == 0}

    arms_data = {
        "pre_forced_searchr1": load_records(d0_dir / "pre_forced_searchr1.jsonl"),
        "post_q_show_short": load_records(d0_dir / "short_q_show.jsonl"),
        "post_q_hide_thinking": load_records(d0_dir / "thinking_q_hide.jsonl"),
        "post_q_show_thinking": load_records(d0_dir / "thinking_q_show.jsonl"),
    }

    strata_2000 = datasets(pr, all_2000)
    strata_558 = datasets(pr, sorted(d0_ids))
    d0_correct = sum(int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in d0_ids)
    all_correct = sum(int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in all_2000)

    def f1_delta_map(arm_key: str | None) -> dict[str, float]:
        out = {}
        for q in all_2000:
            if arm_key is None or q not in d0_ids:
                out[q] = 0.0
            else:
                row = arms_data[arm_key][q]
                out[q] = float(row["f1"]) - float(pr[q]["f1"])
        return out

    d_sr1 = f1_delta_map("pre_forced_searchr1")
    d_short = f1_delta_map("post_q_show_short")
    d_hide = f1_delta_map("post_q_hide_thinking")
    d_show = f1_delta_map("post_q_show_thinking")

    vecs_2000 = {
        "pre_forced_searchr1": d_sr1,
        "post_q_show_short": d_short,
        "post_q_hide_thinking": d_hide,
        "post_q_show_thinking": d_show,
        "post_show_think_minus_sr1": {q: d_show[q] - d_sr1[q] for q in all_2000},
        "post_show_short_minus_sr1": {q: d_short[q] - d_sr1[q] for q in all_2000},
        "post_hide_think_minus_sr1": {q: d_hide[q] - d_sr1[q] for q in all_2000},
    }
    vecs_558 = {k: {q: v[q] for q in d0_ids} for k, v in vecs_2000.items()}

    eff_2000 = paired_effects(vecs_2000, strata_2000)
    eff_558 = paired_effects(vecs_558, strata_558)

    # Full E2E costs across all 2,000 questions (including initial trajectories!)
    base_calls = sum(cp[q]["usage"]["llm_calls"] for q in all_2000)
    base_rets = sum(cp[q]["usage"]["retrieval_calls"] for q in all_2000)
    base_gen = sum(cp[q]["usage"]["generated_tokens"] for q in all_2000)
    d0_init_calls = sum(cp[q]["usage"]["llm_calls"] for q in d0_ids)
    d0_init_gen = sum(cp[q]["usage"]["generated_tokens"] for q in d0_ids)

    policies_2000 = {
        "keep": {
            "delta_macro_f1": {"estimate": 0.0, "ci95": [0.0, 0.0]},
            "em_fix": 0, "em_break": 0, "net_em": 0,
            "brk_per_1k": 0.0, "break_rate_reviewed": 0.0,
            "e2e_calls_per_q": base_calls / 2000.0,
            "e2e_rets_per_q": base_rets / 2000.0,
            "e2e_gen_tok_per_q": base_gen / 2000.0,
            "e2e_gen_tok_per_q_preclassified": base_gen / 2000.0,
        }
    }

    for key in ("pre_forced_searchr1", "post_q_show_short", "post_q_hide_thinking", "post_q_show_thinking"):
        arm = arms_data[key]
        fx = bk = 0
        arm_calls = arm_gen = 0
        for q in d0_ids:
            e0 = int(exact_match(pr[q]["answer"], pr[q]["golden_answers"]))
            e1 = int(exact_match(arm[q]["answer"], pr[q]["golden_answers"]))
            if e0 == 0 and e1 == 1:
                fx += 1
            elif e0 == 1 and e1 == 0:
                bk += 1
            arm_calls += int(arm[q].get("llm_calls", 1))
            arm_gen += int(arm[q]["generated_tokens"])
        # For runtime depth-0 intercept: step-1 attempt already occurred (base_calls + arm_calls, base_gen + arm_gen)
        # For pre-classified branch (pre_forced_searchr1 only): replaces d0 initial draft (base_gen - d0_init_gen + arm_gen)
        is_pre = (key == "pre_forced_searchr1")
        e2e_runtime_calls = (base_calls + arm_calls) / 2000.0
        e2e_runtime_gen = (base_gen + arm_gen) / 2000.0
        e2e_preclass_calls = (base_calls - d0_init_calls + arm_calls) / 2000.0 if is_pre else e2e_runtime_calls
        e2e_preclass_gen = (base_gen - d0_init_gen + arm_gen) / 2000.0 if is_pre else e2e_runtime_gen
        policies_2000[key] = {
            "delta_macro_f1": eff_2000[key],
            "delta_macro_f1_558": eff_558[key],
            "em_fix": fx, "em_break": bk, "net_em": fx - bk,
            "brk_per_1k": 1000.0 * bk / 2000.0,
            "break_rate_reviewed": bk / d0_correct if d0_correct else 0.0,
            "e2e_calls_per_q": e2e_runtime_calls,
            "e2e_calls_per_q_preclassified": e2e_preclass_calls,
            "e2e_rets_per_q": (base_rets + len(d0_ids)) / 2000.0,
            "e2e_gen_tok_per_q": e2e_runtime_gen,
            "e2e_gen_tok_per_q_preclassified": e2e_preclass_gen,
        }

    return {
        "questions": 2000,
        "depth0_count": len(d0_ids),
        "depth_ge1_count": 2000 - len(d0_ids),
        "depth0_init_correct": d0_correct,
        "cohort_init_correct": all_correct,
        "policies": policies_2000,
        "contrasts_2000": {k: eff_2000[k] for k in ("post_show_think_minus_sr1", "post_show_short_minus_sr1", "post_hide_think_minus_sr1")},
        "contrasts_558": {k: eff_558[k] for k in ("post_show_think_minus_sr1", "post_show_short_minus_sr1", "post_hide_think_minus_sr1")},
    }


def analyze_routing_sensitivity(native: Path, runs: Path) -> dict:
    out = {}

    # 1. Original Qwen & Original Llama
    for key, folder in MODEL_DIRS.items():
        states = load_records(native / folder / "checkpoints.jsonl")
        preds = load_records(native / folder / "predictions.jsonl")
        rr = load_records(runs / "evidence_ablation" / folder / "no_probe.jsonl")
        rt = load_records(runs / "query_only" / folder / "question_only.jsonl")
        groups = input_groups(states)
        s_rr = score_answers(preds, rr, use_lexical=True)
        s_rt = score_answers(preds, rt, use_lexical=True)
        all_qids = sorted(preds)
        out[f"original_{key}"] = _bootstrap_reselection(
            all_qids,
            {q: preds[q]["dataset"] for q in all_qids},
            {q: bool(states[q]["forced"]) for q in all_qids},
            {q: groups.get(q, "").endswith("_unmatched") for q in all_qids},
            set(groups),
            {q: s_rr[q]["f1"] for q in s_rr},
            {q: s_rt[q]["f1"] for q in s_rt},
        )

    # 2. New Qwen (2,700) & PPO Search-R1 (1,800, external & self-review)
    for label, dirname in (
        ("new_qwen", "action_validation"),
        ("ppo_external", "search_r1_independent"),
        ("ppo_self", "search_r1_self_review"),
    ):
        src = runs / dirname
        states = load_records(src / "checkpoints.jsonl")
        preds = load_records(src / "predictions.jsonl")
        rr = load_records(src / "reread.jsonl")
        rt = load_records(src / "retrieve.jsonl")
        groups = input_groups(states)
        s_rr = score_answers(preds, rr, use_lexical=True)
        s_rt = score_answers(preds, rt, use_lexical=True)
        all_qids = sorted(preds)
        out[label] = _bootstrap_reselection(
            all_qids,
            {q: preds[q]["dataset"] for q in all_qids},
            {q: bool(states[q]["forced"]) for q in all_qids},
            {q: groups.get(q, "").endswith("_unmatched") for q in all_qids},
            set(groups),
            {q: s_rr[q]["f1"] for q in s_rr},
            {q: s_rt[q]["f1"] for q in s_rt},
        )
    return out


def analyze_table8_dual_breaks(runs: Path) -> dict:
    res = {}
    # New Qwen (2,700)
    ra = json.loads((runs / "review_allocation/analysis.json").read_text(encoding="utf-8"))
    q_preds = load_records(runs / "action_validation/predictions.jsonl")
    q_res = {}
    for pk, pv in ra["disjoint_capped_policies"]["results"].items():
        rev_ids = pv["ids"]["reread"] + pv["ids"]["retrieve"]
        rev_corr = sum(int(exact_match(q_preds[q]["answer"], q_preds[q]["golden_answers"])) for q in rev_ids)
        bk = pv["fix_break"]["em_break"]
        q_res[pk] = {
            "reviewed": len(rev_ids),
            "reviewed_correct": rev_corr,
            "em_break": bk,
            "brk_per_1k": 1000.0 * bk / len(q_preds),
            "break_rate_reviewed": bk / rev_corr if rev_corr else 0.0,
        }
    res["new_qwen"] = q_res

    # PPO Search-R1 (1,800)
    tr = json.loads((runs / "trained_robustness/analysis.json").read_text(encoding="utf-8"))
    p_preds = load_records(runs / "search_r1_independent/predictions.jsonl")
    p_res = {}
    for pk, pv in tr["policy_replay"]["results"].items():
        rev_ids = pv["ids"]["reread"] + pv["ids"]["retrieve"]
        rev_corr = sum(int(exact_match(p_preds[q]["answer"], p_preds[q]["golden_answers"])) for q in rev_ids)
        bk = pv["fix_break"]["em_break"]
        p_res[pk] = {
            "reviewed": len(rev_ids),
            "reviewed_correct": rev_corr,
            "em_break": bk,
            "brk_per_1k": 1000.0 * bk / len(p_preds),
            "break_rate_reviewed": bk / rev_corr if rev_corr else 0.0,
        }
    res["ppo_search_r1"] = p_res
    return res


def analyze_fixed_seat_allocation(native: Path, runs: Path) -> dict:
    """Compare Zero-search-first Retrieve (Policy A) vs. Prior-search-first Retrieve (Policy B) on the EXACT SAME 10% selected seats."""
    cohorts_spec = [
        ("new_qwen", runs / "action_validation", "reread.jsonl", "retrieve.jsonl", False),
        ("original_qwen", native / MODEL_DIRS["qwen"], runs / "evidence_ablation" / MODEL_DIRS["qwen"] / "no_probe.jsonl",
         runs / "query_only" / MODEL_DIRS["qwen"] / "question_only.jsonl", True),
        ("original_llama", native / MODEL_DIRS["llama"], runs / "evidence_ablation" / MODEL_DIRS["llama"] / "no_probe.jsonl",
         runs / "query_only" / MODEL_DIRS["llama"] / "question_only.jsonl", True),
        ("ppo_external", runs / "search_r1_independent", "reread.jsonl", "retrieve.jsonl", True),
    ]
    out = {}
    for label, src_dir, rr_rel, rt_rel, all_elig_flag in cohorts_spec:
        states = load_records(src_dir / "checkpoints.jsonl")
        preds = load_records(src_dir / "predictions.jsonl")
        rr_path = rr_rel if isinstance(rr_rel, Path) else (src_dir / rr_rel)
        rt_path = rt_rel if isinstance(rt_rel, Path) else (src_dir / rt_rel)
        rr = load_records(rr_path)
        rt = load_records(rt_path)
        s_rr = score_answers(preds, rr, use_lexical=True)
        s_rt = score_answers(preds, rt, use_lexical=True)

        chosen = allocations(states, preds, all_eligible=all_elig_flag)["lexical"]
        n_total = len(preds)
        ret_total = (5 * n_total + 50) // 100
        cell_seats = Counter((preds[q]["dataset"], bool(states[q]["forced"])) for q in chosen)
        ret_quotas = apportion(ret_total, cell_seats)

        by_cell = defaultdict(list)
        for q in chosen:
            by_cell[preds[q]["dataset"], bool(states[q]["forced"])].append(q)

        depth = {q: states[q]["usage"]["retrieval_calls"] for q in chosen}
        tie = {q: (hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest(), q) for q in chosen}

        pol_picks = {
            "all_reread": {"retrieve": [], "reread": sorted(chosen)},
            "zero_first_retrieve": {"retrieve": [], "reread": []},
            "prior_first_retrieve": {"retrieve": [], "reread": []},
            "all_retrieve": {"retrieve": sorted(chosen), "reread": []},
        }
        for cell, qs in sorted(by_cell.items()):
            k_ret = ret_quotas[cell]
            # Policy A: prefer depth == 0 for Retrieve, spill to depth > 0 if needed
            rk_a = sorted(qs, key=lambda q: (depth[q] > 0, tie[q]))
            pol_picks["zero_first_retrieve"]["retrieve"].extend(rk_a[:k_ret])
            pol_picks["zero_first_retrieve"]["reread"].extend(rk_a[k_ret:])
            # Policy B: prefer depth > 0 for Retrieve, spill to depth == 0 if needed
            rk_b = sorted(qs, key=lambda q: (depth[q] == 0, tie[q]))
            pol_picks["prior_first_retrieve"]["retrieve"].extend(rk_b[:k_ret])
            pol_picks["prior_first_retrieve"]["reread"].extend(rk_b[k_ret:])

        for pk in ("zero_first_retrieve", "prior_first_retrieve"):
            pol_picks[pk] = {arm: sorted(ids) for arm, ids in pol_picks[pk].items()}
            assert set(pol_picks[pk]["retrieve"] + pol_picks[pk]["reread"]) == set(chosen)
            assert len(pol_picks[pk]["retrieve"]) == ret_total

        all_qids = sorted(preds)
        strata = datasets(preds, all_qids)
        rev_corr = sum(int(exact_match(preds[q]["answer"], preds[q]["golden_answers"])) for q in chosen)

        deltas = {}
        pol_summary = {}
        for pk, picks in pol_picks.items():
            vec = {}
            fx = bk = in_tok = out_tok = 0
            for q in picks["retrieve"]:
                vec[q] = s_rt[q]["f1"]
                fx += s_rt[q]["em_fix"]
                bk += s_rt[q]["em_break"]
                in_tok += int(rt[q]["prompt_tokens"])
                out_tok += int(rt[q]["generated_tokens"])
            for q in picks["reread"]:
                vec[q] = s_rr[q]["f1"]
                fx += s_rr[q]["em_fix"]
                bk += s_rr[q]["em_break"]
                in_tok += int(rr[q]["prompt_tokens"])
                out_tok += int(rr[q]["generated_tokens"])
            deltas[pk] = {q: vec.get(q, 0.0) for q in all_qids}
            d0_ret = sum(1 for q in picks["retrieve"] if depth[q] == 0)
            d1_ret = len(picks["retrieve"]) - d0_ret
            pol_summary[pk] = {
                "reviewed": len(chosen),
                "retrievals": len(picks["retrieve"]),
                "rereads": len(picks["reread"]),
                "d0_retrievals": d0_ret,
                "prior_retrievals": d1_ret,
                "em_fix": fx,
                "em_break": bk,
                "brk_per_1k": 1000.0 * bk / n_total,
                "break_rate_reviewed": bk / rev_corr if rev_corr else 0.0,
                "prompt_tok_per_q": in_tok / n_total,
                "gen_tok_per_q": out_tok / n_total,
            }

        eff = paired_effects({
            **deltas,
            "zero_minus_prior": {q: deltas["zero_first_retrieve"][q] - deltas["prior_first_retrieve"][q] for q in all_qids},
            "zero_minus_reread": {q: deltas["zero_first_retrieve"][q] - deltas["all_reread"][q] for q in all_qids},
            "all_retrieve_minus_zero": {q: deltas["all_retrieve"][q] - deltas["zero_first_retrieve"][q] for q in all_qids},
        }, strata)
        for pk in pol_summary:
            pol_summary[pk]["delta_macro_f1"] = eff[pk]

        out[label] = {
            "questions": n_total,
            "selected_seats": len(chosen),
            "selected_d0": sum(1 for q in chosen if depth[q] == 0),
            "selected_prior": sum(1 for q in chosen if depth[q] > 0),
            "reviewed_init_correct": rev_corr,
            "retrieval_cap": ret_total,
            "policies": pol_summary,
            "contrasts": {
                "zero_minus_prior": eff["zero_minus_prior"],
                "zero_minus_reread": eff["zero_minus_reread"],
                "all_retrieve_minus_zero": eff["all_retrieve_minus_zero"],
            },
        }
    return out


def analyze_matched_cap_learned_routers(native: Path, runs: Path) -> dict:
    """Directly compare learned Pre-15 Ridge and budget-aligned Capped Post-Lex (probes charged to 5% retrieval cap) on New Qwen & PPO."""
    m_pre15, m_postlex = fit_locked_models(native, runs)
    out = {}
    for label, src, restrict_archived in [
        ("new_qwen", runs / "action_validation", True),
        ("ppo_search_r1", runs / "search_r1_independent", False),
    ]:
        cp = load_records(src / "checkpoints.jsonl")
        pr = load_records(src / "predictions.jsonl")
        rr = load_records(src / "reread.jsonl")
        rt = load_records(src / "retrieve.jsonl")
        groups = input_groups(cp)
        elig_groups = {q: g for q, g in groups.items() if q in rr} if restrict_archived else groups
        elig_ids = sorted(elig_groups)

        dummy_n = {q: {"history": [], QUESTION_QUERY: []} for q in elig_ids}
        dummy_h = {q: 0.0 for q in elig_ids}
        feats = post_retrieval_feature_map(cp, rt, dummy_n, QUESTION_QUERY, dummy_h, elig_ids)
        sc_pre15 = {q: predict_ridge_post(feats[q], m_pre15) for q in elig_ids}
        sc_postlex = {q: predict_ridge_post(feats[q], m_postlex) for q in elig_ids}

        s_rr = score_answers(pr, rr, use_lexical=True)
        s_rt = score_answers(pr, rt, use_lexical=True)
        depth = {q: cp[q]["usage"]["retrieval_calls"] for q in elig_ids}
        matched = {q: elig_groups[q].endswith("_matched") for q in elig_ids}
        tie = {q: (hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest(), q) for q in elig_ids}

        chosen = allocations(cp, pr, all_eligible=True)["lexical"]
        review_budget = Counter((pr[q]["dataset"], cp[q]["forced"]) for q in chosen)
        retrieval_budget = apportion((5 * len(cp) + 50) // 100, review_budget)
        cells = defaultdict(list)
        for q in elig_ids:
            cells[pr[q]["dataset"], cp[q]["forced"]].append(q)

        pols = {}
        for pname in ("pre_lex", "zero_first", "history", "pre15_ridge", "capped_postlex"):
            picks = {"retrieve": [], "reread": [], "probed": []}
            for cell, seats in review_budget.items():
                k_ret = retrieval_budget[cell]
                c_qs = cells[cell]
                if pname == "pre_lex":
                    rk = sorted(c_qs, key=lambda q: (matched[q], tie[q]))
                    retr, rere = rk[:k_ret], rk[k_ret:seats]
                    probed = retr
                elif pname == "zero_first":
                    rk = sorted(c_qs, key=lambda q: (depth[q] > 0, matched[q], tie[q]))
                    retr, rere = rk[:k_ret], rk[k_ret:seats]
                    probed = retr
                elif pname == "history":
                    rk = sorted(c_qs, key=lambda q: (matched[q], depth[q] > 0, tie[q]))
                    retr = rk[:k_ret]
                    rest = sorted(rk[k_ret:], key=lambda q: (not depth[q], not matched[q], -depth[q], tie[q]))
                    rere = rest[:seats - len(retr)]
                    probed = retr
                elif pname == "pre15_ridge":
                    rk = sorted(c_qs, key=lambda q: (-sc_pre15[q], tie[q]))
                    retr, rere = rk[:k_ret], rk[k_ret:seats]
                    probed = retr
                elif pname == "capped_postlex":
                    rk1 = sorted(c_qs, key=lambda q: (matched[q], tie[q]))
                    probed = rk1[:k_ret]
                    retr = [q for q in probed if sc_postlex[q] > 0]
                    rem_pool = [q for q in c_qs if q not in set(retr)]
                    rem_pool.sort(key=lambda q: (-sc_pre15[q], tie[q]))
                    rere = rem_pool[:seats - len(retr)]
                picks["retrieve"].extend(retr)
                picks["reread"].extend(rere)
                picks["probed"].extend(probed)
            pols[pname] = {k: sorted(v) for k, v in picks.items()}
            assert len(pols[pname]["probed"]) == sum(retrieval_budget.values())
            assert len(pols[pname]["retrieve"]) + len(pols[pname]["reread"]) == len(chosen)

        strata = datasets(pr, pr)
        n_total = len(pr)
        deltas = {}
        summary = {}
        for pname, picks in pols.items():
            d = {}
            fx = bk = 0
            for q in picks["retrieve"]:
                d[q] = s_rt[q]["f1"]; fx += s_rt[q]["em_fix"]; bk += s_rt[q]["em_break"]
            for q in picks["reread"]:
                d[q] = s_rr[q]["f1"]; fx += s_rr[q]["em_fix"]; bk += s_rr[q]["em_break"]
            rev_ids = picks["retrieve"] + picks["reread"]
            rev_corr = sum(int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in rev_ids)
            deltas[pname] = {q: d.get(q, 0.0) for q in pr}
            summary[pname] = {
                "probed_retrievals": len(picks["probed"]),
                "reviewed_retrievals": len(picks["retrieve"]),
                "rereads": len(picks["reread"]),
                "d0_retrievals": sum(1 for q in picks["retrieve"] if depth[q] == 0),
                "em_fix": fx,
                "em_break": bk,
                "brk_per_1k": 1000.0 * bk / n_total,
                "break_rate_reviewed": bk / rev_corr if rev_corr else 0.0,
                "reviewed_correct": rev_corr,
            }
        vecs = {**deltas}
        for pname in ("pre15_ridge", "capped_postlex"):
            vecs[f"history_minus_{pname}"] = {q: deltas["history"][q] - deltas[pname][q] for q in pr}
            vecs[f"{pname}_minus_prelex"] = {q: deltas[pname][q] - deltas["pre_lex"][q] for q in pr}
            vecs[f"{pname}_minus_zero"] = {q: deltas[pname][q] - deltas["zero_first"][q] for q in pr}
        eff = paired_effects(vecs, strata)
        for pname in summary:
            summary[pname]["minus_keep"] = eff[pname]
        out[label] = {
            "questions": n_total,
            "review_cap": len(chosen),
            "retrieval_cap": sum(retrieval_budget.values()),
            "policies": summary,
            "contrasts": {k: eff[k] for k in vecs if "_minus_" in k},
        }
    return out


def analyze_reasoning_2048_subgroups(runs: Path) -> dict:
    """Decompose 2,048-token Qwen3-8B thinking vs 32-token short review by stopping regime on N=1,000 Confirmation states."""
    from rag_env.scoring import token_f1

    rr_dir = runs / "reasoning_review_2048"
    if not (rr_dir / "thinking_question_only.jsonl").is_file():
        return {}
    cp = load_records(runs / "routing_study/confirmation/Qwen3-8B/checkpoints.jsonl")
    pr = load_records(runs / "routing_study/confirmation/Qwen3-8B/predictions.jsonl")
    sh_q = load_records(rr_dir / "short_question_only.jsonl")
    th_q = load_records(rr_dir / "thinking_question_only.jsonl")
    groups = input_groups(cp)

    out = {}
    for gname in ("zero_unmatched", "searched_unmatched", "searched_matched"):
        ids = sorted(q for q in sh_q if groups.get(q) == gname)
        if not ids:
            continue
        strata = datasets(pr, ids)
        d_sh = {q: token_f1(sh_q[q]["answer"], pr[q]["golden_answers"]) - pr[q]["f1"] for q in ids}
        d_th = {q: token_f1(th_q[q]["answer"], pr[q]["golden_answers"]) - pr[q]["f1"] for q in ids}
        d_ts = {q: d_th[q] - d_sh[q] for q in ids}
        eff = paired_effects({"short_qk": d_sh, "think_qk": d_th, "think_minus_short": d_ts}, strata)
        fx_s = sum(int(exact_match(sh_q[q]["answer"], pr[q]["golden_answers"])) > int(pr[q]["em"]) for q in ids)
        bk_s = sum(int(exact_match(sh_q[q]["answer"], pr[q]["golden_answers"])) < int(pr[q]["em"]) for q in ids)
        fx_t = sum(int(exact_match(th_q[q]["answer"], pr[q]["golden_answers"])) > int(pr[q]["em"]) for q in ids)
        bk_t = sum(int(exact_match(th_q[q]["answer"], pr[q]["golden_answers"])) < int(pr[q]["em"]) for q in ids)
        out[gname] = {
            "n": len(ids),
            "short_qk": eff["short_qk"],
            "think_qk": eff["think_qk"],
            "think_minus_short": eff["think_minus_short"],
            "short_fb": {"em_fix": fx_s, "em_break": bk_s},
            "think_fb": {"em_fix": fx_t, "em_break": bk_t},
        }
    return out


def analyze(native: Path, runs: Path) -> dict:
    return {
        "reviewer_interaction": analyze_reviewer_interaction(runs),
        "full_2000_depth0": analyze_full_2000_depth0(runs),
        "routing_sensitivity": analyze_routing_sensitivity(native, runs),
        "table8_dual_breaks": analyze_table8_dual_breaks(runs),
        "fixed_seat_allocation": analyze_fixed_seat_allocation(native, runs),
        "matched_cap_learned_routers": analyze_matched_cap_learned_routers(native, runs),
        "reasoning_2048_subgroups": analyze_reasoning_2048_subgroups(runs),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.native, args.runs)
    write_json(args.output, report)

    ri = report["reviewer_interaction"]["subsets"]
    print("=== 1. REVIEWER x ACTION DiD (External Qwen3-8B minus PPO Self-Review) ===")
    for k, v in ri.items():
        ct = v["contrasts"]
        print(f"  {k:16s} (N={v['n_denominator']}, rev={v['n_reviewed']}): "
              f"ext T-R={100*ct['ext_t_minus_r']['estimate']:+.2f}, self T-R={100*ct['self_t_minus_r']['estimate']:+.2f} | "
              f"DiD(T-R)={100*ct['did_t_minus_r']['estimate']:+.2f}[{100*ct['did_t_minus_r']['ci95'][0]:+.2f},{100*ct['did_t_minus_r']['ci95'][1]:+.2f}] | "
              f"DiD(T-K)={100*ct['did_t_minus_k']['estimate']:+.2f}[{100*ct['did_t_minus_k']['ci95'][0]:+.2f},{100*ct['did_t_minus_k']['ci95'][1]:+.2f}]")

    f2 = report["full_2000_depth0"]
    print("\n=== 2. FULL 2,000-QUESTION DEPLOYABLE DEPTH-0 INTERCEPT vs POST-ANSWER ===")
    for pk, p in f2["policies"].items():
        d = p["delta_macro_f1"]
        print(f"  {pk:22s}: dF1={100*d['estimate']:+.2f}[{100*d['ci95'][0]:+.2f},{100*d['ci95'][1]:+.2f}] "
              f"F/B={p['em_fix']}/{p['em_break']} brk/1k={p['brk_per_1k']:.1f} brk_rev={100*p['break_rate_reviewed']:.1f}% "
              f"e2e_gen={p['e2e_gen_tok_per_q']:.0f} (preclass={p['e2e_gen_tok_per_q_preclassified']:.0f})")
    for ck, cv in f2["contrasts_2000"].items():
        print(f"  2000-contrast {ck:26s}: {100*cv['estimate']:+.2f}[{100*cv['ci95'][0]:+.2f},{100*cv['ci95'][1]:+.2f}]")
    for ck, cv in f2["contrasts_558"].items():
        print(f"   558-contrast {ck:26s}: {100*cv['estimate']:+.2f}[{100*cv['ci95'][0]:+.2f},{100*cv['ci95'][1]:+.2f}]")

    print("\n=== 3. RESELECTION BOOTSTRAP & LOBO (FIXED 10% LEXICAL) ===")
    for ck, cv in report["routing_sensitivity"].items():
        rc = cv["reselection_ci"]
        lr = cv["lobo_range"]
        print(f"  {ck:14s}: resel T-R={100*rc['retrieve_minus_reread']['estimate']:+.2f}[{100*rc['retrieve_minus_reread']['ci95'][0]:+.2f},{100*rc['retrieve_minus_reread']['ci95'][1]:+.2f}] "
              f"T-K={100*rc['retrieve_minus_keep']['estimate']:+.2f}[{100*rc['retrieve_minus_keep']['ci95'][0]:+.2f},{100*rc['retrieve_minus_keep']['ci95'][1]:+.2f}] "
              f"R-K={100*rc['reread_minus_keep']['estimate']:+.2f}[{100*rc['reread_minus_keep']['ci95'][0]:+.2f},{100*rc['reread_minus_keep']['ci95'][1]:+.2f}] | "
              f"LOBO T-R=[{100*lr['t_minus_r'][0]:+.2f},{100*lr['t_minus_r'][1]:+.2f}]")

    print("\n=== 4. TABLE 8 DUAL BREAK RATES ===")
    for ck, pols in report["table8_dual_breaks"].items():
        print(" ", ck, {pk: (v["em_break"], round(v["brk_per_1k"], 2), round(100*v["break_rate_reviewed"], 1), v["reviewed_correct"]) for pk, v in pols.items()})

    print("\n=== 5. FIXED-SEAT RETRIEVAL ALLOCATION (A: Zero-First vs B: Prior-First) ===")
    for ck, cv in report["fixed_seat_allocation"].items():
        zc = cv["contrasts"]["zero_minus_prior"]
        pa = cv["policies"]["zero_first_retrieve"]
        pb = cv["policies"]["prior_first_retrieve"]
        print(f"  {ck:14s} (seats={cv['selected_seats']}: d0={cv['selected_d0']}, d>=1={cv['selected_prior']}; ret_cap={cv['retrieval_cap']}):")
        print(f"    Policy A (d0-first): dF1={100*pa['delta_macro_f1']['estimate']:+.2f}[{100*pa['delta_macro_f1']['ci95'][0]:+.2f},{100*pa['delta_macro_f1']['ci95'][1]:+.2f}] "
              f"d0/d1_ret={pa['d0_retrievals']}/{pa['prior_retrievals']} F/B={pa['em_fix']}/{pa['em_break']} tok={pa['prompt_tok_per_q']:.1f}")
        print(f"    Policy B (d1-first): dF1={100*pb['delta_macro_f1']['estimate']:+.2f}[{100*pb['delta_macro_f1']['ci95'][0]:+.2f},{100*pb['delta_macro_f1']['ci95'][1]:+.2f}] "
              f"d0/d1_ret={pb['d0_retrievals']}/{pb['prior_retrievals']} F/B={pb['em_fix']}/{pb['em_break']} tok={pb['prompt_tok_per_q']:.1f}")
        print(f"    A minus B          : {100*zc['estimate']:+.2f}[{100*zc['ci95'][0]:+.2f},{100*zc['ci95'][1]:+.2f}]")


if __name__ == "__main__":
    main()
