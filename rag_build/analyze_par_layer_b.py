"""Analyze Layer B studies: two-stage retrieval cost curves, depth stratification, cross-model swap, Llama CoT, and P0 checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean, stdev

import numpy as np

from analyze_par_budget_interventions import paired_effects, reselect_oracle, score_answers
from analyze_par_layer_a import (
    POST_RIDGE_COLS,
    evaluate_post_gates,
    fit_ridge_post,
    post_retrieval_feature_map,
    predict_ridge_post,
    read_json,
    select_stratified,
    tie_hash,
    uniform_expected_effects,
)
from analyze_par_matched_budgets import MODEL_DIRS, PERCENTAGES, apportion, read_study
from analyze_par_question_only import includes, passage_fields
from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY, QUESTION_QUERY
from par_budget_study import budget_eligible, evidence_for, initial_budget, load_records
from rag_env import Passage
from rag_env.scoring import exact_match, normalize_answer, token_f1

CASCADE_POOLS = (10, 20, 30, 50, 100)
DEPTH_BUCKETS = (
    ("0", lambda c: c == 0),
    ("1", lambda c: c == 1),
    ("2", lambda c: c == 2),
    ("3+", lambda c: c >= 3),
)
PRE_RIDGE_COLS = tuple(c for c in POST_RIDGE_COLS if c not in {
    "new_passages", "max_new_q_cov", "q_cov_gain", "new_novelty",
    "draft_in_new", "still_unmatched", "new_max_p_entail",
    "new_max_p_contradict", "combined_max_p_entail",
})
PRE_15_NO_NLI = tuple(c for c in PRE_RIDGE_COLS if c != "hist_p_entail")


# ---------------------------------------------------------------------------
# 1. Two-Stage Retrieve-Then-Generate Cost Curve
# ---------------------------------------------------------------------------

def select_two_stage(
    stage1_rank: dict[str, tuple],
    stage2_rank: dict[str, tuple],
    datasets: dict[str, list[str]],
    forced: dict[str, bool],
    eligible: set[str],
    pool_pct: int,
    gen_pct: int = 10,
) -> tuple[list[str], list[str]]:
    """Stage 1 retrieves top pool_pct% within strata; Stage 2 selects top gen_pct% from retrieved pool."""
    total_n = sum(len(ids) for ids in datasets.values())
    ret_total = (total_n * pool_pct + 50) // 100
    gen_total = (total_n * gen_pct + 50) // 100
    ds_sizes = {d: len(ids) for d, ids in datasets.items()}
    ret_ds = apportion(ret_total, ds_sizes)
    gen_ds = apportion(gen_total, ds_sizes)
    retrieved, generated = [], []
    for ds in sorted(datasets):
        groups = {flag: [q for q in datasets[ds] if q in eligible and forced[q] == flag] for flag in (False, True)}
        g_sizes = {flag: len(ids) for flag, ids in groups.items()}
        ret_seats = apportion(min(ret_ds[ds], sum(g_sizes.values())), g_sizes)
        gen_seats = apportion(min(gen_ds[ds], sum(g_sizes.values())), g_sizes)
        for flag in (False, True):
            r_k = min(ret_seats[flag], len(groups[flag]))
            g_k = min(gen_seats[flag], r_k)
            pool = sorted(groups[flag], key=lambda q: stage1_rank[q], reverse=True)[:r_k]
            chosen = sorted(pool, key=lambda q: stage2_rank[q], reverse=True)[:g_k]
            retrieved.extend(pool)
            generated.extend(chosen)
    return sorted(retrieved), sorted(generated)


def run_cascade_curve(
    feats: dict[str, dict],
    gains: dict[str, float],
    fixes: dict[str, int],
    breaks: dict[str, int],
    raw_decodes: dict[str, dict],
    datasets: dict[str, list[str]],
    forced: dict[str, bool],
    eligible: set[str],
    stage1_order: dict[str, tuple],
    stage2_orders: dict[str, dict[str, tuple]],
    nli_pairs_per_q: dict[str, int] | None = None,
) -> dict:
    total_n = sum(len(ids) for ids in datasets.values())
    effects = {}
    meta = {}
    # Baseline = pool_pct=10 (identical to pure pre-retrieval 10% using stage1_order)
    base_ret, base_gen = select_two_stage(stage1_order, stage1_order, datasets, forced, eligible, 10, 10)
    base_eff = {q: gains[q] for q in base_gen}
    effects["baseline_pre_10"] = base_eff

    for s2_name, s2_rank in stage2_orders.items():
        for pct in CASCADE_POOLS:
            ret_ids, gen_ids = select_two_stage(stage1_order, s2_rank, datasets, forced, eligible, pct, 10)
            eff = {q: gains[q] for q in gen_ids}
            effects[(s2_name, pct)] = eff
            effects[(s2_name, pct, "minus_pre10")] = {q: eff.get(q, 0.0) - base_eff.get(q, 0.0) for q in eligible}
            ptoks = sum(raw_decodes[q]["prompt_tokens"] for q in gen_ids) / total_n
            gtoks = sum(raw_decodes[q]["generated_tokens"] for q in gen_ids) / total_n
            nli_p = (sum(nli_pairs_per_q[q] for q in ret_ids) / total_n) if nli_pairs_per_q else 0.0
            meta[(s2_name, pct)] = {
                "retrieved": len(ret_ids),
                "generated": len(gen_ids),
                "retrievals_per_q": len(ret_ids) / total_n,
                "llm_calls_per_q": len(gen_ids) / total_n,
                "prompt_tokens_per_q": ptoks,
                "generated_tokens_per_q": gtoks,
                "nli_pairs_per_q": nli_p,
                "em_fixes": sum(fixes[q] for q in gen_ids),
                "em_breaks": sum(breaks[q] for q in gen_ids),
                "positive_f1": sum(gains[q] > 0 for q in gen_ids),
            }

    bands = paired_effects(effects, datasets)
    result = {"baseline_pre_10": {"delta_macro_f1": bands["baseline_pre_10"]}, "strategies": {}}
    for s2_name in stage2_orders:
        result["strategies"][s2_name] = {
            str(pct): {
                **meta[(s2_name, pct)],
                "delta_macro_f1": bands[(s2_name, pct)],
                "minus_pre_10": bands[(s2_name, pct, "minus_pre10")],
            }
            for pct in CASCADE_POOLS
        }
    return result


def build_stage2_orders(feats: dict[str, dict], ids: list[str], oos_scores: dict[str, float] | None = None) -> dict[str, dict[str, tuple]]:
    def zscore(vals: dict[str, float]) -> dict[str, float]:
        arr = np.array([vals[q] for q in ids], dtype=float)
        mu, sd = float(arr.mean()), float(arr.std()) or 1.0
        return {q: (vals[q] - mu) / sd for q in ids}

    z_unm = zscore({q: feats[q]["answer_unmatched"] for q in ids})
    z_contra = zscore({q: feats[q]["new_max_p_contradict"] for q in ids})
    z_qcov = zscore({q: feats[q]["max_new_q_cov"] for q in ids})
    orders = {
        "post_q_cov_gain": {q: (feats[q]["q_cov_gain"], tie_hash("c_qgain", q)) for q in ids},
        "post_new_q_cov": {q: (feats[q]["max_new_q_cov"], tie_hash("c_qcov", q)) for q in ids},
        "post_lex_contra_qcov": {q: (z_unm[q] + z_contra[q] + z_qcov[q], tie_hash("c_lcq", q)) for q in ids},
    }
    if oos_scores is not None:
        orders["post_ridge_oos"] = {q: (oos_scores[q], tie_hash("c_ridge", q)) for q in ids}
    return orders


def analyze_cascades(native_dir: Path, runs_dir: Path) -> dict:
    # Fit out-of-sample post-retrieval AND pre-retrieval-only Ridge models on Original 3,125 (for BOTH Qwen and Llama!)
    # Plus 5-fold cross-validation on Original 3,125 (grouped by normalized question text).
    orig_models: dict[str, dict[str, dict]] = {"qwen": {}, "llama": {}}
    orig_pre_models: dict[str, dict[str, dict]] = {"qwen": {}, "llama": {}}
    orig_curves: dict[str, dict[str, dict]] = {"qwen": {}, "llama": {}}
    orig_cv5: dict[str, dict[str, dict]] = {"qwen": {}, "llama": {}}
    for mkey, folder in MODEL_DIRS.items():
        cp = load_records(native_dir / folder / "checkpoints.jsonl")
        pred = load_records(native_dir / folder / "predictions.jsonl")
        qa = load_records(native_dir / folder / "outcomes.jsonl")
        q_arm = load_records(runs_dir / "query_only" / folder / "question_only.jsonl")
        h_nli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / folder / "nli_scores.jsonl").items()}
        n_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli" / f"original_{folder}.jsonl")
        elig = sorted(q for q, r in cp.items() if budget_eligible(r))
        datasets: dict[str, list[str]] = defaultdict(list)
        for q in sorted(pred):
            datasets[pred[q]["dataset"]].append(q)
        datasets = dict(sorted(datasets.items()))
        forced = {q: cp[q]["forced"] for q in elig}
        base_study = read_study(native_dir / folder)
        lex_pos = {}
        for st_key, ranked_dict in base_study["ranked"].items():
            for rank_i, q in enumerate(ranked_dict["lexical"]):
                lex_pos[q] = -rank_i
        stage1_lex = {q: (lex_pos[q],) for q in elig}
        fold_of = {q: int(hashlib.sha256(normalize_answer(cp[q]["question"]).encode()).digest()[0]) % 5 for q in elig}

        for route, arm_rows in ((QUESTION_QUERY, q_arm), (ANSWER_QUERY, qa)):
            feats = post_retrieval_feature_map(cp, arm_rows, n_nli, route, h_nli, elig)
            gains = {q: token_f1(arm_rows[q]["answer"], pred[q]["golden_answers"]) - pred[q]["f1"] for q in elig}
            fixes = {q: int(exact_match(arm_rows[q]["answer"], pred[q]["golden_answers"]) > pred[q]["em"]) for q in elig}
            breaks = {q: int(exact_match(arm_rows[q]["answer"], pred[q]["golden_answers"]) < pred[q]["em"]) for q in elig}
            orig_models[mkey][route] = fit_ridge_post(feats, gains, POST_RIDGE_COLS)
            orig_pre_models[mkey][route] = fit_ridge_post(feats, gains, PRE_RIDGE_COLS)
            nli_counts = {q: len(n_nli[q][route]) for q in elig}
            orig_curves[mkey][route] = run_cascade_curve(
                feats, gains, fixes, breaks, arm_rows, datasets, forced, set(elig),
                stage1_lex, build_stage2_orders(feats, elig), nli_counts,
            )
            # 5-fold out-of-fold pre-ridge vs post-ridge on Original 3,125
            oof_pre, oof_post = {}, {}
            for kfold in range(5):
                tr = [q for q in elig if fold_of[q] != kfold]
                va = [q for q in elig if fold_of[q] == kfold]
                tr_f = {q: feats[q] for q in tr}
                tr_g = {q: gains[q] for q in tr}
                m_pre = fit_ridge_post(tr_f, tr_g, PRE_RIDGE_COLS)
                m_post = fit_ridge_post(tr_f, tr_g, POST_RIDGE_COLS)
                for q in va:
                    oof_pre[q] = predict_ridge_post(feats[q], m_pre)
                    oof_post[q] = predict_ridge_post(feats[q], m_post)
            ord_pre = {q: (oof_pre[q], tie_hash("cv_pre", q)) for q in elig}
            ord_post = {q: (oof_post[q], tie_hash("cv_post", q)) for q in elig}
            _, sel_lex10 = select_two_stage(stage1_lex, stage1_lex, datasets, forced, set(elig), 10, 10)
            _, sel_pre10 = select_two_stage(ord_pre, ord_pre, datasets, forced, set(elig), 10, 10)
            _, sel_pre_in30 = select_two_stage(stage1_lex, ord_pre, datasets, forced, set(elig), 30, 10)
            _, sel_post30 = select_two_stage(stage1_lex, ord_post, datasets, forced, set(elig), 30, 10)
            _, sel_post100 = select_two_stage(stage1_lex, ord_post, datasets, forced, set(elig), 100, 10)
            cv_eff = {
                "pre_lexical_10": {q: gains[q] for q in sel_lex10},
                "pre_ridge_cv5_10": {q: gains[q] for q in sel_pre10},
                "pre_ridge_cv5_in30": {q: gains[q] for q in sel_pre_in30},
                "post_ridge_cv5_30": {q: gains[q] for q in sel_post30},
                "post_ridge_cv5_100": {q: gains[q] for q in sel_post100},
            }
            for tag, base_tag in (("post30_minus_lex10", "pre_lexical_10"),
                                  ("post30_minus_pre10", "pre_ridge_cv5_10"),
                                  ("post30_minus_pre_in30", "pre_ridge_cv5_in30"),
                                  ("post100_minus_lex10", "pre_lexical_10"),
                                  ("post100_minus_pre10", "pre_ridge_cv5_10")):
                left_k = "post_ridge_cv5_30" if tag.startswith("post30") else "post_ridge_cv5_100"
                cv_eff[tag] = {q: cv_eff[left_k].get(q, 0.0) - cv_eff[base_tag].get(q, 0.0) for q in elig}
            cv_bands = paired_effects(cv_eff, datasets)
            sel_map = {
                "pre_lexical_10": sel_lex10,
                "pre_ridge_cv5_10": sel_pre10,
                "pre_ridge_cv5_in30": sel_pre_in30,
                "post_ridge_cv5_30": sel_post30,
                "post_ridge_cv5_100": sel_post100,
            }
            orig_cv5[mkey][route] = {
                "gates": {
                    k: {
                        "delta_macro_f1": cv_bands[k],
                        "em_fixes": sum(fixes[q] for q in ids),
                        "em_breaks": sum(breaks[q] for q in ids),
                    }
                    for k, ids in sel_map.items()
                },
                "contrasts": {
                    k: cv_bands[k]
                    for k in ("post30_minus_lex10", "post30_minus_pre10", "post30_minus_pre_in30",
                              "post100_minus_lex10", "post100_minus_pre10")
                },
            }

    # Qwen 1,000 confirmation reasoning sweep (Short 32 & Thinking 2,048) + equal-feature pre-retrieval controls!
    q_folder = MODEL_DIRS["qwen"]
    r_dir = runs_dir / "reasoning_review_2048"
    q_plan = read_json(r_dir / "protocol.json")
    q_conf = runs_dir / "routing_study/confirmation" / q_folder
    q_base = read_study(q_conf)
    q_cp = load_records(q_conf / "checkpoints.jsonl")
    q_pred = load_records(q_conf / "predictions.jsonl")
    q_qa = load_records(q_conf / "outcomes.jsonl")
    q_q = load_records(runs_dir / "routing_study/confirmation_questions" / q_folder / "question_only.jsonl")
    q_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/reasoning_1000_Qwen3-8B.jsonl")
    q_hnli = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in q_nli.items()}
    qids = q_plan["question_ids"]
    q_ds: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        q_ds[q_pred[q]["dataset"]].append(q)
    q_ds = dict(sorted(q_ds.items()))
    q_forced = {q: q_cp[q]["forced"] for q in qids}
    q_lex_pos = {}
    q_conf_pos = {}
    for st_key, ranked_dict in q_base["ranked"].items():
        for rank_i, q in enumerate(ranked_dict["lexical"]):
            q_lex_pos[q] = -rank_i
        for rank_i, q in enumerate(ranked_dict["confidence"]):
            q_conf_pos[q] = -rank_i
    q_stage1_lex = {q: (q_lex_pos[q],) for q in qids}
    q_stage1_conf = {q: (q_conf_pos[q],) for q in qids}
    q_stage1_nli = {q: (-q_hnli[q], tie_hash("pre_nli", q)) for q in qids}

    qwen_1000 = {}
    for mode in ("short", "thinking"):
        qwen_1000[mode] = {}
        for route, probe_rows in ((QUESTION_QUERY, q_q), (ANSWER_QUERY, q_qa)):
            dec = load_records(r_dir / f"{mode}_{route}.jsonl")
            feats = post_retrieval_feature_map(q_cp, probe_rows, q_nli, route, q_hnli, qids)
            oos = {q: predict_ridge_post(feats[q], orig_models["qwen"][route]) for q in qids}
            pre_oos = {q: predict_ridge_post(feats[q], orig_pre_models["qwen"][route]) for q in qids}
            ord_pre_oos = {q: (pre_oos[q], tie_hash("c_preridge", q)) for q in qids}
            s2_orders = build_stage2_orders(feats, qids, oos)
            gains = {q: token_f1(dec[q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in qids}
            fixes = {q: int(exact_match(dec[q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"]) for q in qids}
            breaks = {q: int(exact_match(dec[q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"]) for q in qids}
            nli_counts = {q: len(q_nli[q][route]) for q in qids}

            # Equal-feature and stronger pre-retrieval paired controls on exact same 1,000 trajectories!
            _, sel_lex10 = select_two_stage(q_stage1_lex, q_stage1_lex, q_ds, q_forced, set(qids), 10, 10)
            _, sel_conf10 = select_two_stage(q_stage1_conf, q_stage1_conf, q_ds, q_forced, set(qids), 10, 10)
            _, sel_nli10 = select_two_stage(q_stage1_nli, q_stage1_nli, q_ds, q_forced, set(qids), 10, 10)
            _, sel_preridge10 = select_two_stage(ord_pre_oos, ord_pre_oos, q_ds, q_forced, set(qids), 10, 10)
            _, sel_preridge_in30 = select_two_stage(q_stage1_lex, ord_pre_oos, q_ds, q_forced, set(qids), 30, 10)
            _, sel_qcov30 = select_two_stage(q_stage1_lex, s2_orders["post_q_cov_gain"], q_ds, q_forced, set(qids), 30, 10)
            _, sel_post30 = select_two_stage(q_stage1_lex, s2_orders["post_ridge_oos"], q_ds, q_forced, set(qids), 30, 10)
            _, sel_post50 = select_two_stage(q_stage1_lex, s2_orders["post_ridge_oos"], q_ds, q_forced, set(qids), 50, 10)
            ctl_sel = {
                "pre_lexical_10": sel_lex10,
                "pre_confidence_10": sel_conf10,
                "pre_nli_10": sel_nli10,
                "pre_ridge_oos_10": sel_preridge10,
                "pre_ridge_in_p30": sel_preridge_in30,
                "post_q_cov_gain_30": sel_qcov30,
                "post_ridge_oos_30": sel_post30,
                "post_ridge_oos_50": sel_post50,
            }
            ctl_eff = {k: {q: gains[q] for q in ids} for k, ids in ctl_sel.items()}
            ctl_pairs = (
                ("post30_minus_pre_lex", "post_ridge_oos_30", "pre_lexical_10"),
                ("post30_minus_pre_conf", "post_ridge_oos_30", "pre_confidence_10"),
                ("post30_minus_pre_nli", "post_ridge_oos_30", "pre_nli_10"),
                ("post30_minus_pre_ridge10", "post_ridge_oos_30", "pre_ridge_oos_10"),
                ("post30_minus_pre_ridge_in30", "post_ridge_oos_30", "pre_ridge_in_p30"),
                ("post50_minus_pre_nli", "post_ridge_oos_50", "pre_nli_10"),
                ("post50_minus_pre_conf", "post_ridge_oos_50", "pre_confidence_10"),
                ("post50_minus_pre_ridge10", "post_ridge_oos_50", "pre_ridge_oos_10"),
                ("qcov30_minus_pre_nli", "post_q_cov_gain_30", "pre_nli_10"),
                ("qcov30_minus_pre_conf", "post_q_cov_gain_30", "pre_confidence_10"),
                ("qcov30_minus_pre_ridge_in30", "post_q_cov_gain_30", "pre_ridge_in_p30"),
            )
            for cname, lk, rk in ctl_pairs:
                ctl_eff[cname] = {q: ctl_eff[lk].get(q, 0.0) - ctl_eff[rk].get(q, 0.0) for q in qids}
            ctl_bands = paired_effects(ctl_eff, q_ds)
            equal_controls = {
                "gates": {
                    k: {
                        "delta_macro_f1": ctl_bands[k],
                        "em_fixes": sum(fixes[q] for q in ids),
                        "em_breaks": sum(breaks[q] for q in ids),
                        "prompt_tokens_per_q": sum(dec[q]["prompt_tokens"] for q in ids) / len(qids),
                        "generated_tokens_per_q": sum(dec[q]["generated_tokens"] for q in ids) / len(qids),
                    }
                    for k, ids in ctl_sel.items()
                },
                "contrasts": {cname: ctl_bands[cname] for cname, _, _ in ctl_pairs},
            }

            qwen_1000[mode][route] = {
                "stage1_lexical": run_cascade_curve(
                    feats, gains, fixes, breaks, dec, q_ds, q_forced, set(qids),
                    q_stage1_lex, s2_orders, nli_counts,
                ),
                "stage1_confidence": run_cascade_curve(
                    feats, gains, fixes, breaks, dec, q_ds, q_forced, set(qids),
                    q_stage1_conf, s2_orders, nli_counts,
                ),
                "equal_controls": equal_controls,
            }

    return {
        "original_3125": orig_curves,
        "original_3125_cv5": orig_cv5,
        "qwen_1000": qwen_1000,
        "_orig_models_llama": orig_models["llama"],
        "_orig_pre_models_llama": orig_pre_models["llama"],
    }


# ---------------------------------------------------------------------------
# 2. Retrieval-Depth Stratification (Zero-GPU Confound Control)
# ---------------------------------------------------------------------------

def analyze_retrieval_depth(native_dir: Path, runs_dir: Path) -> dict:
    out = {}
    for mkey, folder in MODEL_DIRS.items():
        cp = load_records(native_dir / folder / "checkpoints.jsonl")
        pred = load_records(native_dir / folder / "predictions.jsonl")
        qa = load_records(native_dir / folder / "outcomes.jsonl")
        np_rows = load_records(runs_dir / "evidence_ablation" / folder / "no_probe.jsonl")
        elig = sorted(q for q, r in cp.items() if budget_eligible(r))

        strata_stats = {}
        for label, fn in DEPTH_BUCKETS:
            bucket = [q for q in elig if fn(cp[q]["usage"]["retrieval_calls"])]
            wrong = [q for q in bucket if not pred[q]["em"]]
            qa_fixes = [q for q in wrong if exact_match(qa[q]["answer"], pred[q]["golden_answers"]) > 0]
            np_fixes = [q for q in wrong if exact_match(np_rows[q]["answer"], pred[q]["golden_answers"]) > 0]
            qa_breaks = sum(exact_match(qa[q]["answer"], pred[q]["golden_answers"]) < pred[q]["em"] for q in bucket)
            np_breaks = sum(exact_match(np_rows[q]["answer"], pred[q]["golden_answers"]) < pred[q]["em"] for q in bucket)
            qa_fix_surv_np = sum(exact_match(np_rows[q]["answer"], pred[q]["golden_answers"]) > 0 for q in qa_fixes)

            hist_gold_wrong = 0
            new_gold_wrong = 0
            unm_wrong = 0
            for q in wrong:
                gold = pred[q]["golden_answers"]
                hist = cp[q]["passages"]
                hpids = {p["pid"] for p in hist}
                new_ps = [p for p in qa[q]["passages"] if p["pid"] not in hpids]
                hist_gold_wrong += int(includes(passage_fields(hist), gold))
                new_gold_wrong += int(includes(passage_fields(new_ps), gold))
                unm_wrong += int(not evidence_for(cp[q]).grounded(pred[q]["answer"]))

            hist_gold_fix = 0
            new_gold_fix = 0
            for q in qa_fixes:
                gold = pred[q]["golden_answers"]
                hist = cp[q]["passages"]
                hpids = {p["pid"] for p in hist}
                new_ps = [p for p in qa[q]["passages"] if p["pid"] not in hpids]
                hist_gold_fix += int(includes(passage_fields(hist), gold))
                new_gold_fix += int(includes(passage_fields(new_ps), gold))

            qa_df1 = [token_f1(qa[q]["answer"], pred[q]["golden_answers"]) - pred[q]["f1"] for q in bucket]
            np_df1 = [token_f1(np_rows[q]["answer"], pred[q]["golden_answers"]) - pred[q]["f1"] for q in bucket]
            diff_f1 = [a - b for a, b in zip(qa_df1, np_df1, strict=True)]

            strata_stats[label] = {
                "n": len(bucket),
                "share": len(bucket) / len(elig),
                "mean_first_f1": fmean(pred[q]["f1"] for q in bucket) if bucket else 0.0,
                "n_wrong": len(wrong),
                "unmatched_wrong_rate": (unm_wrong / len(wrong)) if wrong else 0.0,
                "hist_gold_wrong_rate": (hist_gold_wrong / len(wrong)) if wrong else 0.0,
                "new_gold_wrong_rate": (new_gold_wrong / len(wrong)) if wrong else 0.0,
                "no_probe_fixes": len(np_fixes),
                "no_probe_breaks": int(np_breaks),
                "qa_probe_fixes": len(qa_fixes),
                "qa_probe_breaks": int(qa_breaks),
                "qa_fixes_surviving_no_probe": int(qa_fix_surv_np),
                "qa_fixes_hist_gold": int(hist_gold_fix),
                "qa_fixes_new_gold": int(new_gold_fix),
                "mean_qa_df1_pts": 100 * fmean(qa_df1) if bucket else 0.0,
                "mean_no_probe_df1_pts": 100 * fmean(np_df1) if bucket else 0.0,
                "mean_probe_minus_no_probe_pts": 100 * fmean(diff_f1) if bucket else 0.0,
            }
        out[mkey] = {"eligible": len(elig), "strata": strata_stats}
    return out


# ---------------------------------------------------------------------------
# 3. Cross-Model State Swap Analysis (500 Common Questions)
# ---------------------------------------------------------------------------

def analyze_cross_model_swap(native_dir: Path, runs_dir: Path) -> dict | None:
    swap_dir = runs_dir / "cross_model_swap"
    if not ((swap_dir / "reviewer_qwen.jsonl").is_file() and (swap_dir / "reviewer_llama.jsonl").is_file()):
        return None
    plan = read_json(swap_dir / "protocol.json")
    rev_rows = {
        "qwen": load_records(swap_dir / "reviewer_qwen.jsonl"),
        "llama": load_records(swap_dir / "reviewer_llama.jsonl"),
    }
    if any(len(rev_rows[r]) < plan["total_questions"] for r in ("qwen", "llama")):
        return None
    preds = {
        mkey: load_records(native_dir / folder / "predictions.jsonl")
        for mkey, folder in MODEL_DIRS.items()
    }
    subsets = {
        "qwen_5pct_fixes": plan["qwen_5pct_fixes"],
        "llama_5pct_fixes": plan["llama_5pct_fixes"],
        "jointly_wrong_fill": plan["jointly_wrong_fill"],
        "all_500": plan["question_ids"],
    }
    summary = {"total_questions": plan["total_questions"], "subsets": {}}
    for sub_name, qids in subsets.items():
        n = len(qids)
        cells = {}
        for src in ("qwen", "llama"):
            src_wrong = sum(not preds[src][q]["em"] for q in qids)
            for rev in ("qwen", "llama"):
                for mode in ("no_probe", "qa_probe"):
                    key = f"src_{src}__rev_{rev}__{mode}"
                    arm_key = f"{src}__{mode}"
                    em_fix = 0
                    em_brk = 0
                    raw_em = 0
                    ret_em = 0
                    df1s = []
                    for q in qids:
                        a = rev_rows[rev][q]["arms"][arm_key]
                        p0 = preds[src][q]
                        ret_em += int(a["returned_em"])
                        raw_em += int(a["raw_proposal_em"])
                        em_fix += int(int(a["returned_em"]) > int(p0["em"]))
                        em_brk += int(int(a["returned_em"]) < int(p0["em"]))
                        df1s.append(a["delta_f1"])
                    cells[key] = {
                        "n": n,
                        "src_initially_wrong": src_wrong,
                        "returned_em": ret_em,
                        "raw_proposal_em": raw_em,
                        "em_fixes": em_fix,
                        "em_breaks": em_brk,
                        "mean_delta_f1_pts": 100 * fmean(df1s) if n else 0.0,
                    }
        overlap = {}
        for src in ("qwen", "llama"):
            for rev in ("qwen", "llama"):
                both = qa_only = np_only = 0
                for q in qids:
                    p0 = int(preds[src][q]["em"])
                    f_np = int(rev_rows[rev][q]["arms"][f"{src}__no_probe"]["returned_em"]) > p0
                    f_qa = int(rev_rows[rev][q]["arms"][f"{src}__qa_probe"]["returned_em"]) > p0
                    both += int(f_np and f_qa)
                    qa_only += int((not f_np) and f_qa)
                    np_only += int(f_np and (not f_qa))
                qa_tot = both + qa_only
                overlap[f"src_{src}__rev_{rev}"] = {
                    "fixed_both": both,
                    "fixed_qa_only": qa_only,
                    "fixed_np_only": np_only,
                    "qa_fixes_total": qa_tot,
                    "per_q_survival_rate": (both / qa_tot) if qa_tot else 0.0,
                }
        summary["subsets"][sub_name] = {"n": n, "cells": cells, "overlap": overlap}
    return summary


# ---------------------------------------------------------------------------
# 4. Llama CoT 1,000-State Symmetric Review Analysis
# ---------------------------------------------------------------------------

def analyze_llama_cot(runs_dir: Path, orig_llama_models: dict[str, dict]) -> dict | None:
    l_dir = runs_dir / "llama_cot_review"
    needed = [l_dir / f"{m}_{r}.jsonl" for m in ("short", "cot") for r in (QUESTION_QUERY, ANSWER_QUERY)]
    if not all(p.is_file() for p in needed):
        return None
    plan = read_json(l_dir / "protocol.json")
    l_folder = MODEL_DIRS["llama"]
    conf_seed = runs_dir / "routing_study/confirmation" / l_folder
    base = read_study(conf_seed)
    cp = load_records(conf_seed / "checkpoints.jsonl")
    pred = load_records(conf_seed / "predictions.jsonl")
    qa_rows = load_records(conf_seed / "outcomes.jsonl")
    q_rows = load_records(runs_dir / "routing_study/confirmation_questions" / l_folder / "question_only.jsonl")
    l_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/llama_cot_1000_Llama-3.1-8B-Instruct.jsonl")
    l_hnli = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in l_nli.items()}

    qids = plan["question_ids"]
    ids_set = set(qids)
    datasets: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        datasets[pred[q]["dataset"]].append(q)
    datasets = dict(sorted(datasets.items()))
    forced = {q: cp[q]["forced"] for q in qids}
    strata = {key: [q for q in group if q in ids_set] for key, group in base["strata"].items()}

    # Fixed 10% pre-retrieval selections matching base["ranked"]
    total_10 = (len(qids) * 10 + 50) // 100
    ds_quotas_10 = apportion(total_10, {d: len(v) for d, v in datasets.items()})
    fixed_10: dict[str, list[str]] = {"pre_lexical": [], "pre_confidence": [], "pre_hybrid": []}
    for ds, quota in sorted(ds_quotas_10.items()):
        groups = {flag: [q for q in datasets[ds] if forced[q] == flag] for flag in (False, True)}
        seats = apportion(quota, {flag: len(v) for flag, v in groups.items()})
        for flag, k in seats.items():
            for ok, bg in (("pre_lexical", "lexical"), ("pre_confidence", "confidence"), ("pre_hybrid", "hybrid")):
                fixed_10[ok].extend([q for q in base["ranked"][(ds, flag)][bg] if q in ids_set][:k])

    lex_pos = {}
    for st_key, ranked_dict in base["ranked"].items():
        for rank_i, q in enumerate(ranked_dict["lexical"]):
            lex_pos[q] = -rank_i
    stage1_lex = {q: (lex_pos[q],) for q in qids}
    stage1_conf = {q: (-cp[q]["mean_logprob"], tie_hash("ls1_conf", q)) for q in qids}

    prefix_caps = [int(c) for c in plan.get("prefix_caps", [])]
    mode_names = ["short", *[f"cot_{c}" for c in prefix_caps], "cot"]
    mode_rows = {}
    for route in (QUESTION_QUERY, ANSWER_QUERY):
        raw_sh = load_records(l_dir / f"short_{route}.jsonl")
        raw_ct = load_records(l_dir / f"cot_{route}.jsonl")
        if len(raw_sh) < len(qids) or len(raw_ct) < len(qids):
            return None
        mode_rows[("short", route)] = raw_sh
        mode_rows[("cot", route)] = raw_ct
        for pcap in prefix_caps:
            key = str(pcap)
            mode_rows[(f"cot_{pcap}", route)] = {
                q: {**row, **row["prefix_evaluations"][key]}
                for q, row in raw_ct.items()
            }

    full_review = {}
    studies = {}
    effects = {}
    for mode in mode_names:
        full_review[mode] = {}
        for route in (QUESTION_QUERY, ANSWER_QUERY):
            raw = mode_rows[(mode, route)]
            scored = score_answers(pred, raw)
            gains = {q: scored[q]["f1"] for q in qids}
            fixes = {q: scored[q]["em_fix"] for q in qids}
            breaks = {q: scored[q]["em_break"] for q in qids}
            studies[(mode, route)] = {
                "checkpoints": {q: cp[q] for q in qids},
                "predictions": {q: pred[q] for q in qids},
                "reviews": raw,
                "gains": gains,
                "datasets": datasets,
                "strata": strata,
                "fixes": fixes,
                "breaks": breaks,
            }
            effects[(mode, route, "full")] = gains
            effects[(mode, route, "lex10")] = {q: gains[q] for q in fixed_10["pre_lexical"]}
            effects[(mode, route, "conf10")] = {q: gains[q] for q in fixed_10["pre_confidence"]}
            full_review[mode][route] = {
                "em_fix": sum(fixes.values()),
                "em_break": sum(breaks.values()),
                "positive_token_f1": sum(v > 0 for v in gains.values()),
                "negative_token_f1": sum(v < 0 for v in gains.values()),
                "closed_answers": sum(row.get("answer_closed") is True for row in raw.values()),
                "unclosed_answers": sum(row.get("answer_closed") is False for row in raw.values()),
                "mean_generated_tokens": fmean(row["generated_tokens"] for row in raw.values()),
                "mean_prompt_tokens": fmean(row["prompt_tokens"] for row in raw.values()),
                "lex10_generated_tokens": sum(raw[q]["generated_tokens"] for q in fixed_10["pre_lexical"]),
            }

    for route in (QUESTION_QUERY, ANSWER_QUERY):
        for tag in ("full", "lex10", "conf10"):
            effects[("cot_minus_short", route, tag)] = {
                q: effects[("cot", route, tag)].get(q, 0.0) - effects[("short", route, tag)].get(q, 0.0)
                for q in qids
            }
    bands = paired_effects(effects, datasets)
    for mode in mode_names:
        for route in (QUESTION_QUERY, ANSWER_QUERY):
            full_review[mode][route]["delta_macro_f1"] = bands[(mode, route, "full")]
            full_review[mode][route]["lexical_10"] = bands[(mode, route, "lex10")]
            full_review[mode][route]["confidence_10"] = bands[(mode, route, "conf10")]

    cot_minus_short = {
        route: {tag: bands[("cot_minus_short", route, tag)] for tag in ("full", "lex10", "conf10")}
        for route in (QUESTION_QUERY, ANSWER_QUERY)
    }

    # Reselected bounds at 5% / 10% / 15%
    sizes = {d: len(v) for d, v in datasets.items()}
    reselected = {}
    for mode in mode_names:
        observed = []
        for pct in PERCENTAGES:
            slots = (len(qids) * pct + 50) // 100
            ds_q = apportion(slots, sizes)
            row_obs = {"percent": pct}
            for route in (QUESTION_QUERY, ANSWER_QUERY):
                gains = studies[(mode, route)]["gains"]
                val = 0.0
                for ds, dq in ds_q.items():
                    groups = {flag: [q for q in datasets[ds] if forced[q] == flag] for flag in (False, True)}
                    seats = apportion(dq, {flag: len(v) for flag, v in groups.items()})
                    for flag, k in seats.items():
                        top_gains = sorted((gains[q] for q in groups[flag]), reverse=True)[:k]
                        val += sum(top_gains) / (len(datasets[ds]) * len(datasets))
                row_obs[route] = val
            observed.append(row_obs)
        reselected[mode] = reselect_oracle(
            {r: studies[(mode, r)] for r in (QUESTION_QUERY, ANSWER_QUERY)},
            observed,
        )

    # Repair match breakdown (matched vs unmatched newly unlocked CoT repairs)
    unm_set = {q for q in qids if not evidence_for(cp[q]).grounded(pred[q]["answer"])}
    repair_brk = {}
    for route in (QUESTION_QUERY, ANSWER_QUERY):
        sh_pos = {q for q in qids if studies[("short", route)]["gains"][q] > 0}
        ct_pos = {q for q in qids if studies[("cot", route)]["gains"][q] > 0}
        only_ct = ct_pos - sh_pos
        repair_brk[route] = {
            "short_total": len(sh_pos),
            "short_unmatched": sum(q in unm_set for q in sh_pos),
            "cot_total": len(ct_pos),
            "cot_unmatched": sum(q in unm_set for q in ct_pos),
            "cot_only_total": len(only_ct),
            "cot_only_matched": sum(q not in unm_set for q in only_ct),
            "cot_only_unmatched": sum(q in unm_set for q in only_ct),
        }

    # Pre- vs post-retrieval gating AND two-stage cost curve on Llama Short vs CoT (1,024)
    gating = {}
    cascades = {}
    for mode in ("short", "cot"):
        gating[mode] = {}
        cascades[mode] = {}
        for route, probe_rows in ((QUESTION_QUERY, q_rows), (ANSWER_QUERY, qa_rows)):
            dec = mode_rows[(mode, route)]
            feats = post_retrieval_feature_map(cp, probe_rows, l_nli, route, l_hnli, qids)
            oos = {q: predict_ridge_post(feats[q], orig_llama_models[route]) for q in qids}
            gains = studies[(mode, route)]["gains"]
            fixes = studies[(mode, route)]["fixes"]
            breaks = studies[(mode, route)]["breaks"]
            nli_counts = {q: len(l_nli[q][route]) for q in qids}
            gating[mode][route] = evaluate_post_gates(
                feats, gains, fixes, breaks, datasets, forced, ids_set, 10,
                oos_scores=oos, fixed_selections=fixed_10,
            )
            cascades[mode][route] = {
                "stage1_lexical": run_cascade_curve(
                    feats, gains, fixes, breaks, dec, datasets, forced, ids_set,
                    stage1_lex, build_stage2_orders(feats, qids, oos), nli_counts,
                ),
                "stage1_confidence": run_cascade_curve(
                    feats, gains, fixes, breaks, dec, datasets, forced, ids_set,
                    stage1_conf, build_stage2_orders(feats, qids, oos), nli_counts,
                ),
            }

    min_rem_gen = min(initial_budget(cp[q]).remaining()["generated_tokens"] for q in qids)
    min_rem_calls = min(initial_budget(cp[q]).remaining()["llm_calls"] for q in qids)
    return {
        "questions": len(qids),
        "generation_caps": plan["generation_caps"],
        "prefix_caps": prefix_caps,
        "min_remaining_generated_tokens": int(min_rem_gen),
        "min_remaining_llm_calls": int(min_rem_calls),
        "full_review": full_review,
        "cot_minus_short": cot_minus_short,
        "reselected_oracle": reselected,
        "repair_match_breakdown": repair_brk,
        "gating_10pct": gating,
        "cascades": cascades,
    }


# ---------------------------------------------------------------------------
# 5. P0 Extra Checks: Q+Hide Selector Baseline & Llama 2-Block Routing Check
# ---------------------------------------------------------------------------

def analyze_p0_extra(native_dir: Path, runs_dir: Path) -> dict:
    sub_alloc_10 = read_json(runs_dir / "submission/allocations.json")["10"]

    # A. Return-or-Revise style independent-candidate selector using archived Q+Hide proposals
    q_hide_selector = {}
    for mkey, folder in MODEL_DIRS.items():
        cp = load_records(native_dir / folder / "checkpoints.jsonl")
        pred = load_records(native_dir / folder / "predictions.jsonl")
        fac_path = runs_dir / ("factorial" if mkey == "qwen" else "semantic") / folder / "factorial.jsonl"
        fac = load_records(fac_path)
        datasets: dict[str, list[str]] = defaultdict(list)
        for q in sorted(pred):
            datasets[pred[q]["dataset"]].append(q)
        datasets = dict(sorted(datasets.items()))
        elig = sorted(fac)
        lex_10 = set(sub_alloc_10[mkey][QUESTION_QUERY]["lexical"])
        conf_10 = set(sub_alloc_10[mkey][QUESTION_QUERY]["confidence"])

        # Compare Q+Show vs Q+Hide vs Q+Hide selective (only replace when draft is unmatched in combined evidence)
        # vs Q+Hide history-unmatched selective (only replace when draft was unmatched in history!)
        arm_ans = {
            "q_show": {},
            "q_hide_all": {},
            "q_hide_if_hist_unmatched": {},
            "q_hide_if_comb_unmatched": {},
        }
        for q in elig:
            r_show = fac[q]["reviews"]["question_visible"]
            r_hide = fac[q]["reviews"]["question_hidden"]
            rec = cp[q]
            hist_unm = not evidence_for(rec).grounded(rec["answer"])
            from rag_env import Passage
            ev_comb = evidence_for(rec, [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                                         for p in fac[q]["probes"]["question"]])
            comb_unm = not ev_comb.grounded(rec["answer"])
            arm_ans["q_show"][q] = r_show["answer"]
            arm_ans["q_hide_all"][q] = r_hide["answer"]
            arm_ans["q_hide_if_hist_unmatched"][q] = r_hide["answer"] if hist_unm else rec["answer"]
            arm_ans["q_hide_if_comb_unmatched"][q] = r_hide["answer"] if comb_unm else rec["answer"]

        # Also train a 5-fold CV learned Return-or-Revise style Q+Hide selector predicting F1(Q+Hide) - F1(first_answer)
        h_nli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / folder / "nli_scores.jsonl").items()}
        n_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli" / f"original_{folder}.jsonl")
        q_arm = load_records(runs_dir / "query_only" / folder / "question_only.jsonl")
        base_feats = post_retrieval_feature_map(cp, q_arm, n_nli, QUESTION_QUERY, h_nli, elig)
        sel_cols = PRE_RIDGE_COLS + ("comb_unmatched", "hide_differs_from_draft", "hide_proposal_matched")
        sel_feats = {}
        sel_y = {}
        for q in elig:
            r_hide = fac[q]["reviews"]["question_hidden"]
            rec = cp[q]
            ev_comb = evidence_for(rec, [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0))
                                         for p in fac[q]["probes"]["question"]])
            comb_u = float(not ev_comb.grounded(rec["answer"]))
            differs = float(normalize_answer(r_hide["answer"]) != normalize_answer(rec["answer"]))
            sel_feats[q] = {
                **base_feats[q],
                "comb_unmatched": comb_u,
                "hide_differs_from_draft": differs,
                "hide_proposal_matched": float(bool(r_hide.get("proposal_matched", True))),
            }
            sel_y[q] = token_f1(r_hide["answer"], pred[q]["golden_answers"]) - pred[q]["f1"]
        fold_of = {q: int(hashlib.sha256(normalize_answer(cp[q]["question"]).encode()).digest()[0]) % 5 for q in elig}
        oof_sel = {}
        for kfold in range(5):
            tr = [q for q in elig if fold_of[q] != kfold]
            va = [q for q in elig if fold_of[q] == kfold]
            mod = fit_ridge_post({q: sel_feats[q] for q in tr}, {q: sel_y[q] for q in tr}, sel_cols)
            for q in va:
                oof_sel[q] = predict_ridge_post(sel_feats[q], mod)
        arm_ans["q_hide_learned_cv5"] = {
            q: (fac[q]["reviews"]["question_hidden"]["answer"] if oof_sel[q] > 0.0 else cp[q]["answer"])
            for q in elig
        }

        effects = {}
        counts = {}
        for sub_name, id_set in (("all_eligible", set(elig)), ("lexical_10pct", lex_10), ("confidence_10pct", conf_10)):
            for rule, amap in arm_ans.items():
                gains = {q: token_f1(amap[q], pred[q]["golden_answers"]) - pred[q]["f1"] for q in id_set}
                fixes = sum(exact_match(amap[q], pred[q]["golden_answers"]) > pred[q]["em"] for q in id_set)
                breaks = sum(exact_match(amap[q], pred[q]["golden_answers"]) < pred[q]["em"] for q in id_set)
                effects[(sub_name, rule)] = gains
                counts[(sub_name, rule)] = {"em_fixes": int(fixes), "em_breaks": int(breaks)}
            for rule in ("q_hide_all", "q_hide_if_hist_unmatched", "q_hide_if_comb_unmatched", "q_hide_learned_cv5"):
                effects[(sub_name, f"{rule}_minus_q_show")] = {
                    q: effects[(sub_name, rule)][q] - effects[(sub_name, "q_show")][q] for q in id_set
                }
        bands = paired_effects(effects, datasets)
        q_hide_selector[mkey] = {
            sub_name: {
                "arms": {
                    rule: {"delta_macro_f1": bands[(sub_name, rule)], **counts[(sub_name, rule)]}
                    for rule in arm_ans
                },
                "minus_q_show": {
                    rule: bands[(sub_name, f"{rule}_minus_q_show")]
                    for rule in ("q_hide_all", "q_hide_if_hist_unmatched", "q_hide_if_comb_unmatched", "q_hide_learned_cv5")
                },
            }
            for sub_name in ("all_eligible", "lexical_10pct", "confidence_10pct")
        }

    # B. Llama two-block collection consistency check (2,402 original_factorial vs 721 cached_visible_new_hidden)
    l_folder = MODEL_DIRS["llama"]
    l_pred = load_records(native_dir / l_folder / "predictions.jsonl")
    l_fac = load_records(runs_dir / "semantic" / l_folder / "factorial.jsonl")
    blocks: dict[str, list[str]] = defaultdict(list)
    for q, row in sorted(l_fac.items()):
        blocks[row.get("source", "original_factorial")].append(q)

    llama_blocks = {}
    for bname, bqids in sorted(blocks.items()):
        bset = set(bqids)
        b_ds: dict[str, list[str]] = defaultdict(list)
        for q in bqids:
            b_ds[l_pred[q]["dataset"]].append(q)
        b_ds = dict(sorted(b_ds.items()))
        eff = {}
        cnts = {}
        for route, arm_key in ((QUESTION_QUERY, "question_visible"), (ANSWER_QUERY, "answer_visible")):
            for gate in ("lexical", "confidence", "hybrid"):
                chosen = set(sub_alloc_10["llama"][route][gate]) & bset
                gains = {
                    q: token_f1(l_fac[q]["reviews"][arm_key]["answer"], l_pred[q]["golden_answers"]) - l_pred[q]["f1"]
                    for q in chosen
                }
                eff[(route, gate)] = gains
                cnts[(route, gate)] = {
                    "selected": len(chosen),
                    "em_fixes": sum(exact_match(l_fac[q]["reviews"][arm_key]["answer"], l_pred[q]["golden_answers"]) > l_pred[q]["em"] for q in chosen),
                    "em_breaks": sum(exact_match(l_fac[q]["reviews"][arm_key]["answer"], l_pred[q]["golden_answers"]) < l_pred[q]["em"] for q in chosen),
                }
        bands = paired_effects(eff, b_ds)
        llama_blocks[bname] = {
            "n_block": len(bqids),
            "routes": {
                route: {
                    gate: {"delta_macro_f1": bands[(route, gate)], **cnts[(route, gate)]}
                    for gate in ("lexical", "confidence", "hybrid")
                }
                for route in (QUESTION_QUERY, ANSWER_QUERY)
            },
        }

    return {"q_hide_selector": q_hide_selector, "llama_block_routing": llama_blocks}


def analyze_history_depth_ablation(native_dir: Path, runs_dir: Path) -> dict | None:
    d_dir = runs_dir / "history_depth_ablation"
    if not (d_dir / "protocol.json").is_file():
        return None
    plan = read_json(d_dir / "protocol.json")
    rev_data = {}
    for rev in ("llama", "qwen"):
        p = d_dir / f"reviewer_{rev}.jsonl"
        if p.is_file():
            rows = load_records(p)
            if len(rows) >= plan["total_questions"]:
                rev_data[rev] = rows
    if not rev_data:
        return None
    pred = load_records(native_dir / MODEL_DIRS["llama"] / "predictions.jsonl")
    subsets = {
        "all_300": plan["question_ids"],
        "anchor_fixes": plan["anchor_fixes"],
        "unrepaired_fill": plan["unrepaired_fill"],
    }
    out = {"total_questions": plan["total_questions"], "reviewers": {}}
    for rev, rows in rev_data.items():
        rev_out = {}
        for sub_name, qids in subsets.items():
            sub_ds: dict[str, list[str]] = defaultdict(list)
            for q in qids:
                sub_ds[pred[q]["dataset"]].append(q)
            sub_ds = dict(sorted(sub_ds.items()))
            eff = {}
            lvl_stats = {}
            for h_lvl in ("h0", "h1", "hfull"):
                both = qa_only = np_only = 0
                np_raw = qa_raw = 0
                np_df1, qa_df1 = {}, {}
                mean_hist_p = []
                for q in qids:
                    a_np = rows[q]["arms"][f"{h_lvl}__no_probe"]
                    a_qa = rows[q]["arms"][f"{h_lvl}__qa_probe"]
                    f_np = int(a_np["returned_em"])
                    f_qa = int(a_qa["returned_em"])
                    both += int(f_np and f_qa)
                    qa_only += int((not f_np) and f_qa)
                    np_only += int(f_np and (not f_qa))
                    np_raw += int(a_np["raw_proposal_em"])
                    qa_raw += int(a_qa["raw_proposal_em"])
                    np_df1[q] = a_np["delta_f1"]
                    qa_df1[q] = a_qa["delta_f1"]
                    mean_hist_p.append(a_np["history_passages"])
                eff[(h_lvl, "no_probe")] = np_df1
                eff[(h_lvl, "qa_probe")] = qa_df1
                eff[(h_lvl, "qa_minus_np")] = {q: qa_df1[q] - np_df1[q] for q in qids}
                qa_tot = both + qa_only
                lvl_stats[h_lvl] = {
                    "n": len(qids),
                    "mean_history_passages": fmean(mean_hist_p) if mean_hist_p else 0.0,
                    "no_probe_fixes": both + np_only,
                    "qa_probe_fixes": qa_tot,
                    "no_probe_raw_em": np_raw,
                    "qa_probe_raw_em": qa_raw,
                    "fixed_both": both,
                    "fixed_qa_only": qa_only,
                    "fixed_np_only": np_only,
                    "per_q_survival_rate": (both / qa_tot) if qa_tot else 0.0,
                    "mean_no_probe_df1_pts": 100 * fmean(np_df1.values()) if qids else 0.0,
                    "mean_qa_probe_df1_pts": 100 * fmean(qa_df1.values()) if qids else 0.0,
                    "mean_qa_minus_np_pts": 100 * fmean(eff[(h_lvl, "qa_minus_np")].values()) if qids else 0.0,
                }
            # Fixed-sample paired contrasts across history depths (No-probe extraction jump & incremental DiD)
            eff["np_hfull_minus_h0"] = {q: eff[("hfull", "no_probe")][q] - eff[("h0", "no_probe")][q] for q in qids}
            eff["np_h1_minus_h0"] = {q: eff[("h1", "no_probe")][q] - eff[("h0", "no_probe")][q] for q in qids}
            eff["qa_hfull_minus_h0"] = {q: eff[("hfull", "qa_probe")][q] - eff[("h0", "qa_probe")][q] for q in qids}
            eff["did_h0_minus_hfull"] = {q: eff[("h0", "qa_minus_np")][q] - eff[("hfull", "qa_minus_np")][q] for q in qids}
            eff["did_h1_minus_hfull"] = {q: eff[("h1", "qa_minus_np")][q] - eff[("hfull", "qa_minus_np")][q] for q in qids}
            eff["did_h1_minus_h0"] = {q: eff[("h1", "qa_minus_np")][q] - eff[("h0", "qa_minus_np")][q] for q in qids}
            bands = paired_effects(eff, sub_ds)
            for h_lvl in ("h0", "h1", "hfull"):
                lvl_stats[h_lvl]["macro_no_probe"] = bands[(h_lvl, "no_probe")]
                lvl_stats[h_lvl]["macro_qa_probe"] = bands[(h_lvl, "qa_probe")]
                lvl_stats[h_lvl]["macro_qa_minus_np"] = bands[(h_lvl, "qa_minus_np")]
            lvl_stats["paired_contrasts"] = {
                k: bands[k]
                for k in ("np_hfull_minus_h0", "np_h1_minus_h0", "qa_hfull_minus_h0",
                          "did_h0_minus_hfull", "did_h1_minus_hfull", "did_h1_minus_h0")
            }
            rev_out[sub_name] = lvl_stats
        out["reviewers"][rev] = rev_out
    return out


def analyze_cascade_replicate(runs_dir: Path) -> dict | None:
    c_dir = runs_dir / "cascade_replicate"
    if not (c_dir / "protocol.json").is_file():
        return None
    plan = read_json(c_dir / "protocol.json")
    sh_p, th_p = c_dir / f"short_{QUESTION_QUERY}.jsonl", c_dir / f"thinking_{QUESTION_QUERY}.jsonl"
    if not (sh_p.is_file() and th_p.is_file()):
        return None
    rep = {"short": load_records(sh_p), "thinking": load_records(th_p)}
    if any(len(rep[m]) < plan["pool_size"] for m in ("short", "thinking")):
        return None

    r_dir = runs_dir / "reasoning_review_2048"
    r_plan = read_json(r_dir / "protocol.json")
    orig = {m: load_records(r_dir / f"{m}_{QUESTION_QUERY}.jsonl") for m in ("short", "thinking")}
    q_pred = load_records(runs_dir / "routing_study/confirmation/Qwen3-8B/predictions.jsonl")
    qids = r_plan["question_ids"]
    datasets: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        datasets[q_pred[q]["dataset"]].append(q)
    datasets = dict(sorted(datasets.items()))
    pool_ids = plan["question_ids"]
    sels = plan["preregistered_selections"]

    out = {"pool_size": len(pool_ids), "seed": plan["seed"], "modes": {}}
    for mode in ("short", "thinking"):
        flips = sum(normalize_answer(rep[mode][q]["answer"]) != normalize_answer(orig[mode][q]["answer"]) for q in pool_ids)
        closed = sum(rep[mode][q].get("thought_closed") is True for q in pool_ids) if mode == "thinking" else 0
        eff = {}
        counts = {}
        for gname, gids in sels.items():
            g_rep = {q: token_f1(rep[mode][q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in gids}
            g_ori = {q: token_f1(orig[mode][q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in gids}
            eff[(gname, "rep")] = g_rep
            eff[(gname, "ori")] = g_ori
            eff[(gname, "rep_minus_ori")] = {q: g_rep[q] - g_ori[q] for q in gids}
            counts[gname] = {
                "rep_em_fixes": sum(exact_match(rep[mode][q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"] for q in gids),
                "rep_em_breaks": sum(exact_match(rep[mode][q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"] for q in gids),
                "ori_em_fixes": sum(exact_match(orig[mode][q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"] for q in gids),
                "ori_em_breaks": sum(exact_match(orig[mode][q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"] for q in gids),
            }
        for gname in ("post_q_cov_gain_30", "post_lex_contra_qcov_30", "post_ridge_oos_30"):
            eff[(gname, "rep_minus_pre10")] = {
                q: eff[(gname, "rep")].get(q, 0.0) - eff[("pre_lexical_10", "rep")].get(q, 0.0) for q in qids
            }
        bands = paired_effects(eff, datasets)
        out["modes"][mode] = {
            "pool_answer_flips": flips,
            "pool_flip_rate": flips / len(pool_ids),
            "pool_closed_thoughts": closed,
            "gates": {
                gname: {
                    **counts[gname],
                    "rep_delta_macro_f1": bands[(gname, "rep")],
                    "ori_delta_macro_f1": bands[(gname, "ori")],
                    "rep_minus_ori": bands[(gname, "rep_minus_ori")],
                    **({"rep_minus_pre10": bands[(gname, "rep_minus_pre10")]}
                       if (gname, "rep_minus_pre10") in bands else {}),
                }
                for gname in sels
            },
        }
    return out


def _post_lex_cols() -> list[str]:
    return [c for c in POST_RIDGE_COLS if c not in PRE_RIDGE_COLS and not any(k in c for k in ("nli", "entail", "contra"))]


def _post_nli_cols() -> list[str]:
    return [c for c in POST_RIDGE_COLS if c not in PRE_RIDGE_COLS and any(k in c for k in ("nli", "entail", "contra"))]


def analyze_depth_ge1_and_features(native_dir: Path, runs_dir: Path) -> dict:
    """Layer D: Depth-0 vs. Depth>=1 decomposition, Post-Ridge feature ablation/weights, and post-retrieval Q vs Q+A."""
    q_folder = MODEL_DIRS["qwen"]
    o_cp = load_records(native_dir / q_folder / "checkpoints.jsonl")
    o_pred = load_records(native_dir / q_folder / "predictions.jsonl")
    o_qa = load_records(native_dir / q_folder / "outcomes.jsonl")
    o_q = load_records(runs_dir / "query_only" / q_folder / "question_only.jsonl")
    o_hnli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / q_folder / "nli_scores.jsonl").items()}
    o_nnli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/original_Qwen3-8B.jsonl")
    o_elig = sorted(q for q, r in o_cp.items() if budget_eligible(r))
    o_d1 = [q for q in o_elig if o_cp[q]["usage"]["retrieval_calls"] >= 1]

    lex_post = _post_lex_cols()
    nli_post = _post_nli_cols()

    models: dict[str, dict[str, dict]] = {}
    weights_out: dict[str, list[dict]] = {}
    for route, arm_o in ((QUESTION_QUERY, o_q), (ANSWER_QUERY, o_qa)):
        fo = post_retrieval_feature_map(o_cp, arm_o, o_nnli, route, o_hnli, o_elig)
        go = {q: token_f1(arm_o[q]["answer"], o_pred[q]["golden_answers"]) - o_pred[q]["f1"] for q in o_elig}
        models[route] = {
            "pre_15": fit_ridge_post(fo, go, PRE_15_NO_NLI),
            "pre_16": fit_ridge_post(fo, go, PRE_RIDGE_COLS),
            "pre_plus_lex": fit_ridge_post(fo, go, list(PRE_15_NO_NLI) + lex_post),  # True 0-NLI: 15 pre + 6 lex/cov = 21
            "pre16_plus_lex": fit_ridge_post(fo, go, list(PRE_RIDGE_COLS) + lex_post),
            "pre_plus_nli": fit_ridge_post(fo, go, list(PRE_RIDGE_COLS) + nli_post),
            "full_25": fit_ridge_post(fo, go, POST_RIDGE_COLS),
            "d1_full_25": fit_ridge_post({q: fo[q] for q in o_d1}, {q: go[q] for q in o_d1}, POST_RIDGE_COLS),
        }
        mf = models[route]["full_25"]
        pairs = sorted(zip(mf["cols"], mf["w"], strict=True), key=lambda x: abs(x[1]), reverse=True)
        def _grp(c: str) -> str:
            if c == "hist_p_entail":
                return "hist_nli"
            if c in PRE_15_NO_NLI:
                return "pre_15"
            return "post_nli" if c in nli_post else "post_lex"
        weights_out[route] = [{"feature": col, "weight": float(w), "group": _grp(col)} for col, w in pairs]

    # 0. Depth-0-first naive baselines on Original-3,125 (both Qwen and Llama)
    o_alloc10_all = read_json(runs_dir / "submission/allocations.json")["10"]
    orig_depth0_baselines = {}
    for mkey, mfolder in MODEL_DIRS.items():
        m_cp = load_records(native_dir / mfolder / "checkpoints.jsonl")
        m_pred = load_records(native_dir / mfolder / "predictions.jsonl")
        m_qa = load_records(native_dir / mfolder / "outcomes.jsonl")
        m_q = load_records(runs_dir / "query_only" / mfolder / "question_only.jsonl")
        m_elig = sorted(q for q, r in m_cp.items() if budget_eligible(r))
        m_ds: dict[str, list[str]] = defaultdict(list)
        for q in sorted(m_pred):
            m_ds[m_pred[q]["dataset"]].append(q)
        m_ds = dict(sorted(m_ds.items()))
        m_forced = {q: m_cp[q]["forced"] for q in m_elig}
        m_ord_d0r = {q: (1 if m_cp[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("d0_rand", q)) for q in m_elig}
        _, m_sel_d0r = select_two_stage(m_ord_d0r, m_ord_d0r, m_ds, m_forced, set(m_elig), 10, 10)
        orig_depth0_baselines[mkey] = {}
        for route, arm_m in ((QUESTION_QUERY, m_q), (ANSWER_QUERY, m_qa)):
            gains = {q: token_f1(arm_m[q]["answer"], m_pred[q]["golden_answers"]) - m_pred[q]["f1"] for q in m_elig}
            fixes = {q: int(exact_match(arm_m[q]["answer"], m_pred[q]["golden_answers"]) > m_pred[q]["em"]) for q in m_elig}
            brks = {q: int(exact_match(arm_m[q]["answer"], m_pred[q]["golden_answers"]) < m_pred[q]["em"]) for q in m_elig}
            s_lex = o_alloc10_all[mkey][route]["lexical"]
            u_exp = uniform_expected_effects(gains, m_ds, m_forced, set(m_elig), 10)
            eff_m = {
                "uniform": u_exp,
                "depth0_rand_10": {q: gains[q] for q in m_sel_d0r},
                "pre_lex_10": {q: gains[q] for q in s_lex},
                "d0r_minus_uniform": {q: (gains[q] if q in m_sel_d0r else 0.0) - u_exp.get(q, 0.0) for q in m_elig},
                "lex_minus_d0r": {q: (gains[q] if q in s_lex else 0.0) - (gains[q] if q in m_sel_d0r else 0.0) for q in m_elig},
            }
            bm = paired_effects(eff_m, m_ds)
            orig_depth0_baselines[mkey][route] = {
                "uniform": {"delta_macro_f1": bm["uniform"]},
                "depth0_rand_10": {"delta_macro_f1": bm["depth0_rand_10"], "em_fixes": sum(fixes[q] for q in m_sel_d0r), "em_breaks": sum(brks[q] for q in m_sel_d0r)},
                "pre_lex_10": {"delta_macro_f1": bm["pre_lex_10"], "em_fixes": sum(fixes[q] for q in s_lex), "em_breaks": sum(brks[q] for q in s_lex)},
                "d0r_minus_uniform": bm["d0r_minus_uniform"],
                "lex_minus_d0r": bm["lex_minus_d0r"],
            }

    # 1. Confirmation 3,125 Short-32 Depth=0 vs Depth>=1
    q_conf = runs_dir / "routing_study/confirmation" / q_folder
    q_base = read_study(q_conf)
    q_cp = load_records(q_conf / "checkpoints.jsonl")
    q_pred = load_records(q_conf / "predictions.jsonl")
    q_qa = load_records(q_conf / "outcomes.jsonl")
    q_q = load_records(runs_dir / "routing_study/confirmation_questions" / q_folder / "question_only.jsonl")
    q_elig_all = sorted(q for q, r in q_cp.items() if budget_eligible(r))
    q_d0_all = [q for q in q_elig_all if q_cp[q]["usage"]["retrieval_calls"] == 0]
    q_d1_all = [q for q in q_elig_all if q_cp[q]["usage"]["retrieval_calls"] >= 1]
    q_ds_all: dict[str, list[str]] = defaultdict(list)
    for q in sorted(q_pred):
        q_ds_all[q_pred[q]["dataset"]].append(q)
    q_ds_all = dict(sorted(q_ds_all.items()))
    q_forced_all = {q: q_cp[q]["forced"] for q in q_elig_all}
    q_lex_pos = {q: -i for rd in q_base["ranked"].values() for i, q in enumerate(rd["lexical"])}
    q_s1_all = {q: (q_lex_pos[q],) for q in q_elig_all}
    _, sel_lex10_all = select_two_stage(q_s1_all, q_s1_all, q_ds_all, q_forced_all, set(q_elig_all), 10, 10)
    q_ord_d0r = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("d0_rand", q)) for q in q_elig_all}
    q_ord_d0l = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, q_lex_pos[q]) for q in q_elig_all}
    _, sel_d0r_all = select_two_stage(q_ord_d0r, q_ord_d0r, q_ds_all, q_forced_all, set(q_elig_all), 10, 10)
    _, sel_d0l_all = select_two_stage(q_ord_d0l, q_ord_d0l, q_ds_all, q_forced_all, set(q_elig_all), 10, 10)
    sel_d0_all = [q for q in sel_lex10_all if q_cp[q]["usage"]["retrieval_calls"] == 0]
    sel_d1_all = [q for q in sel_lex10_all if q_cp[q]["usage"]["retrieval_calls"] >= 1]
    d1_ds_all = {ds: [q for q in qs if q_cp[q]["usage"]["retrieval_calls"] >= 1] for ds, qs in q_ds_all.items()}
    _, sel_d1_only_all = select_two_stage(q_s1_all, q_s1_all, d1_ds_all, q_forced_all, set(q_d1_all), 10, 10)

    conf_3125_depth = {"n_depth0": len(q_d0_all), "n_depth_ge1": len(q_d1_all), "sel10_depth0": len(sel_d0_all), "sel10_depth_ge1": len(sel_d1_all), "routes": {}}
    for route, arm in ((QUESTION_QUERY, q_q), (ANSWER_QUERY, q_qa)):
        gains = {q: token_f1(arm[q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in q_elig_all}
        fixes = {q: int(exact_match(arm[q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"]) for q in q_elig_all}
        brks = {q: int(exact_match(arm[q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"]) for q in q_elig_all}
        u_exp_c = uniform_expected_effects(gains, q_ds_all, q_forced_all, set(q_elig_all), 10)
        eff_all = paired_effects({
            "uniform": u_exp_c,
            "all_10": {q: gains[q] for q in sel_lex10_all},
            "depth0_rand_10": {q: gains[q] for q in sel_d0r_all},
            "depth0_lex_10": {q: gains[q] for q in sel_d0l_all},
            "d0r_minus_uniform": {q: (gains[q] if q in sel_d0r_all else 0.0) - u_exp_c.get(q, 0.0) for q in q_elig_all},
            "lex_minus_d0r": {q: (gains[q] if q in sel_lex10_all else 0.0) - (gains[q] if q in sel_d0r_all else 0.0) for q in q_elig_all},
            "contrib_d0": {q: gains[q] for q in sel_d0_all},
            "contrib_d1": {q: gains[q] for q in sel_d1_all},
        }, q_ds_all)
        eff_d1 = paired_effects({
            "d1_lex10": {q: gains[q] for q in sel_d1_only_all},
            "d1_full": {q: gains[q] for q in q_d1_all},
        }, d1_ds_all)
        conf_3125_depth["routes"][route] = {
            "uniform": {"delta_macro_f1": eff_all["uniform"]},
            "all_10": {"delta_macro_f1": eff_all["all_10"], "em_fixes": sum(fixes[q] for q in sel_lex10_all), "em_breaks": sum(brks[q] for q in sel_lex10_all)},
            "depth0_rand_10": {"delta_macro_f1": eff_all["depth0_rand_10"], "em_fixes": sum(fixes[q] for q in sel_d0r_all), "em_breaks": sum(brks[q] for q in sel_d0r_all)},
            "depth0_lex_10": {"delta_macro_f1": eff_all["depth0_lex_10"], "em_fixes": sum(fixes[q] for q in sel_d0l_all), "em_breaks": sum(brks[q] for q in sel_d0l_all)},
            "d0r_minus_uniform": eff_all["d0r_minus_uniform"],
            "lex_minus_d0r": eff_all["lex_minus_d0r"],
            "contrib_d0": {"delta_macro_f1": eff_all["contrib_d0"], "em_fixes": sum(fixes[q] for q in sel_d0_all), "em_breaks": sum(brks[q] for q in sel_d0_all)},
            "contrib_d1": {"delta_macro_f1": eff_all["contrib_d1"], "em_fixes": sum(fixes[q] for q in sel_d1_all), "em_breaks": sum(brks[q] for q in sel_d1_all)},
            "d1_only_lex10": {"delta_macro_f1": eff_d1["d1_lex10"], "em_fixes": sum(fixes[q] for q in sel_d1_only_all), "em_breaks": sum(brks[q] for q in sel_d1_only_all)},
            "d1_only_full": {"delta_macro_f1": eff_d1["d1_full"], "em_fixes": sum(fixes[q] for q in q_d1_all), "em_breaks": sum(brks[q] for q in q_d1_all)},
        }

    # 2. Qwen 1,000 Thinking (2,048): Feature-group ablation, Depth>=1-only cascade, and Post-Ridge Q minus Q+A
    r_dir = runs_dir / "reasoning_review_2048"
    q_plan = read_json(r_dir / "protocol.json")
    qids = q_plan["question_ids"]
    q_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/reasoning_1000_Qwen3-8B.jsonl")
    q_hnli = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in q_nli.items()}
    q_ds: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        q_ds[q_pred[q]["dataset"]].append(q)
    q_ds = dict(sorted(q_ds.items()))
    q_forced = {q: q_cp[q]["forced"] for q in qids}
    q_s1 = {q: (q_lex_pos[q],) for q in qids}
    d1_1k = [q for q in qids if q_cp[q]["usage"]["retrieval_calls"] >= 1]
    d0_1k = [q for q in qids if q_cp[q]["usage"]["retrieval_calls"] == 0]
    d1_1k_ds = {ds: [q for q in qs if q_cp[q]["usage"]["retrieval_calls"] >= 1] for ds, qs in q_ds.items()}

    feat_ablation = {}
    depth_ge1_1k = {"n_depth0": len(d0_1k), "n_depth_ge1": len(d1_1k), "routes": {}}
    sel_post30_by_r = {}
    gains_by_r = {}
    for route, probe_rows in ((QUESTION_QUERY, q_q), (ANSWER_QUERY, q_qa)):
        dec = load_records(r_dir / f"thinking_{route}.jsonl")
        f1k = post_retrieval_feature_map(q_cp, probe_rows, q_nli, route, q_hnli, qids)
        gains = {q: token_f1(dec[q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in qids}
        fixes = {q: int(exact_match(dec[q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"]) for q in qids}
        brks = {q: int(exact_match(dec[q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"]) for q in qids}
        gains_by_r[route] = gains

        _, sel_lex10 = select_two_stage(q_s1, q_s1, q_ds, q_forced, set(qids), 10, 10)
        q_ord_d0r_1k = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("d0_rand", q)) for q in qids}
        _, sel_d0r10 = select_two_stage(q_ord_d0r_1k, q_ord_d0r_1k, q_ds, q_forced, set(qids), 10, 10)
        sels = {"pre_lex_10": sel_lex10, "depth0_rand_10": sel_d0r10}
        for gname in ("pre_15", "pre_16", "pre_plus_lex", "pre16_plus_lex", "pre_plus_nli", "full_25"):
            sc = {q: predict_ridge_post(f1k[q], models[route][gname]) for q in qids}
            ord_g = {q: (sc[q], tie_hash(f"grp_{gname}", q)) for q in qids}
            _, sels[gname] = select_two_stage(q_s1, ord_g, q_ds, q_forced, set(qids), 30, 10)
        sel_post30_by_r[route] = sels["full_25"]
        eff_g = {k: {q: gains[q] for q in ids} for k, ids in sels.items()}
        eff_g["lex_minus_pre15"] = {q: eff_g["pre_plus_lex"].get(q, 0.0) - eff_g["pre_15"].get(q, 0.0) for q in qids}
        eff_g["lex_minus_pre16"] = {q: eff_g["pre_plus_lex"].get(q, 0.0) - eff_g["pre_16"].get(q, 0.0) for q in qids}
        eff_g["lex_minus_lex10"] = {q: eff_g["pre_plus_lex"].get(q, 0.0) - eff_g["pre_lex_10"].get(q, 0.0) for q in qids}
        eff_g["lex_minus_d0r"] = {q: eff_g["pre_plus_lex"].get(q, 0.0) - eff_g["depth0_rand_10"].get(q, 0.0) for q in qids}
        eff_g["full_minus_lex"] = {q: eff_g["full_25"].get(q, 0.0) - eff_g["pre_plus_lex"].get(q, 0.0) for q in qids}
        eff_g["full_minus_pre15"] = {q: eff_g["full_25"].get(q, 0.0) - eff_g["pre_15"].get(q, 0.0) for q in qids}
        eff_g["full_minus_pre16"] = {q: eff_g["full_25"].get(q, 0.0) - eff_g["pre_16"].get(q, 0.0) for q in qids}
        # Depth-0 vs Depth>=1 decomposition of full_25 and pre_plus_lex (true 0-NLI)
        f25_d0 = [q for q in sels["full_25"] if q_cp[q]["usage"]["retrieval_calls"] == 0]
        f25_d1 = [q for q in sels["full_25"] if q_cp[q]["usage"]["retrieval_calls"] >= 1]
        l21_d0 = [q for q in sels["pre_plus_lex"] if q_cp[q]["usage"]["retrieval_calls"] == 0]
        l21_d1 = [q for q in sels["pre_plus_lex"] if q_cp[q]["usage"]["retrieval_calls"] >= 1]
        eff_g["full_from_d0"] = {q: gains[q] for q in f25_d0}
        eff_g["full_from_d1"] = {q: gains[q] for q in f25_d1}
        eff_g["lex21_from_d0"] = {q: gains[q] for q in l21_d0}
        eff_g["lex21_from_d1"] = {q: gains[q] for q in l21_d1}
        bands_g = paired_effects(eff_g, q_ds)
        feat_ablation[route] = {
            "groups": {
                k: {"delta_macro_f1": bands_g[k], "em_fixes": sum(fixes[q] for q in sels[k]), "em_breaks": sum(brks[q] for q in sels[k])}
                for k in ("depth0_rand_10", "pre_lex_10", "pre_15", "pre_16", "pre_plus_lex", "pre16_plus_lex", "pre_plus_nli", "full_25")
            },
            "contrasts": {k: bands_g[k] for k in ("lex_minus_pre15", "lex_minus_pre16", "lex_minus_lex10", "lex_minus_d0r", "full_minus_lex", "full_minus_pre15", "full_minus_pre16")},
            "full_25_depth_split": {
                "n_d0": len(f25_d0), "n_d1": len(f25_d1),
                "from_d0": bands_g["full_from_d0"], "from_d1": bands_g["full_from_d1"],
            },
            "post_lex_21_depth_split": {
                "n_d0": len(l21_d0), "n_d1": len(l21_d1),
                "from_d0": bands_g["lex21_from_d0"], "from_d1": bands_g["lex21_from_d1"],
            },
        }

        # Strict depth >= 1 subset (n=734)
        ord_pre = {q: (predict_ridge_post(f1k[q], models[route]["pre_16"]), tie_hash("c_preridge", q)) for q in d1_1k}
        ord_qcov = {q: (f1k[q]["q_cov_gain"], tie_hash("c_qgain", q)) for q in d1_1k}
        ord_lex = {q: (predict_ridge_post(f1k[q], models[route]["pre_plus_lex"]), tie_hash("c_postlex", q)) for q in d1_1k}
        ord_full = {q: (predict_ridge_post(f1k[q], models[route]["full_25"]), tie_hash("c_ridge", q)) for q in d1_1k}
        ord_d1fit = {q: (predict_ridge_post(f1k[q], models[route]["d1_full_25"]), tie_hash("c_ridge_d1", q)) for q in d1_1k}
        _, s_d1_lex = select_two_stage(q_s1, q_s1, d1_1k_ds, q_forced, set(d1_1k), 10, 10)
        _, s_d1_pre = select_two_stage(q_s1, ord_pre, d1_1k_ds, q_forced, set(d1_1k), 30, 10)
        _, s_d1_qcov = select_two_stage(q_s1, ord_qcov, d1_1k_ds, q_forced, set(d1_1k), 30, 10)
        _, s_d1_plex = select_two_stage(q_s1, ord_lex, d1_1k_ds, q_forced, set(d1_1k), 30, 10)
        _, s_d1_post = select_two_stage(q_s1, ord_full, d1_1k_ds, q_forced, set(d1_1k), 30, 10)
        _, s_d1_d1fit = select_two_stage(q_s1, ord_d1fit, d1_1k_ds, q_forced, set(d1_1k), 30, 10)
        d1_sels = {
            "full_review": d1_1k, "pre_lex_10": s_d1_lex, "pre_ridge_in30": s_d1_pre,
            "post_qcov_30": s_d1_qcov, "post_lex_30": s_d1_plex, "post_ridge_30": s_d1_post, "post_d1fit_30": s_d1_d1fit,
        }
        eff_d1k = {k: {q: gains[q] for q in ids} for k, ids in d1_sels.items()}
        eff_d1k["post_minus_lex"] = {q: eff_d1k["post_ridge_30"].get(q, 0.0) - eff_d1k["pre_lex_10"].get(q, 0.0) for q in d1_1k}
        eff_d1k["post_minus_pre"] = {q: eff_d1k["post_ridge_30"].get(q, 0.0) - eff_d1k["pre_ridge_in30"].get(q, 0.0) for q in d1_1k}
        eff_d1k["postlex_minus_lex"] = {q: eff_d1k["post_lex_30"].get(q, 0.0) - eff_d1k["pre_lex_10"].get(q, 0.0) for q in d1_1k}
        bands_d1k = paired_effects(eff_d1k, d1_1k_ds)
        depth_ge1_1k["routes"][route] = {
            "gates": {
                k: {"delta_macro_f1": bands_d1k[k], "em_fixes": sum(fixes[q] for q in ids), "em_breaks": sum(brks[q] for q in ids)}
                for k, ids in d1_sels.items()
            },
            "contrasts": {k: bands_d1k[k] for k in ("post_minus_lex", "post_minus_pre", "postlex_minus_lex")},
        }

    # Direct paired Q minus Q+A under Post-Ridge (p=30%) on 1,000 Thinking
    q_minus_qa_post = paired_effects({
        "post30_Q_minus_QA": {
            q: (gains_by_r[QUESTION_QUERY][q] if q in sel_post30_by_r[QUESTION_QUERY] else 0.0)
               - (gains_by_r[ANSWER_QUERY][q] if q in sel_post30_by_r[ANSWER_QUERY] else 0.0)
            for q in qids
        }
    }, q_ds)["post30_Q_minus_QA"]

    return {
        "original_3125_depth0_baselines": orig_depth0_baselines,
        "confirmation_3125_depth_split": conf_3125_depth,
        "qwen_1000_thinking_depth_ge1": depth_ge1_1k,
        "post_ridge_feature_weights": weights_out,
        "post_ridge_feature_ablation": feat_ablation,
        "post_ridge_30_Q_minus_QA": q_minus_qa_post,
    }


def analyze_equal_retrieval_control(runs_dir: Path) -> dict | None:
    """Experiment D1: Equal-retrieval-budget pre-retrieval control (top-9 = 900 slots) + measured RTX 4090 latency."""
    d1_dir = runs_dir / "equal_retrieval_control"
    if not (d1_dir / "protocol.json").is_file() or not (d1_dir / "top9_thinking.jsonl").is_file():
        return None
    plan = read_json(d1_dir / "protocol.json")
    r_plan = read_json(runs_dir / "reasoning_review_2048/protocol.json")
    q_pred = load_records(runs_dir / "routing_study/confirmation/Qwen3-8B/predictions.jsonl")
    qids = r_plan["question_ids"]
    q_ds: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        q_ds[q_pred[q]["dataset"]].append(q)
    q_ds = dict(sorted(q_ds.items()))

    base_thk = load_records(runs_dir / "reasoning_review_2048/thinking_question_only.jsonl")
    top9_thk = load_records(d1_dir / "top9_thinking.jsonl")
    top9_sh = load_records(d1_dir / "top9_short.jsonl")
    dual_thk = load_records(d1_dir / "dual_q_qa_thinking.jsonl")

    def scores(rows):
        g = {q: token_f1(rows[q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in rows}
        fx = {q: int(exact_match(rows[q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"]) for q in rows}
        bk = {q: int(exact_match(rows[q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"]) for q in rows}
        return g, fx, bk

    g_base, fx_base, bk_base = scores(base_thk)
    g_top9, fx_top9, bk_top9 = scores(top9_thk)
    g_top9s, fx_top9s, bk_top9s = scores(top9_sh)
    g_dual, fx_dual, bk_dual = scores(dual_thk)

    sels = plan["selections"]
    eff = {"post_ridge_30_k3": {q: g_base[q] for q in sels["post_ridge_oos_30"]}}
    meta = {
        "post_ridge_30_k3": {
            "em_fixes": sum(fx_base[q] for q in sels["post_ridge_oos_30"]),
            "em_breaks": sum(bk_base[q] for q in sels["post_ridge_oos_30"]),
            "mean_prompt_tokens": fmean(base_thk[q]["prompt_tokens"] for q in sels["post_ridge_oos_30"]),
            "mean_gen_tokens": fmean(base_thk[q]["generated_tokens"] for q in sels["post_ridge_oos_30"]),
        }
    }
    for name in ("pre_lexical_10", "pre_nli_10", "pre_ridge_oos_10", "pre_ridge_in_p30"):
        ids = sels[name]
        for suffix, gmap, fmap, bmap, raw in (
            ("k3", g_base, fx_base, bk_base, base_thk),
            ("top9", g_top9, fx_top9, bk_top9, top9_thk),
            ("top9_short", g_top9s, fx_top9s, bk_top9s, top9_sh),
            ("dual", g_dual, fx_dual, bk_dual, dual_thk),
        ):
            key = f"{name}_{suffix}"
            eff[key] = {q: gmap[q] for q in ids}
            meta[key] = {
                "em_fixes": sum(fmap[q] for q in ids),
                "em_breaks": sum(bmap[q] for q in ids),
                "mean_prompt_tokens": fmean(raw[q]["prompt_tokens"] for q in ids),
                "mean_gen_tokens": fmean(raw[q]["generated_tokens"] for q in ids),
            }
            if suffix in ("top9", "dual"):
                eff[f"post30_minus_{key}"] = {q: eff["post_ridge_30_k3"].get(q, 0.0) - eff[key].get(q, 0.0) for q in qids}

    bands = paired_effects(eff, q_ds)
    ret_lat = read_json(d1_dir / "retrieval_latency.json") if (d1_dir / "retrieval_latency.json").is_file() else {}
    nli_lat = read_json(d1_dir / "nli_latency.json") if (d1_dir / "nli_latency.json").is_file() else {}
    llm_lat = read_json(d1_dir / "llm_latency.json") if (d1_dir / "llm_latency.json").is_file() else {}

    # Compute exact hardware-matched end-to-end latency per question (batched ms/q) at 10% LLM review
    e2e = {}
    if ret_lat and nli_lat and llm_lat:
        r3 = ret_lat["k3_batch32_ms_per_query"]
        r9 = ret_lat["k9_batch32_ms_per_query"]
        nli_p = nli_lat["batch64_ms_per_pair"]
        # Use dual_q_qa_thinking (~849 prompt tok, 710 ms) as close upper bound for k=3 (~620 prompt tok) & top9_thinking (912.6 ms) for k=9
        llm_k3 = llm_lat["dual_q_qa_thinking"]["batched_ms_per_review"]
        llm_k9 = llm_lat["top9_thinking"]["batched_ms_per_review"]
        e2e = {
            "pre_lex_10_k3_ms_per_q": round(0.10 * r3 + 0.10 * llm_k3, 1),
            "pre_lex_10_top9_ms_per_q": round(0.10 * r9 + 0.10 * llm_k9, 1),
            "post_lex_30_noNLI_k3_ms_per_q": round(0.30 * r3 + 0.10 * llm_k3, 1),
            "post_ridge_30_k3_ms_per_q": round(0.30 * r3 + 0.74 * nli_p + 0.10 * llm_k3, 1),
            "post_ridge_50_k3_ms_per_q": round(0.50 * r3 + 1.16 * nli_p + 0.10 * llm_k3, 1),
            "components": {"ret_k3_ms": r3, "ret_k9_ms": r9, "nli_pair_ms": nli_p, "llm_k3_ms": llm_k3, "llm_k9_ms": llm_k9},
        }

    return {
        "union_size": plan["union_size"],
        "arms": {k: {"delta_macro_f1": bands[k], **meta[k]} for k in meta},
        "contrasts": {k: bands[k] for k in bands if k.startswith("post30_minus_")},
        "latency": {"retrieval": ret_lat, "nli": nli_lat, "llm": llm_lat, "e2e_batched": e2e},
    }


def analyze_fresh_cascade_eval(native_dir: Path, runs_dir: Path) -> dict | None:
    """Experiment D2: Locked cascade on untouched 1,000 confirmation states + pooled 2,000 confirmation thinking."""
    d2_dir = runs_dir / "fresh_cascade_eval"
    if not (d2_dir / "protocol.json").is_file() or not (d2_dir / "thinking_question_only.jsonl").is_file():
        return None
    plan = read_json(d2_dir / "protocol.json")
    qids = plan["question_ids"]
    pool30 = plan["stage1_pool_30"]

    q_folder = MODEL_DIRS["qwen"]
    o_cp = load_records(native_dir / q_folder / "checkpoints.jsonl")
    o_pred = load_records(native_dir / q_folder / "predictions.jsonl")
    o_q = load_records(runs_dir / "query_only" / q_folder / "question_only.jsonl")
    o_hnli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / q_folder / "nli_scores.jsonl").items()}
    o_nnli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/original_Qwen3-8B.jsonl")
    o_elig = sorted(q for q, r in o_cp.items() if budget_eligible(r))
    o_feats = post_retrieval_feature_map(o_cp, o_q, o_nnli, QUESTION_QUERY, o_hnli, o_elig)
    o_gains = {q: token_f1(o_q[q]["answer"], o_pred[q]["golden_answers"]) - o_pred[q]["f1"] for q in o_elig}

    lex_post = _post_lex_cols()
    m_pre15 = fit_ridge_post(o_feats, o_gains, PRE_15_NO_NLI)
    m_pre = fit_ridge_post(o_feats, o_gains, PRE_RIDGE_COLS)
    m_lex = fit_ridge_post(o_feats, o_gains, list(PRE_15_NO_NLI) + lex_post)  # True 0-NLI (15 pre + 6 post = 21)
    m_full = fit_ridge_post(o_feats, o_gains, POST_RIDGE_COLS)

    q_conf = runs_dir / "routing_study/confirmation" / q_folder
    q_base = read_study(q_conf)
    q_cp = load_records(q_conf / "checkpoints.jsonl")
    q_pred = load_records(q_conf / "predictions.jsonl")
    q_q = load_records(runs_dir / "routing_study/confirmation_questions" / q_folder / "question_only.jsonl")
    nli300 = load_records(d2_dir / "fresh_nli_300.jsonl")
    hnli300 = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in nli300.items()}

    q_ds: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        q_ds[q_pred[q]["dataset"]].append(q)
    q_ds = dict(sorted(q_ds.items()))
    q_forced = {q: q_cp[q]["forced"] for q in qids}
    q_lex_pos = {q: -i for rd in q_base["ranked"].values() for i, q in enumerate(rd["lexical"])}
    s1_lex = {q: (q_lex_pos[q],) for q in qids}
    s2_d0r = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("d0_rand", q)) for q in qids}
    s2_d0l = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, q_lex_pos[q]) for q in qids}

    # Pre-15 needs ZERO NLI so it can score all 1,000 Slice #2 states directly
    dummy_nli2 = {q: {"history": [], QUESTION_QUERY: []} for q in qids}
    dummy_hnli2 = {q: 0.0 for q in qids}
    f2_all_pre15 = post_retrieval_feature_map(q_cp, q_q, dummy_nli2, QUESTION_QUERY, dummy_hnli2, qids)
    ord_pre15 = {q: (predict_ridge_post(f2_all_pre15[q], m_pre15), tie_hash("c_pre15", q)) for q in qids}

    f300 = post_retrieval_feature_map(q_cp, q_q, nli300, QUESTION_QUERY, hnli300, pool30)
    ord_pre = {q: (predict_ridge_post(f300[q], m_pre) if q in f300 else -1e9, tie_hash("c_preridge", q)) for q in qids}
    ord_qcov = {q: (f300[q]["q_cov_gain"] if q in f300 else -1e9, tie_hash("c_qgain", q)) for q in qids}
    ord_lex = {q: (predict_ridge_post(f300[q], m_lex) if q in f300 else -1e9, tie_hash("c_postlex", q)) for q in qids}
    ord_full = {q: (predict_ridge_post(f300[q], m_full) if q in f300 else -1e9, tie_hash("c_ridge", q)) for q in qids}

    _, s_lex10 = select_two_stage(s1_lex, s1_lex, q_ds, q_forced, set(qids), 10, 10)
    _, s_d0r10 = select_two_stage(s2_d0r, s2_d0r, q_ds, q_forced, set(qids), 10, 10)
    _, s_d0l10 = select_two_stage(s2_d0l, s2_d0l, q_ds, q_forced, set(qids), 10, 10)
    _, s_pre15_10 = select_two_stage(ord_pre15, ord_pre15, q_ds, q_forced, set(qids), 10, 10)
    _, s_pre15_in30 = select_two_stage(s1_lex, ord_pre15, q_ds, q_forced, set(qids), 30, 10)
    _, s_pre_in30 = select_two_stage(s1_lex, ord_pre, q_ds, q_forced, set(qids), 30, 10)
    _, s_qcov30 = select_two_stage(s1_lex, ord_qcov, q_ds, q_forced, set(qids), 30, 10)
    _, s_postlex30 = select_two_stage(s1_lex, ord_lex, q_ds, q_forced, set(qids), 30, 10)
    _, s_post30 = select_two_stage(s1_lex, ord_full, q_ds, q_forced, set(qids), 30, 10)
    sel_map = {
        "pre_lexical_10": s_lex10,
        "pre_15_in_p30": s_pre15_in30,
        "pre_ridge_in_p30": s_pre_in30,
        "post_q_cov_gain_30": s_qcov30,
        "post_lex_ridge_30": s_postlex30,
        "post_ridge_oos_30": s_post30,
    }
    e2_extra_path = runs_dir / "e2_cascade_completion/s2_extra_k3_thinking.jsonl"
    e2_extra_think = load_records(e2_extra_path) if e2_extra_path.is_file() else {}
    if e2_extra_think:
        sel_map_think = {
            "depth0_rand_10": s_d0r10,
            "depth0_lex_10": s_d0l10,
            "pre_15_oos_10": s_pre15_10,
            **sel_map,
        }
    else:
        sel_map_think = sel_map

    modes_out = {}
    d2_gains = {}
    for mode in ("short", "thinking"):
        dec = load_records(d2_dir / f"{mode}_{QUESTION_QUERY}.jsonl")
        if mode == "thinking" and e2_extra_think:
            dec = {**dec, **e2_extra_think}
        active_sels = sel_map_think if mode == "thinking" else sel_map
        gains = {q: r["delta_f1"] for q, r in dec.items()}
        fixes = {q: r["em_fix"] for q, r in dec.items()}
        brks = {q: r["em_break"] for q, r in dec.items()}
        d2_gains[mode] = (gains, fixes, brks)
        eff = {k: {q: gains[q] for q in ids} for k, ids in active_sels.items()}
        contrast_pairs = [
            ("post_minus_lex", "post_ridge_oos_30", "pre_lexical_10"),
            ("post_minus_pre15", "post_ridge_oos_30", "pre_15_in_p30"),
            ("post_minus_pre", "post_ridge_oos_30", "pre_ridge_in_p30"),
            ("post_minus_qcov", "post_ridge_oos_30", "post_q_cov_gain_30"),
            ("postlex_minus_lex", "post_lex_ridge_30", "pre_lexical_10"),
            ("postlex_minus_pre15", "post_lex_ridge_30", "pre_15_in_p30"),
            ("postlex_minus_pre", "post_lex_ridge_30", "pre_ridge_in_p30"),
            ("postlex_minus_qcov", "post_lex_ridge_30", "post_q_cov_gain_30"),
        ]
        if "depth0_rand_10" in active_sels:
            contrast_pairs.extend([
                ("post_minus_d0r", "post_ridge_oos_30", "depth0_rand_10"),
                ("postlex_minus_d0r", "post_lex_ridge_30", "depth0_rand_10"),
                ("postlex_minus_pre15_oos", "post_lex_ridge_30", "pre_15_oos_10"),
                ("post_minus_pre15_oos", "post_ridge_oos_30", "pre_15_oos_10"),
            ])
        for cname, a, b in contrast_pairs:
            eff[cname] = {q: eff[a].get(q, 0.0) - eff[b].get(q, 0.0) for q in qids}
        bands = paired_effects(eff, q_ds)
        modes_out[mode] = {
            "closed_rate": sum(1 for q in pool30 if dec[q]["closed"]) / len(pool30),
            "gates": {
                k: {"delta_macro_f1": bands[k], "em_fixes": sum(fixes[q] for q in ids), "em_breaks": sum(brks[q] for q in ids)}
                for k, ids in active_sels.items()
            },
            "contrasts": {cname: bands[cname] for cname, _, _ in contrast_pairs},
        }

    # Pooled 2,000 disjoint confirmation states (Slice 1 reasoning_review_2048 + Slice 2 fresh_cascade_eval)
    r_dir = runs_dir / "reasoning_review_2048"
    r_plan = read_json(r_dir / "protocol.json")
    s1_qids = r_plan["question_ids"]
    assert not (set(s1_qids) & set(qids))
    r_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/reasoning_1000_Qwen3-8B.jsonl")
    r_hnli = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in r_nli.items()}
    s1_ds: dict[str, list[str]] = defaultdict(list)
    for q in s1_qids:
        s1_ds[q_pred[q]["dataset"]].append(q)
    s1_ds = dict(sorted(s1_ds.items()))
    s1_forced = {q: q_cp[q]["forced"] for q in s1_qids}
    s1_lex1 = {q: (q_lex_pos[q],) for q in s1_qids}
    s1_d0r = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("d0_rand", q)) for q in s1_qids}
    s1_d0l = {q: (1 if q_cp[q]["usage"]["retrieval_calls"] == 0 else 0, q_lex_pos[q]) for q in s1_qids}
    f1_1k = post_retrieval_feature_map(q_cp, q_q, r_nli, QUESTION_QUERY, r_hnli, s1_qids)
    o1_pre15 = {q: (predict_ridge_post(f1_1k[q], m_pre15), tie_hash("c_pre15", q)) for q in s1_qids}
    o1_pre = {q: (predict_ridge_post(f1_1k[q], m_pre), tie_hash("c_preridge", q)) for q in s1_qids}
    o1_qcov = {q: (f1_1k[q]["q_cov_gain"], tie_hash("c_qgain", q)) for q in s1_qids}
    o1_lex = {q: (predict_ridge_post(f1_1k[q], m_lex), tie_hash("c_postlex", q)) for q in s1_qids}
    o1_full = {q: (predict_ridge_post(f1_1k[q], m_full), tie_hash("c_ridge", q)) for q in s1_qids}
    s1_sels = {
        "depth0_rand_10": select_two_stage(s1_d0r, s1_d0r, s1_ds, s1_forced, set(s1_qids), 10, 10)[1],
        "depth0_lex_10": select_two_stage(s1_d0l, s1_d0l, s1_ds, s1_forced, set(s1_qids), 10, 10)[1],
        "pre_lexical_10": select_two_stage(s1_lex1, s1_lex1, s1_ds, s1_forced, set(s1_qids), 10, 10)[1],
        "pre_15_oos_10": select_two_stage(o1_pre15, o1_pre15, s1_ds, s1_forced, set(s1_qids), 10, 10)[1],
        "pre_15_in_p30": select_two_stage(s1_lex1, o1_pre15, s1_ds, s1_forced, set(s1_qids), 30, 10)[1],
        "pre_ridge_in_p30": select_two_stage(s1_lex1, o1_pre, s1_ds, s1_forced, set(s1_qids), 30, 10)[1],
        "post_q_cov_gain_30": select_two_stage(s1_lex1, o1_qcov, s1_ds, s1_forced, set(s1_qids), 30, 10)[1],
        "post_lex_ridge_30": select_two_stage(s1_lex1, o1_lex, s1_ds, s1_forced, set(s1_qids), 30, 10)[1],
        "post_ridge_oos_30": select_two_stage(s1_lex1, o1_full, s1_ds, s1_forced, set(s1_qids), 30, 10)[1],
    }

    all_2k = sorted(set(s1_qids) | set(qids))
    ds_2k: dict[str, list[str]] = defaultdict(list)
    for q in all_2k:
        ds_2k[q_pred[q]["dataset"]].append(q)
    ds_2k = dict(sorted(ds_2k.items()))

    pooled_out = {}
    for mode in ("short", "thinking"):
        dec1 = load_records(r_dir / f"{mode}_{QUESTION_QUERY}.jsonl")
        g1 = {q: token_f1(dec1[q]["answer"], q_pred[q]["golden_answers"]) - q_pred[q]["f1"] for q in s1_qids}
        fx1 = {q: int(exact_match(dec1[q]["answer"], q_pred[q]["golden_answers"]) > q_pred[q]["em"]) for q in s1_qids}
        bk1 = {q: int(exact_match(dec1[q]["answer"], q_pred[q]["golden_answers"]) < q_pred[q]["em"]) for q in s1_qids}
        g2, fx2, bk2 = d2_gains[mode]
        g_all = {**g1, **g2}
        fx_all = {**fx1, **fx2}
        bk_all = {**bk1, **bk2}
        active_sels = sel_map_think if mode == "thinking" else sel_map
        sels_2k = {k: sorted(set(s1_sels[k]) | set(active_sels[k])) for k in active_sels}
        eff2k = {k: {q: g_all[q] for q in ids} for k, ids in sels_2k.items()}
        contrast_pairs = [
            ("post_minus_lex", "post_ridge_oos_30", "pre_lexical_10"),
            ("post_minus_pre15", "post_ridge_oos_30", "pre_15_in_p30"),
            ("post_minus_pre", "post_ridge_oos_30", "pre_ridge_in_p30"),
            ("post_minus_qcov", "post_ridge_oos_30", "post_q_cov_gain_30"),
            ("postlex_minus_lex", "post_lex_ridge_30", "pre_lexical_10"),
            ("postlex_minus_pre15", "post_lex_ridge_30", "pre_15_in_p30"),
            ("postlex_minus_pre", "post_lex_ridge_30", "pre_ridge_in_p30"),
            ("postlex_minus_qcov", "post_lex_ridge_30", "post_q_cov_gain_30"),
        ]
        if "depth0_rand_10" in sels_2k:
            contrast_pairs.extend([
                ("post_minus_d0r", "post_ridge_oos_30", "depth0_rand_10"),
                ("postlex_minus_d0r", "post_lex_ridge_30", "depth0_rand_10"),
                ("postlex_minus_pre15_oos", "post_lex_ridge_30", "pre_15_oos_10"),
                ("post_minus_pre15_oos", "post_ridge_oos_30", "pre_15_oos_10"),
            ])
        for cname, a, b in contrast_pairs:
            eff2k[cname] = {q: eff2k[a].get(q, 0.0) - eff2k[b].get(q, 0.0) for q in all_2k}
        bands2k = paired_effects(eff2k, ds_2k)
        pooled_out[mode] = {
            "gates": {
                k: {"delta_macro_f1": bands2k[k], "em_fixes": sum(fx_all[q] for q in ids), "em_breaks": sum(bk_all[q] for q in ids)}
                for k, ids in sels_2k.items()
            },
            "contrasts": {cname: bands2k[cname] for cname, _, _ in contrast_pairs},
        }

    return {
        "questions": plan["questions"],
        "depth_0_count": plan["depth_0_count"],
        "depth_ge1_count": plan["depth_ge1_count"],
        "fresh_1000": modes_out,
        "pooled_2000": pooled_out,
    }


def analyze_reasoning_history_ablation(native_dir: Path, runs_dir: Path) -> dict | None:
    """Experiment D3: Extended reasoning model-vs-history decoupling (Llama CoT 1,024 vs Qwen Thinking 2,048)."""
    d3_dir = runs_dir / "reasoning_history_ablation"
    if not (d3_dir / "protocol.json").is_file():
        return None
    plan = read_json(d3_dir / "protocol.json")
    rev_data = {}
    for rev in ("llama_cot", "qwen_think"):
        p = d3_dir / f"reviewer_{rev}.jsonl"
        if not p.is_file():
            return None
        rows = load_records(p)
        if len(rows) < plan["total_questions"]:
            return None
        rev_data[rev] = rows

    pred = load_records(native_dir / MODEL_DIRS["llama"] / "predictions.jsonl")
    wrong_ids = plan["wrong_question_ids"]
    corr_ids = plan["correct_question_ids"]
    w_ds: dict[str, list[str]] = defaultdict(list)
    for q in wrong_ids:
        w_ds[pred[q]["dataset"]].append(q)
    w_ds = dict(sorted(w_ds.items()))
    c_ds: dict[str, list[str]] = defaultdict(list)
    for q in corr_ids:
        c_ds[pred[q]["dataset"]].append(q)
    c_ds = dict(sorted(c_ds.items()))

    out = {"wrong_n": len(wrong_ids), "correct_n": len(corr_ids), "reviewers": {}}
    for rev, rows in rev_data.items():
        w_eff = {}
        w_lvl = {}
        c_eff = {}
        c_lvl = {}
        for h in ("h0", "hfull"):
            both = qa_only = np_only = 0
            for q in wrong_ids:
                a_np = rows[q]["arms"][f"{h}__no_probe"]
                a_qa = rows[q]["arms"][f"{h}__qa_probe"]
                f_np, f_qa = int(a_np["returned_em"]), int(a_qa["returned_em"])
                both += int(f_np and f_qa)
                qa_only += int((not f_np) and f_qa)
                np_only += int(f_np and (not f_qa))
            w_eff[(h, "no_probe")] = {q: rows[q]["arms"][f"{h}__no_probe"]["delta_f1"] for q in wrong_ids}
            w_eff[(h, "qa_probe")] = {q: rows[q]["arms"][f"{h}__qa_probe"]["delta_f1"] for q in wrong_ids}
            w_eff[(h, "qa_minus_np")] = {q: w_eff[(h, "qa_probe")][q] - w_eff[(h, "no_probe")][q] for q in wrong_ids}
            qa_tot = both + qa_only
            w_lvl[h] = {
                "no_probe_fixes": both + np_only,
                "qa_probe_fixes": qa_tot,
                "fixed_both": both,
                "fixed_qa_only": qa_only,
                "fixed_np_only": np_only,
                "per_q_survival_rate": (both / qa_tot) if qa_tot else 0.0,
                "closed_rate": fmean(int(rows[q]["arms"][f"{h}__{p}"]["closed"]) for q in wrong_ids for p in ("no_probe", "qa_probe")),
                "mean_gen_tokens": fmean(rows[q]["arms"][f"{h}__{p}"]["generated_tokens"] for q in wrong_ids for p in ("no_probe", "qa_probe")),
            }
            # Initially correct states (breaks!)
            brk_np = sum(1 for q in corr_ids if not rows[q]["arms"][f"{h}__no_probe"]["returned_em"])
            brk_qa = sum(1 for q in corr_ids if not rows[q]["arms"][f"{h}__qa_probe"]["returned_em"])
            c_eff[(h, "no_probe")] = {q: rows[q]["arms"][f"{h}__no_probe"]["delta_f1"] for q in corr_ids}
            c_eff[(h, "qa_probe")] = {q: rows[q]["arms"][f"{h}__qa_probe"]["delta_f1"] for q in corr_ids}
            c_lvl[h] = {
                "no_probe_breaks": brk_np,
                "qa_probe_breaks": brk_qa,
                "no_probe_break_rate": brk_np / len(corr_ids),
                "qa_probe_break_rate": brk_qa / len(corr_ids),
                "closed_rate": fmean(int(rows[q]["arms"][f"{h}__{p}"]["closed"]) for q in corr_ids for p in ("no_probe", "qa_probe")),
            }
        w_eff["np_hfull_minus_h0"] = {q: w_eff[("hfull", "no_probe")][q] - w_eff[("h0", "no_probe")][q] for q in wrong_ids}
        w_eff["did_h0_minus_hfull"] = {q: w_eff[("h0", "qa_minus_np")][q] - w_eff[("hfull", "qa_minus_np")][q] for q in wrong_ids}
        w_bands = paired_effects(w_eff, w_ds)
        c_bands = paired_effects(c_eff, c_ds)
        for h in ("h0", "hfull"):
            w_lvl[h]["macro_no_probe"] = w_bands[(h, "no_probe")]
            w_lvl[h]["macro_qa_probe"] = w_bands[(h, "qa_probe")]
            w_lvl[h]["macro_qa_minus_np"] = w_bands[(h, "qa_minus_np")]
            c_lvl[h]["macro_no_probe"] = c_bands[(h, "no_probe")]
            c_lvl[h]["macro_qa_probe"] = c_bands[(h, "qa_probe")]
        w_lvl["paired_contrasts"] = {k: w_bands[k] for k in ("np_hfull_minus_h0", "did_h0_minus_hfull")}
        out["reviewers"][rev] = {"wrong_300": w_lvl, "correct_100": c_lvl}
    return out


def analyze_depth0_branch_control(runs_dir: Path) -> dict | None:
    """Experiment E1: Pre-answer forced 1st retrieval vs. post-answer review at exact depth-0 stopping points."""
    e1_dir = runs_dir / "depth0_branch_control"
    if not (e1_dir / "protocol.json").is_file() or not (e1_dir / "pre_forced_searchr1.jsonl").is_file():
        return None
    plan = read_json(e1_dir / "protocol.json")
    qids = plan["question_ids"]
    q_conf = runs_dir / "routing_study/confirmation" / MODEL_DIRS["qwen"]
    q_cp = load_records(q_conf / "checkpoints.jsonl")
    q_pred = load_records(q_conf / "predictions.jsonl")

    arms_raw = {}
    for name in plan["arms"]:
        p = e1_dir / f"{name}.jsonl"
        if not p.is_file():
            return None
        rows = load_records(p)
        if len(rows) < len(qids):
            return None
        arms_raw[name] = rows

    q_ds: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        q_ds[q_pred[q]["dataset"]].append(q)
    q_ds = dict(sorted(q_ds.items()))
    init_corr = [q for q in qids if q_pred[q]["em"]]
    init_wrong = [q for q in qids if not q_pred[q]["em"]]
    corr_ds = {ds: [q for q in qs if q_pred[q]["em"]] for ds, qs in q_ds.items()}
    wrong_ds = {ds: [q for q in qs if not q_pred[q]["em"]] for ds, qs in q_ds.items()}
    corr_ds = {ds: qs for ds, qs in corr_ds.items() if qs}
    wrong_ds = {ds: qs for ds, qs in wrong_ds.items() if qs}

    # Build comparable policies on identical 558 depth-0 states:
    # (1) closed_book_a0 (0 retrieval, 1 call)
    # (2) pre_forced_searchr1 (forced top-3 Q before first answer inside Search-R1 prompt)
    # (3) pre_forced_direct_short / _think (Hide draft, NO fallback to a_0; UNKNOWN -> "")
    # (4) post_q_hide_short / _think (Hide draft + lexical fallback to a_0; and permissive fallback)
    # (5) post_q_show_short / _think (Show draft + lexical fallback to a_0)
    # (6) post_qa_show_short / _think (Show draft + lexical fallback to a_0)
    policies: dict[str, tuple[dict[str, float], dict[str, int], dict]] = {}

    def _add(pname: str, f1_map: dict[str, float], em_map: dict[str, int], meta: dict):
        policies[pname] = (f1_map, em_map, meta)

    base_f1 = {q: float(q_pred[q]["f1"]) for q in qids}
    base_em = {q: int(q_pred[q]["em"]) for q in qids}
    a0_gen = {q: q_cp[q]["usage"]["generated_tokens"] for q in qids}
    a0_ptok = {q: q_cp[q]["usage"]["prompt_tokens"] for q in qids}
    _add("closed_book_a0", base_f1, base_em, {
        "llm_calls": 1.0, "ret_calls": 0.0,
        "mean_prompt_tokens": fmean(a0_ptok.values()),
        "mean_gen_tokens": fmean(a0_gen.values()),
        "total_gen_tokens": fmean(a0_gen.values()),
    })

    sr1 = arms_raw["pre_forced_searchr1"]
    _add(
        "pre_forced_searchr1",
        {q: sr1[q]["f1"] for q in qids},
        {q: sr1[q]["em"] for q in qids},
        {
            "llm_calls": fmean(sr1[q]["llm_calls"] for q in qids),
            "ret_calls": 1.0,
            "forced_rate": fmean(int(sr1[q]["forced"]) for q in qids),
            "mean_prompt_tokens": fmean(sr1[q]["prompt_tokens"] for q in qids),
            "mean_gen_tokens": fmean(sr1[q]["generated_tokens"] for q in qids),
            "total_gen_tokens": fmean(sr1[q]["generated_tokens"] for q in qids),
        },
    )

    for mode in ("short", "thinking"):
        rh = arms_raw[f"{mode}_q_hide"]
        rs = arms_raw[f"{mode}_q_show"]
        rqa = arms_raw[f"{mode}_qa_show"]
        unk_rate = fmean(int(not rh[q]["substantive"]) for q in qids)
        _add(
            f"pre_forced_direct_{mode}",
            {q: rh[q]["f1_no_draft"] for q in qids},
            {q: rh[q]["em_no_draft"] for q in qids},
            {
                "llm_calls": 1.0, "ret_calls": 1.0,
                "unknown_or_empty_rate": unk_rate,
                "closed_rate": fmean(int(rh[q]["closed"]) for q in qids),
                "mean_prompt_tokens": fmean(rh[q]["prompt_tokens"] for q in qids),
                "mean_gen_tokens": fmean(rh[q]["generated_tokens"] for q in qids),
                "total_gen_tokens": fmean(rh[q]["generated_tokens"] for q in qids),
            },
        )
        # Pre-answer RAG with conditional closed-book fallback ONLY when RAG outputs UNKNOWN/empty
        _add(
            f"post_q_hide_perm_{mode}",
            {q: rh[q]["f1_permissive_fallback"] for q in qids},
            {q: rh[q]["em_permissive_fallback"] for q in qids},
            {
                "llm_calls": 1.0 + unk_rate,
                "post_llm_calls": 2.0,
                "ret_calls": 1.0,
                "unknown_or_empty_rate": unk_rate,
                "closed_rate": fmean(int(rh[q]["closed"]) for q in qids),
                "mean_prompt_tokens": fmean(rh[q]["prompt_tokens"] for q in qids),
                "mean_gen_tokens": fmean(rh[q]["generated_tokens"] for q in qids),
                "total_gen_tokens": fmean(rh[q]["generated_tokens"] + (0 if rh[q]["substantive"] else a0_gen[q]) for q in qids),
            },
        )
        _add(
            f"post_q_hide_{mode}",
            {q: rh[q]["f1"] for q in qids},
            {q: rh[q]["em"] for q in qids},
            {
                "llm_calls": 2.0, "ret_calls": 1.0,
                "closed_rate": fmean(int(rh[q]["closed"]) for q in qids),
                "mean_prompt_tokens": fmean(rh[q]["prompt_tokens"] for q in qids),
                "mean_gen_tokens": fmean(rh[q]["generated_tokens"] for q in qids),
                "total_gen_tokens": fmean(rh[q]["generated_tokens"] + a0_gen[q] for q in qids),
            },
        )
        _add(
            f"post_q_show_{mode}",
            {q: rs[q]["f1"] for q in qids},
            {q: rs[q]["em"] for q in qids},
            {
                "llm_calls": 2.0, "ret_calls": 1.0,
                "closed_rate": fmean(int(rs[q]["closed"]) for q in qids),
                "mean_prompt_tokens": fmean(rs[q]["prompt_tokens"] for q in qids),
                "mean_gen_tokens": fmean(rs[q]["generated_tokens"] for q in qids),
                "total_gen_tokens": fmean(rs[q]["generated_tokens"] + a0_gen[q] for q in qids),
            },
        )
        _add(
            f"post_qa_show_{mode}",
            {q: rqa[q]["f1"] for q in qids},
            {q: rqa[q]["em"] for q in qids},
            {
                "llm_calls": 2.0, "ret_calls": 1.0,
                "closed_rate": fmean(int(rqa[q]["closed"]) for q in qids),
                "mean_prompt_tokens": fmean(rqa[q]["prompt_tokens"] for q in qids),
                "mean_gen_tokens": fmean(rqa[q]["generated_tokens"] for q in qids),
                "total_gen_tokens": fmean(rqa[q]["generated_tokens"] + a0_gen[q] for q in qids),
            },
        )
        param_file = e1_dir / f"pre_rag_parametric_{'short' if mode == 'short' else 'think'}.jsonl"
        if param_file.is_file():
            rp = load_records(param_file)
            _add(
                f"pre_rag_parametric_{mode}",
                {q: rp[q]["f1"] for q in qids},
                {q: rp[q]["em"] for q in qids},
                {
                    "llm_calls": 1.0, "ret_calls": 1.0,
                    "unknown_or_empty_rate": fmean(int(not rp[q]["substantive"]) for q in qids),
                    "closed_rate": fmean(int(rp[q]["closed"]) for q in qids),
                    "mean_prompt_tokens": fmean(rp[q]["prompt_tokens"] for q in qids),
                    "mean_gen_tokens": fmean(rp[q]["generated_tokens"] for q in qids),
                    "total_gen_tokens": fmean(rp[q]["generated_tokens"] for q in qids),
                },
            )

    eff_all = {}
    eff_corr = {}
    eff_wrong = {}
    for pname, (f1_map, _, _) in policies.items():
        eff_all[f"{pname}_f1"] = f1_map
        eff_all[f"{pname}_vs_a0"] = {q: f1_map[q] - base_f1[q] for q in qids}
        eff_corr[f"{pname}_vs_a0"] = {q: f1_map[q] - base_f1[q] for q in init_corr}
        eff_wrong[f"{pname}_vs_a0"] = {q: f1_map[q] - base_f1[q] for q in init_wrong}

    # Head-to-head paired contrasts: Post-answer review vs Pre-answer baselines
    pair_specs = [
        ("post_q_show_short_minus_sr1", "post_q_show_short", "pre_forced_searchr1"),
        ("post_q_show_think_minus_sr1", "post_q_show_thinking", "pre_forced_searchr1"),
        ("post_q_hide_short_minus_direct", "post_q_hide_short", "pre_forced_direct_short"),
        ("post_q_hide_think_minus_direct", "post_q_hide_thinking", "pre_forced_direct_thinking"),
        ("post_q_show_think_minus_direct_think", "post_q_show_thinking", "pre_forced_direct_thinking"),
        ("post_q_show_think_minus_hide_think", "post_q_show_thinking", "post_q_hide_thinking"),
        ("post_q_show_think_minus_perm_think", "post_q_show_thinking", "post_q_hide_perm_thinking"),
        ("post_q_show_short_minus_perm_short", "post_q_show_short", "post_q_hide_perm_short"),
        ("sr1_minus_direct_short", "pre_forced_searchr1", "pre_forced_direct_short"),
    ]
    if "pre_rag_parametric_short" in policies and "pre_rag_parametric_thinking" in policies:
        pair_specs.extend([
            ("post_q_show_short_minus_param_short", "post_q_show_short", "pre_rag_parametric_short"),
            ("post_q_show_think_minus_param_think", "post_q_show_thinking", "pre_rag_parametric_thinking"),
            ("param_think_minus_sr1", "pre_rag_parametric_thinking", "pre_forced_searchr1"),
        ])
    for cname, a, b in pair_specs:
        fa, fb = policies[a][0], policies[b][0]
        eff_all[cname] = {q: fa[q] - fb[q] for q in qids}

    b_all = paired_effects(eff_all, q_ds)
    b_corr = paired_effects(eff_corr, corr_ds)
    b_wrong = paired_effects(eff_wrong, wrong_ds)

    pol_out = {}
    for pname, (f1_map, em_map, meta) in policies.items():
        fixes = sum(1 for q in qids if em_map[q] > base_em[q])
        brks = sum(1 for q in qids if em_map[q] < base_em[q])
        pol_out[pname] = {
            "macro_f1": b_all[f"{pname}_f1"],
            "delta_vs_a0": b_all[f"{pname}_vs_a0"],
            "delta_on_init_correct": b_corr[f"{pname}_vs_a0"],
            "delta_on_init_wrong": b_wrong[f"{pname}_vs_a0"],
            "em_rate": sum(em_map.values()) / len(qids),
            "em_fixes_vs_a0": fixes,
            "em_breaks_vs_a0": brks,
            **meta,
        }
    return {
        "questions": len(qids),
        "init_em_correct": len(init_corr),
        "init_em_wrong": len(init_wrong),
        "policies": pol_out,
        "contrasts": {cname: b_all[cname] for cname, _, _ in pair_specs},
    }


def analyze_e2_top9_pooled(native_dir: Path, runs_dir: Path) -> dict | None:
    """Experiment E2: Full Pooled 2,000 equal-passage-slot Top-9 vs 0-NLI Post-Lex-21 & Post-Ridge + direct wall-clock E2E."""
    e2_dir = runs_dir / "e2_cascade_completion"
    d1_dir = runs_dir / "equal_retrieval_control"
    if not (e2_dir / "protocol.json").is_file() or not (e2_dir / "s2_top9_thinking.jsonl").is_file():
        return None
    e2_plan = read_json(e2_dir / "protocol.json")
    d1_plan = read_json(d1_dir / "protocol.json")
    s1_ids = read_json(runs_dir / "reasoning_review_2048/protocol.json")["question_ids"]
    s2_plan = read_json(runs_dir / "fresh_cascade_eval/protocol.json")
    s2_ids = s2_plan["question_ids"]
    q_conf = runs_dir / "routing_study/confirmation" / MODEL_DIRS["qwen"]
    q_cp = load_records(q_conf / "checkpoints.jsonl")
    q_pred = load_records(q_conf / "predictions.jsonl")

    # Load all Top-9 thinking records across Slice #1 (D1 + E2 extra) and Slice #2 (E2)
    t9_s1 = {**load_records(d1_dir / "top9_thinking.jsonl"), **load_records(e2_dir / "s1_extra_top9_thinking.jsonl")}
    t9_s2 = load_records(e2_dir / "s2_top9_thinking.jsonl")
    t9_all = {**t9_s1, **t9_s2}

    # Load k=3 thinking records across Slice #1 and Slice #2 (including E2 extra k3)
    k3_s1 = load_records(runs_dir / "reasoning_review_2048/thinking_question_only.jsonl")
    k3_s2 = {**load_records(runs_dir / "fresh_cascade_eval/thinking_question_only.jsonl"),
             **load_records(e2_dir / "s2_extra_k3_thinking.jsonl")}

    # Recompute exact Slice #1 & Slice #2 Post-Lex-21 & Post-Ridge-25 selections via fresh_cascade_eval models
    q_folder = MODEL_DIRS["qwen"]
    o_cp = load_records(native_dir / q_folder / "checkpoints.jsonl")
    o_pred = load_records(native_dir / q_folder / "predictions.jsonl")
    o_q = load_records(runs_dir / "query_only" / q_folder / "question_only.jsonl")
    o_hnli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / q_folder / "nli_scores.jsonl").items()}
    o_nnli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/original_Qwen3-8B.jsonl")
    o_elig = sorted(q for q, r in o_cp.items() if budget_eligible(r))
    o_feats = post_retrieval_feature_map(o_cp, o_q, o_nnli, QUESTION_QUERY, o_hnli, o_elig)
    o_gains = {q: token_f1(o_q[q]["answer"], o_pred[q]["golden_answers"]) - o_pred[q]["f1"] for q in o_elig}
    lex_post = _post_lex_cols()
    m_lex21 = fit_ridge_post(o_feats, o_gains, list(PRE_15_NO_NLI) + lex_post)
    m_full25 = fit_ridge_post(o_feats, o_gains, POST_RIDGE_COLS)

    q_base = read_study(q_conf)
    q_q = load_records(runs_dir / "routing_study/confirmation_questions" / q_folder / "question_only.jsonl")
    q_lex_pos = {q: -i for rd in q_base["ranked"].values() for i, q in enumerate(rd["lexical"])}

    def _s1_sels():
        r_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/reasoning_1000_Qwen3-8B.jsonl")
        r_hnli = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in r_nli.items()}
        ds = defaultdict(list)
        for q in s1_ids:
            ds[q_pred[q]["dataset"]].append(q)
        ds = dict(sorted(ds.items()))
        forced = {q: q_cp[q]["forced"] for q in s1_ids}
        s1_lex = {q: (q_lex_pos[q],) for q in s1_ids}
        f1 = post_retrieval_feature_map(q_cp, q_q, r_nli, QUESTION_QUERY, r_hnli, s1_ids)
        o_l21 = {q: (predict_ridge_post(f1[q], m_lex21), tie_hash("c_postlex", q)) for q in s1_ids}
        o_f25 = {q: (predict_ridge_post(f1[q], m_full25), tie_hash("c_ridge", q)) for q in s1_ids}
        return {
            "pre_lex_top9": d1_plan["selections"]["pre_lexical_10"],
            "d0_rand_top9": e2_plan["selections_slice1"]["d0_rand_10"],
            "pre_15_top9": e2_plan["selections_slice1"]["pre_15_oos_10"],
            "pre_15_in30_top9": e2_plan["selections_slice1"]["pre_15_in_p30"],
            "pre_16_in30_top9": d1_plan["selections"]["pre_ridge_in_p30"],
            "post_lex_21_k3": select_two_stage(s1_lex, o_l21, ds, forced, set(s1_ids), 30, 10)[1],
            "post_ridge_25_k3": select_two_stage(s1_lex, o_f25, ds, forced, set(s1_ids), 30, 10)[1],
        }

    def _s2_sels():
        pool30 = s2_plan["stage1_pool_30"]
        nli300 = load_records(runs_dir / "fresh_cascade_eval/fresh_nli_300.jsonl")
        hnli300 = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in nli300.items()}
        ds = defaultdict(list)
        for q in s2_ids:
            ds[q_pred[q]["dataset"]].append(q)
        ds = dict(sorted(ds.items()))
        forced = {q: q_cp[q]["forced"] for q in s2_ids}
        s2_lex = {q: (q_lex_pos[q],) for q in s2_ids}
        f2 = post_retrieval_feature_map(q_cp, q_q, nli300, QUESTION_QUERY, hnli300, pool30)
        o_l21 = {q: (predict_ridge_post(f2[q], m_lex21) if q in f2 else -1e9, tie_hash("c_postlex", q)) for q in s2_ids}
        o_f25 = {q: (predict_ridge_post(f2[q], m_full25) if q in f2 else -1e9, tie_hash("c_ridge", q)) for q in s2_ids}
        return {
            "pre_lex_top9": e2_plan["selections_slice2"]["pre_lex_10"],
            "d0_rand_top9": e2_plan["selections_slice2"]["d0_rand_10"],
            "pre_15_top9": e2_plan["selections_slice2"]["pre_15_oos_10"],
            "pre_15_in30_top9": e2_plan["selections_slice2"]["pre_15_in_p30"],
            "pre_16_in30_top9": e2_plan["selections_slice2"]["pre_16_in_p30"],
            "post_lex_21_k3": select_two_stage(s2_lex, o_l21, ds, forced, set(s2_ids), 30, 10)[1],
            "post_ridge_25_k3": select_two_stage(s2_lex, o_f25, ds, forced, set(s2_ids), 30, 10)[1],
        }

    s1_sels = _s1_sels()
    s2_sels = _s2_sels()

    def _eval_split(ids: list[str], sels: dict[str, list[str]], k3_rows: dict[str, dict], t9_rows: dict[str, dict]) -> dict:
        ds = defaultdict(list)
        for q in ids:
            ds[q_pred[q]["dataset"]].append(q)
        ds = dict(sorted(ds.items()))
        eff = {}
        meta = {}
        for name, qlist in sels.items():
            src = k3_rows if name.endswith("_k3") else t9_rows
            g_map = {}
            fx = bk = 0
            ptoks, gtoks = [], []
            for q in qlist:
                r = src[q]
                ans = r["answer"]
                gold = q_pred[q]["golden_answers"]
                g_map[q] = token_f1(ans, gold) - q_pred[q]["f1"]
                fx += int(exact_match(ans, gold) > q_pred[q]["em"])
                bk += int(exact_match(ans, gold) < q_pred[q]["em"])
                ptoks.append(r.get("prompt_tokens", 0))
                gtoks.append(r.get("generated_tokens", 0))
            eff[name] = g_map
            meta[name] = {"em_fixes": fx, "em_breaks": bk, "mean_prompt_tokens": fmean(ptoks), "mean_gen_tokens": fmean(gtoks)}
        for post_name in ("post_lex_21_k3", "post_ridge_25_k3"):
            for base_name in ("pre_lex_top9", "d0_rand_top9", "pre_15_top9", "pre_15_in30_top9", "pre_16_in30_top9"):
                eff[f"{post_name}_minus_{base_name}"] = {q: eff[post_name].get(q, 0.0) - eff[base_name].get(q, 0.0) for q in ids}
        bands = paired_effects(eff, ds)
        return {
            "arms": {k: {"delta_macro_f1": bands[k], **meta[k]} for k in sels},
            "contrasts": {k: bands[k] for k in bands if "_minus_" in k},
        }

    k3_all = {**k3_s1, **k3_s2}
    pooled_sels = {k: sorted(set(s1_sels[k]) | set(s2_sels[k])) for k in s1_sels}
    wallclock = read_json(e2_dir / "e2e_wallclock_s2.json") if (e2_dir / "e2e_wallclock_s2.json").is_file() else {}
    return {
        "slice1_1000": _eval_split(s1_ids, s1_sels, k3_s1, t9_s1),
        "slice2_1000": _eval_split(s2_ids, s2_sels, k3_s2, t9_s2),
        "pooled_2000": _eval_split(sorted(set(s1_ids) | set(s2_ids)), pooled_sels, k3_all, t9_all),
        "wallclock_s2": wallclock,
    }


def analyze_scale_14b(native_dir: Path, runs_dir: Path) -> dict | None:
    """Experiment E3: 500-question 14B scale & model-family generalization (Qwen3-14B & Qwen2.5-14B-Instruct) + matched 8B."""
    e3_dir = runs_dir / "scale_generalization_14b"
    if not (e3_dir / "protocol.json").is_file():
        return None
    plan = read_json(e3_dir / "protocol.json")
    qids_all = plan["question_ids"]

    # Fit frozen 0-NLI Post-Lex-21 on Original-3,125 Qwen3-8B for zero-shot transfer test on 14B!
    q_folder = MODEL_DIRS["qwen"]
    o_cp = load_records(native_dir / q_folder / "checkpoints.jsonl")
    o_pred = load_records(native_dir / q_folder / "predictions.jsonl")
    o_q = load_records(runs_dir / "query_only" / q_folder / "question_only.jsonl")
    o_hnli = {q: r["p_entail"] for q, r in load_records(runs_dir / "semantic" / q_folder / "nli_scores.jsonl").items()}
    o_nnli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/original_Qwen3-8B.jsonl")
    o_elig = sorted(q for q, r in o_cp.items() if budget_eligible(r))
    o_feats = post_retrieval_feature_map(o_cp, o_q, o_nnli, QUESTION_QUERY, o_hnli, o_elig)
    o_gains = {q: token_f1(o_q[q]["answer"], o_pred[q]["golden_answers"]) - o_pred[q]["f1"] for q in o_elig}
    lex_post = _post_lex_cols()
    m_lex21_q = fit_ridge_post(o_feats, o_gains, list(PRE_15_NO_NLI) + lex_post)

    out_models = {}
    for mname in ("Qwen3-14B", "Qwen2.5-14B-Instruct"):
        mdir = e3_dir / mname
        if not (mdir / "qa_hide.jsonl").is_file() or not (mdir / "checkpoints.jsonl").is_file():
            continue
        cp = load_records(mdir / "checkpoints.jsonl")
        pred = load_records(mdir / "predictions.jsonl")
        probes = load_records(mdir / "probes.jsonl")
        arms = {a: load_records(mdir / f"{a}.jsonl") for a in ("no_probe", "q_show", "q_hide", "qa_show", "qa_hide")}
        if (mdir / "q_show_thinking.jsonl").is_file():
            arms["q_show_thinking"] = load_records(mdir / "q_show_thinking.jsonl")

        elig = sorted(q for q in qids_all if q in arms["qa_show"])
        ds = defaultdict(list)
        for q in qids_all:
            ds[pred[q]["dataset"]].append(q)
        ds = dict(sorted(ds.items()))
        forced = {q: cp[q]["forced"] for q in elig}
        d0_ids = [q for q in elig if cp[q]["usage"]["retrieval_calls"] == 0]
        d1_ids = [q for q in elig if cp[q]["usage"]["retrieval_calls"] >= 1]
        mean_ret = fmean(cp[q]["usage"]["retrieval_calls"] for q in qids_all)
        init_f1 = fmean(fmean(pred[q]["f1"] for q in qs) for qs in ds.values())
        init_em = fmean(fmean(pred[q]["em"] for q in qs) for qs in ds.values())

        # Lexical echo on initially EM-wrong eligible states
        wrong_elig = [q for q in elig if not pred[q]["em"]]
        echo_q = echo_qa = gold_q = gold_qa = 0
        for q in wrong_elig:
            seen = {p["pid"] for p in cp[q]["passages"]}
            new_q = [p for p in probes[q]["q_passages"] if p["pid"] not in seen]
            new_qa = [p for p in probes[q]["qa_passages"] if p["pid"] not in seen]
            echo_q += int(includes(passage_fields(new_q), [cp[q]["answer"]]))
            echo_qa += int(includes(passage_fields(new_qa), [cp[q]["answer"]]))
            gold_q += int(includes(passage_fields(new_q), pred[q]["golden_answers"]))
            gold_qa += int(includes(passage_fields(new_qa), pred[q]["golden_answers"]))

        # No-probe survival on Q+A Show & Q Show fixes
        def _survival(arm_key: str) -> dict:
            both = probe_only = np_only = 0
            for q in wrong_elig:
                f_np = int(arms["no_probe"][q]["em"])
                f_pr = int(arms[arm_key][q]["em"])
                both += int(f_np and f_pr)
                probe_only += int((not f_np) and f_pr)
                np_only += int(f_np and (not f_pr))
            tot = both + probe_only
            return {"probe_fixes": tot, "no_probe_fixes": both + np_only, "fixed_both": both, "survival_rate": (both / tot) if tot else 0.0}

        # Build feature map for 0-NLI Post-Lex-21 zero-shot transfer (needs only Q passages + checkpoints)
        q_arm_for_feats = {q: {"passages": probes[q]["q_passages"]} for q in elig}
        dummy_nli = {q: {"history": [], QUESTION_QUERY: []} for q in elig}
        dummy_hnli = {q: 0.0 for q in elig}
        f_e3 = post_retrieval_feature_map(cp, q_arm_for_feats, dummy_nli, QUESTION_QUERY, dummy_hnli, elig)
        ord_lex = {q: (int(not evidence_for(cp[q]).grounded(cp[q]["answer"])), tie_hash("e3_lex", q)) for q in elig}
        ord_d0r = {q: (1 if cp[q]["usage"]["retrieval_calls"] == 0 else 0, tie_hash("e3_d0r", q)) for q in elig}
        ord_postlex21 = {q: (predict_ridge_post(f_e3[q], m_lex21_q), tie_hash("e3_pl21", q)) for q in elig}
        ord_qcov = {q: (f_e3[q]["q_cov_gain"], tie_hash("e3_qcov", q)) for q in elig}

        _, sel_lex10 = select_two_stage(ord_lex, ord_lex, ds, forced, set(elig), 10, 10)
        _, sel_d0r10 = select_two_stage(ord_d0r, ord_d0r, ds, forced, set(elig), 10, 10)
        _, sel_pl21 = select_two_stage(ord_lex, ord_postlex21, ds, forced, set(elig), 30, 10)
        _, sel_qcov = select_two_stage(ord_lex, ord_qcov, ds, forced, set(elig), 30, 10)

        arm_metrics = {}
        eff_all = {}
        for aname, arows in arms.items():
            g = {q: arows[q]["f1"] - pred[q]["f1"] for q in elig}
            fx = {q: int(arows[q]["em"] > pred[q]["em"]) for q in elig}
            bk = {q: int(arows[q]["em"] < pred[q]["em"]) for q in elig}
            eff_all[f"{aname}_full"] = g
            eff_all[f"{aname}_uniform10"] = uniform_expected_effects(g, ds, forced, set(elig), 10)
            eff_all[f"{aname}_lex10"] = {q: g[q] for q in sel_lex10}
            eff_all[f"{aname}_d0r10"] = {q: g[q] for q in sel_d0r10}
            if aname in ("q_show", "q_show_thinking"):
                eff_all[f"{aname}_postlex21"] = {q: g[q] for q in sel_pl21}
                eff_all[f"{aname}_qcov30"] = {q: g[q] for q in sel_qcov}
                eff_all[f"{aname}_pl21_minus_lex"] = {q: eff_all[f"{aname}_postlex21"].get(q, 0.0) - eff_all[f"{aname}_lex10"].get(q, 0.0) for q in elig}
            arm_metrics[aname] = {
                "full_fixes": sum(fx.values()), "full_breaks": sum(bk.values()),
                "d0_fixes": sum(fx[q] for q in d0_ids), "d1_fixes": sum(fx[q] for q in d1_ids),
                "lex10_fixes": sum(fx[q] for q in sel_lex10), "lex10_breaks": sum(bk[q] for q in sel_lex10),
                "d0r10_fixes": sum(fx[q] for q in sel_d0r10), "d0r10_breaks": sum(bk[q] for q in sel_d0r10),
                "postlex21_fixes": sum(fx[q] for q in sel_pl21) if aname in ("q_show", "q_show_thinking") else None,
                "postlex21_breaks": sum(bk[q] for q in sel_pl21) if aname in ("q_show", "q_show_thinking") else None,
                "closed_rate": fmean(int(arows[q]["closed"]) for q in elig),
            }
        # Show - Hide contrasts
        for rprefix in ("q", "qa"):
            eff_all[f"{rprefix}_show_minus_hide"] = {q: arms[f"{rprefix}_show"][q]["f1"] - arms[f"{rprefix}_hide"][q]["f1"] for q in elig}
        bands = paired_effects(eff_all, ds)
        out_models[mname] = {
            "n_questions": len(qids_all),
            "n_eligible": len(elig),
            "depth0_count": len(d0_ids),
            "depth0_rate": len(d0_ids) / len(elig),
            "mean_retrieval_calls": mean_ret,
            "init_macro_f1": init_f1,
            "init_macro_em": init_em,
            "wrong_elig": len(wrong_elig),
            "lexical_echo": {
                "q_wrong_rate": echo_q / len(wrong_elig),
                "qa_wrong_rate": echo_qa / len(wrong_elig),
                "delta_pp": 100.0 * (echo_qa - echo_q) / len(wrong_elig),
                "q_gold_rate": gold_q / len(wrong_elig),
                "qa_gold_rate": gold_qa / len(wrong_elig),
            },
            "no_probe_survival": {"qa_show": _survival("qa_show"), "q_show": _survival("q_show")},
            "arms": {
                aname: {
                    **am,
                    "full_delta": bands[f"{aname}_full"],
                    "uniform10_delta": bands[f"{aname}_uniform10"],
                    "lex10_delta": bands[f"{aname}_lex10"],
                    "d0r10_delta": bands[f"{aname}_d0r10"],
                    **({"postlex21_delta": bands[f"{aname}_postlex21"], "qcov30_delta": bands[f"{aname}_qcov30"], "pl21_minus_lex": bands[f"{aname}_pl21_minus_lex"]}
                       if aname in ("q_show", "q_show_thinking") else {}),
                }
                for aname, am in arm_metrics.items()
            },
            "show_minus_hide": {"q": bands["q_show_minus_hide"], "qa": bands["qa_show_minus_hide"]},
        }
    if not out_models:
        return None
    return {"questions": len(qids_all), "models": out_models}


def analyze_unselected_equal_length_history(native_dir: Path, runs_dir: Path) -> dict | None:
    """Unselected full-population equal-length history control (N=1,580 deep-history wrong Llama states).

    Separates pure history content (h_real vs. h_donor at matched prompt length) from pure prompt length
    (h_donor vs. h_0), reporting both raw proposals and lexically-accepted final answers.
    """
    u_dir = runs_dir / "unselected_equal_length_history"
    if not (u_dir / "protocol.json").is_file():
        return None
    plan = read_json(u_dir / "protocol.json")
    qids = plan["question_ids"]
    pred = load_records(native_dir / MODEL_DIRS["llama"] / "predictions.jsonl")
    ds_map: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        ds_map[pred[q]["dataset"]].append(q)
    ds_map = dict(sorted(ds_map.items()))

    reviewers_out = {}
    for rkey in ("llama", "qwen"):
        rpath = u_dir / f"reviewer_{rkey}.jsonl"
        if not rpath.is_file():
            continue
        rows = load_records(rpath)
        if not all(q in rows for q in qids):
            continue

        arm_stats = {}
        eff = {}
        for h_arm in ("h0", "hdonor", "hreal"):
            np_k, qa_k = f"{h_arm}__no_probe", f"{h_arm}__qa_probe"
            for variant, em_f, f1_f in (("accepted", "returned_em", "delta_f1"), ("raw", "raw_proposal_em", "raw_delta_f1")):
                both = qa_only = np_only = 0
                for q in qids:
                    f_np = int(rows[q]["arms"][np_k][em_f])
                    f_qa = int(rows[q]["arms"][qa_k][em_f])
                    both += int(f_np and f_qa)
                    qa_only += int((not f_np) and f_qa)
                    np_only += int(f_np and (not f_qa))
                tot_qa = both + qa_only
                eff[f"{variant}_{h_arm}_np"] = {q: rows[q]["arms"][np_k][f1_f] for q in qids}
                eff[f"{variant}_{h_arm}_qa"] = {q: rows[q]["arms"][qa_k][f1_f] for q in qids}
                eff[f"{variant}_{h_arm}_qa_minus_np"] = {
                    q: rows[q]["arms"][qa_k][f1_f] - rows[q]["arms"][np_k][f1_f] for q in qids
                }
                arm_stats.setdefault(variant, {})[h_arm] = {
                    "mean_history_passages": fmean(rows[q]["arms"][np_k]["history_passages"] for q in qids),
                    "mean_history_chars": fmean(rows[q]["arms"][np_k]["history_chars"] for q in qids),
                    "mean_prompt_tokens_np": fmean(rows[q]["arms"][np_k]["prompt_tokens"] for q in qids),
                    "mean_prompt_tokens_qa": fmean(rows[q]["arms"][qa_k]["prompt_tokens"] for q in qids),
                    "np_fixes": both + np_only,
                    "qa_fixes": tot_qa,
                    "fixed_both": both,
                    "fixed_qa_only": qa_only,
                    "fixed_np_only": np_only,
                    "per_q_survival_rate": (both / tot_qa) if tot_qa else 0.0,
                }
        # Paired contrasts for both accepted and raw
        contrast_names = []
        for variant in ("accepted", "raw"):
            pairs = [
                (f"{variant}_np_hreal_minus_hdonor", f"{variant}_hreal_np", f"{variant}_hdonor_np"),
                (f"{variant}_np_hdonor_minus_h0", f"{variant}_hdonor_np", f"{variant}_h0_np"),
                (f"{variant}_np_hreal_minus_h0", f"{variant}_hreal_np", f"{variant}_h0_np"),
                (f"{variant}_qa_hreal_minus_hdonor", f"{variant}_hreal_qa", f"{variant}_hdonor_qa"),
                (f"{variant}_qa_hdonor_minus_h0", f"{variant}_hdonor_qa", f"{variant}_h0_qa"),
                (f"{variant}_did_hdonor_minus_hreal", f"{variant}_hdonor_qa_minus_np", f"{variant}_hreal_qa_minus_np"),
                (f"{variant}_did_h0_minus_hreal", f"{variant}_h0_qa_minus_np", f"{variant}_hreal_qa_minus_np"),
                (f"{variant}_did_h0_minus_hdonor", f"{variant}_h0_qa_minus_np", f"{variant}_hdonor_qa_minus_np"),
            ]
            for cname, a, b in pairs:
                eff[cname] = {q: eff[a][q] - eff[b][q] for q in qids}
                contrast_names.append(cname)

        bands = paired_effects(eff, ds_map)
        for variant in ("accepted", "raw"):
            for h_arm in ("h0", "hdonor", "hreal"):
                arm_stats[variant][h_arm]["macro_no_probe"] = bands[f"{variant}_{h_arm}_np"]
                arm_stats[variant][h_arm]["macro_qa_probe"] = bands[f"{variant}_{h_arm}_qa"]
                arm_stats[variant][h_arm]["macro_qa_minus_np"] = bands[f"{variant}_{h_arm}_qa_minus_np"]
        reviewers_out[rkey] = {
            "accepted": arm_stats["accepted"],
            "raw": arm_stats["raw"],
            "contrasts": {c: bands[c] for c in contrast_names},
        }
    if not reviewers_out:
        return None
    return {
        "total_questions": len(qids),
        "outcome_enriched": False,
        "mean_abs_passage_char_diff": plan.get("mean_abs_passage_char_diff", 0.0),
        "reviewers": reviewers_out,
    }


def analyze_decoding_variance(runs_dir: Path) -> dict | None:
    """Frozen 6-pair 3,125-question identical greedy vLLM run-to-run variance summary."""
    p = runs_dir / "decoding_variance/variance_summary.json"
    return read_json(p) if p.is_file() else None


def analyze_critical_show_ablation(native_dir: Path, runs_dir: Path) -> dict | None:
    """Experiment G2: Critical/skeptical Show prompt vs. Standard Show vs. Hide at identical passages (N=1,000)."""
    g2_dir = runs_dir / "critical_show_ablation"
    if not (g2_dir / "protocol.json").is_file():
        return None
    plan = read_json(g2_dir / "protocol.json")
    qids = plan["question_ids"]
    models_out = {}
    for mkey in ("qwen", "llama"):
        cpath = g2_dir / f"critical_show_{mkey}.jsonl"
        if not cpath.is_file():
            continue
        crit = load_records(cpath)
        if len(crit) < len(qids):
            continue
        folder = MODEL_DIRS[mkey]
        cp = load_records(native_dir / folder / "checkpoints.jsonl")
        pred = load_records(native_dir / folder / "predictions.jsonl")
        fac = load_records(runs_dir / ("factorial" if mkey == "qwen" else "semantic") / folder / "factorial.jsonl")

        ds_map: dict[str, list[str]] = defaultdict(list)
        for q in qids:
            ds_map[pred[q]["dataset"]].append(q)
        ds_map = dict(sorted(ds_map.items()))

        routes_out = {}
        for route, rpref in ((QUESTION_QUERY, "question"), (ANSWER_QUERY, "answer")):
            arm_defs = (
                ("hide", lambda q: fac[q]["reviews"][f"{rpref}_hidden"]),
                ("standard_show", lambda q: fac[q]["reviews"][f"{rpref}_visible"]),
                ("critical_show", lambda q: crit[q]["routes"][route]),
            )
            eff = {}
            arm_meta = {}
            for akey, getter in arm_defs:
                df1_all, df1_corr, df1_wrong = {}, {}, {}
                fixes = breaks = wrong_rep = 0
                ptoks, gtoks = [], []
                for q in qids:
                    a = getter(q)
                    first_ans = cp[q]["answer"]
                    first_em = int(pred[q]["em"])
                    first_f1 = float(pred[q]["f1"])
                    gold = pred[q]["golden_answers"]
                    ret_ans = a["answer"]
                    ret_em = int(exact_match(ret_ans, gold))
                    ret_f1 = float(token_f1(ret_ans, gold))
                    df = ret_f1 - first_f1
                    df1_all[q] = df
                    df1_corr[q] = df if first_em else 0.0
                    df1_wrong[q] = df if (not first_em) else 0.0
                    fixes += int(ret_em > first_em)
                    breaks += int(ret_em < first_em)
                    norm_p = normalize_answer(a["proposal"])
                    accepted = bool(a["proposal_matched"])
                    if accepted and norm_p and norm_p == normalize_answer(first_ans) and not first_em:
                        wrong_rep += 1
                    ptoks.append(a["prompt_tokens"])
                    gtoks.append(a["generated_tokens"])
                eff[f"{akey}_all"] = df1_all
                eff[f"{akey}_corr"] = df1_corr
                eff[f"{akey}_wrong"] = df1_wrong
                arm_meta[akey] = {
                    "em_fixes": fixes,
                    "em_breaks": breaks,
                    "accepted_wrong_repeats": wrong_rep,
                    "mean_prompt_tokens": fmean(ptoks),
                    "mean_gen_tokens": fmean(gtoks),
                }
            contrast_specs = [
                ("critical_minus_standard", "critical_show", "standard_show"),
                ("critical_minus_hide", "critical_show", "hide"),
                ("standard_minus_hide", "standard_show", "hide"),
            ]
            for cname, a, b in contrast_specs:
                for sub in ("all", "corr", "wrong"):
                    eff[f"{cname}_{sub}"] = {q: eff[f"{a}_{sub}"][q] - eff[f"{b}_{sub}"][q] for q in qids}
            bands = paired_effects(eff, ds_map)
            for akey, _ in arm_defs:
                arm_meta[akey]["delta_macro_f1"] = bands[f"{akey}_all"]
                arm_meta[akey]["contrib_init_correct"] = bands[f"{akey}_corr"]
                arm_meta[akey]["contrib_init_wrong"] = bands[f"{akey}_wrong"]
            contrasts_out = {
                cname: {
                    "all": bands[f"{cname}_all"],
                    "init_correct": bands[f"{cname}_corr"],
                    "init_wrong": bands[f"{cname}_wrong"],
                }
                for cname, _, _ in contrast_specs
            }
            routes_out[route] = {"arms": arm_meta, "contrasts": contrasts_out}
        models_out[mkey] = {"routes": routes_out}
    if not models_out:
        return None
    return {
        "questions": len(qids),
        "dataset_counts": plan.get("dataset_counts", {}),
        "models": models_out,
    }


def analyze_repeated_e2e_runs(runs_dir: Path) -> dict | None:
    """Experiment G1: R=3 fresh end-to-end Search-R1 + locked 10% budget review runs (N=500)."""
    g1_dir = runs_dir / "repeated_e2e_runs"
    if not (g1_dir / "protocol.json").is_file():
        return None
    plan = read_json(g1_dir / "protocol.json")
    policies = plan["policies"]
    run_ids = [r["run_id"] for r in plan["runs"]]
    qids = plan["question_ids"]
    n_q = len(qids)

    runs_out = {}
    first_ans_by_run = {}
    first_em_by_run = {}
    for rid in run_ids:
        rdir = g1_dir / rid
        if not (rdir / "checkpoints.jsonl").is_file() or not (rdir / "predictions.jsonl").is_file():
            continue
        if not (rdir / "selections.json").is_file() or not (rdir / "timings.json").is_file():
            continue
        if not all((rdir / f"reviews_{p}.jsonl").is_file() for p in policies):
            continue
        cp = load_records(rdir / "checkpoints.jsonl")
        pred = load_records(rdir / "predictions.jsonl")
        if len(cp) < n_q or len(pred) < n_q:
            continue
        sels = read_json(rdir / "selections.json")
        timings = read_json(rdir / "timings.json")
        ds_map: dict[str, list[str]] = defaultdict(list)
        d1_ds_map: dict[str, list[str]] = defaultdict(list)
        for q in qids:
            ds_map[pred[q]["dataset"]].append(q)
            if cp[q]["usage"]["retrieval_calls"] >= 1:
                d1_ds_map[pred[q]["dataset"]].append(q)
        ds_map = dict(sorted(ds_map.items()))
        d1_ds_map = {d: qs for d, qs in sorted(d1_ds_map.items()) if qs}
        d1_qids = [q for qs in d1_ds_map.values() for q in qs]
        d1_set = set(d1_qids)

        first_ans_by_run[rid] = {q: normalize_answer(cp[q]["answer"]) for q in qids}
        first_em_by_run[rid] = {q: int(pred[q]["em"]) for q in qids}
        init_f1 = fmean(fmean(pred[q]["f1"] for q in qs) for qs in ds_map.values())
        d0_cnt = sum(1 for q in qids if cp[q]["usage"]["retrieval_calls"] == 0)

        eff_all = {}
        eff_d1 = {}
        pol_meta = {}
        ret_time_keys = {
            "pre_lex_k3": ("ret_pre_lex_k3_seconds", 0.0, 0.10, 0.30),
            "depth0_k3": ("ret_depth0_k3_seconds", 0.0, 0.10, 0.30),
            "pre15_top9": ("ret_pre15_top9_seconds", 0.0, 0.10, 0.90),
            "qcov_p30_k3": ("ret_pool30_k3_seconds", timings.get("feature_scoring_seconds", 0.0), 0.30, 0.90),
            "postlex_p30_k3": ("ret_pool30_k3_seconds", timings.get("feature_scoring_seconds", 0.0), 0.30, 0.90),
        }
        for pname in policies:
            revs = load_records(rdir / f"reviews_{pname}.jsonl")
            sel = sels[pname]
            df_map = {}
            fx_all = bk_all = fx_d1 = bk_d1 = 0
            for q in sel:
                df = float(revs[q]["f1"]) - float(pred[q]["f1"])
                fx = int(int(revs[q]["em"]) > int(pred[q]["em"]))
                bk = int(int(revs[q]["em"]) < int(pred[q]["em"]))
                df_map[q] = df
                fx_all += fx
                bk_all += bk
                if q in d1_set:
                    fx_d1 += fx
                    bk_d1 += bk
            eff_all[pname] = df_map
            eff_d1[pname] = {q: df_map[q] for q in sel if q in d1_set}
            rk, fsec, exp_calls, exp_slots = ret_time_keys[pname]
            ret_s = float(timings.get(rk, 0.0))
            llm_s = float(timings.get(f"llm_{pname}_seconds", 0.0))
            actual_ret_calls = (len(sels["stage1_pool_30"]) if "p30" in pname else len(sel)) / n_q
            actual_slots = actual_ret_calls * (9 if "top9" in pname else 3)
            pol_meta[pname] = {
                "reviewed": len(sel),
                "em_fixes": fx_all,
                "em_breaks": bk_all,
                "d1_em_fixes": fx_d1,
                "d1_em_breaks": bk_d1,
                "ret_calls_per_q": actual_ret_calls,
                "slots_per_q": actual_slots,
                "mean_prompt_tokens": fmean(revs[q]["prompt_tokens"] for q in sel) if sel else 0.0,
                "mean_gen_tokens": fmean(revs[q]["generated_tokens"] for q in sel) if sel else 0.0,
                "closed_rate": fmean(int(revs[q]["closed"]) for q in sel) if sel else 0.0,
                "ret_ms_per_q": 1000.0 * ret_s / n_q,
                "feat_ms_per_q": 1000.0 * fsec / n_q,
                "llm_ms_per_q": 1000.0 * llm_s / n_q,
                "e2e_review_ms_per_q": 1000.0 * (ret_s + fsec + llm_s) / n_q,
            }
        contrast_specs = [
            ("postlex_minus_prelex", "postlex_p30_k3", "pre_lex_k3"),
            ("postlex_minus_depth0", "postlex_p30_k3", "depth0_k3"),
            ("postlex_minus_pre15_top9", "postlex_p30_k3", "pre15_top9"),
            ("postlex_minus_qcov", "postlex_p30_k3", "qcov_p30_k3"),
            ("qcov_minus_prelex", "qcov_p30_k3", "pre_lex_k3"),
        ]
        for cname, a, b in contrast_specs:
            eff_all[cname] = {q: eff_all[a].get(q, 0.0) - eff_all[b].get(q, 0.0) for q in qids}
        bands_all = paired_effects(eff_all, ds_map)
        bands_d1 = paired_effects(eff_d1, d1_ds_map)
        for pname in policies:
            pol_meta[pname]["delta_macro_f1"] = bands_all[pname]
            pol_meta[pname]["d1_delta_macro_f1"] = bands_d1[pname]
        runs_out[rid] = {
            "init_macro_f1": init_f1,
            "mean_init_ret_calls": fmean(cp[q]["usage"]["retrieval_calls"] for q in qids),
            "depth0_rate": d0_cnt / n_q,
            "n_depth_ge1": len(d1_qids),
            "seed_seconds": float(timings.get("seed_seconds", 0.0)),
            "policies": pol_meta,
            "contrasts": {cname: bands_all[cname] for cname, _, _ in contrast_specs},
        }

    if not runs_out:
        return None
    done_ids = [r for r in run_ids if r in runs_out]
    pair_flips = []
    for i in range(len(done_ids)):
        for j in range(i + 1, len(done_ids)):
            r1, r2 = done_ids[i], done_ids[j]
            ans_f = sum(1 for q in qids if first_ans_by_run[r1][q] != first_ans_by_run[r2][q]) / n_q
            em_f = sum(1 for q in qids if first_em_by_run[r1][q] != first_em_by_run[r2][q]) / n_q
            pair_flips.append({
                "pair": f"{r1}_vs_{r2}",
                "answer_flip_rate": ans_f,
                "em_flip_rate": em_f,
                "delta_init_macro_f1": runs_out[r2]["init_macro_f1"] - runs_out[r1]["init_macro_f1"],
            })

    def _ms(vals: list[float]) -> dict:
        return {"mean": fmean(vals), "sd": stdev(vals) if len(vals) > 1 else 0.0, "values": vals}

    agg_policies = {}
    for pname in policies:
        agg_policies[pname] = {
            "delta_macro_f1": _ms([runs_out[r]["policies"][pname]["delta_macro_f1"]["estimate"] for r in done_ids]),
            "d1_delta_macro_f1": _ms([runs_out[r]["policies"][pname]["d1_delta_macro_f1"]["estimate"] for r in done_ids]),
            "em_fixes": _ms([float(runs_out[r]["policies"][pname]["em_fixes"]) for r in done_ids]),
            "em_breaks": _ms([float(runs_out[r]["policies"][pname]["em_breaks"]) for r in done_ids]),
            "ret_calls_per_q": fmean(runs_out[r]["policies"][pname]["ret_calls_per_q"] for r in done_ids),
            "slots_per_q": fmean(runs_out[r]["policies"][pname]["slots_per_q"] for r in done_ids),
            "mean_prompt_tokens": _ms([runs_out[r]["policies"][pname]["mean_prompt_tokens"] for r in done_ids]),
            "mean_gen_tokens": _ms([runs_out[r]["policies"][pname]["mean_gen_tokens"] for r in done_ids]),
            "e2e_review_ms_per_q": _ms([runs_out[r]["policies"][pname]["e2e_review_ms_per_q"] for r in done_ids]),
            "ret_ms_per_q": _ms([runs_out[r]["policies"][pname]["ret_ms_per_q"] for r in done_ids]),
            "llm_ms_per_q": _ms([runs_out[r]["policies"][pname]["llm_ms_per_q"] for r in done_ids]),
        }
    agg_contrasts = {
        cname: _ms([runs_out[r]["contrasts"][cname]["estimate"] for r in done_ids])
        for cname in ("postlex_minus_prelex", "postlex_minus_depth0", "postlex_minus_pre15_top9",
                      "postlex_minus_qcov", "qcov_minus_prelex")
    }
    return {
        "questions": n_q,
        "completed_runs": done_ids,
        "init_macro_f1": _ms([runs_out[r]["init_macro_f1"] for r in done_ids]),
        "depth0_rate": _ms([runs_out[r]["depth0_rate"] for r in done_ids]),
        "pairwise_first_answer_flips": pair_flips,
        "runs": runs_out,
        "aggregate_policies": agg_policies,
        "aggregate_contrasts": agg_contrasts,
    }


def analyze(native_dir: Path, runs_dir: Path) -> dict:
    casc = analyze_cascades(native_dir, runs_dir)
    orig_llama_models = casc.pop("_orig_models_llama")
    casc.pop("_orig_pre_models_llama", None)
    report = {
        "cascade_cost_curve": casc,
        "retrieval_depth_stratification": analyze_retrieval_depth(native_dir, runs_dir),
        "p0_extra_checks": analyze_p0_extra(native_dir, runs_dir),
        "depth_ge1_and_features": analyze_depth_ge1_and_features(native_dir, runs_dir),
    }
    swap = analyze_cross_model_swap(native_dir, runs_dir)
    if swap is not None:
        report["cross_model_swap"] = swap
    lcot = analyze_llama_cot(runs_dir, orig_llama_models)
    if lcot is not None:
        report["llama_cot_review"] = lcot
    hda = analyze_history_depth_ablation(native_dir, runs_dir)
    if hda is not None:
        report["history_depth_ablation"] = hda
    crep = analyze_cascade_replicate(runs_dir)
    if crep is not None:
        report["cascade_replicate"] = crep
    eqc = analyze_equal_retrieval_control(runs_dir)
    if eqc is not None:
        report["equal_retrieval_control"] = eqc
    fce = analyze_fresh_cascade_eval(native_dir, runs_dir)
    if fce is not None:
        report["fresh_cascade_eval"] = fce
    rha = analyze_reasoning_history_ablation(native_dir, runs_dir)
    if rha is not None:
        report["reasoning_history_ablation"] = rha
    d0b = analyze_depth0_branch_control(runs_dir)
    if d0b is not None:
        report["depth0_branch_control"] = d0b
    e2p = analyze_e2_top9_pooled(native_dir, runs_dir)
    if e2p is not None:
        report["e2_top9_pooled"] = e2p
    s14 = analyze_scale_14b(native_dir, runs_dir)
    if s14 is not None:
        report["scale_generalization_14b"] = s14
    ueh = analyze_unselected_equal_length_history(native_dir, runs_dir)
    if ueh is not None:
        report["unselected_equal_length_history"] = ueh
    dvar = analyze_decoding_variance(runs_dir)
    if dvar is not None:
        report["decoding_variance"] = dvar
    g2 = analyze_critical_show_ablation(native_dir, runs_dir)
    if g2 is not None:
        report["critical_show_ablation"] = g2
    g1 = analyze_repeated_e2e_runs(runs_dir)
    if g1 is not None:
        report["repeated_e2e_runs"] = g1
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.native, args.runs)
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "analysis.json", report)
    print(f"Wrote {args.output / 'analysis.json'}", flush=True)


if __name__ == "__main__":
    main()
