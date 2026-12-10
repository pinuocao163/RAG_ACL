"""Analyze Layer A experiments: causal evidence ablation, gold-alias NLI audit, post-retrieval gating, and P0 contrasts."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

import numpy as np

from analyze_par_budget_interventions import paired_effects
from analyze_par_matched_budgets import MODEL_DIRS, PERCENTAGES, apportion, read_study
from analyze_par_native_study import BOOT_SEED
from analyze_par_question_only import includes, passage_fields
from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY, QUESTION_QUERY
from make_revision_tables import N_BOOT, resample
from par_budget_study import budget_eligible, evidence_for, initial_budget, load_records, normalize
from par_routing_features import ALPHA, FEATURES as PRE_FEATURES, features as pre_features
from rag_env.scoring import exact_match, token_f1

STOPWORDS = {"what", "which", "who", "when", "where", "how", "is", "in", "of", "for"}
COUNTERFACTUAL_ARMS = ("probe_qa_control", "replace_new_gold", "replace_history_gold", "replace_all_gold")


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def tie_hash(salt: str, qid: str) -> bytes:
    return hashlib.sha256(f"{salt}/{qid}".encode()).digest()


def select_stratified(scores: dict[str, tuple], datasets: dict[str, list[str]], forced: dict[str, bool],
                      eligible: set[str], percent: int) -> list[str]:
    """Select top-k stratified by dataset and forced flag using largest remainders (descending score)."""
    total = (sum(len(ids) for ids in datasets.values()) * percent + 50) // 100
    ds_quotas = apportion(total, {d: len(ids) for d, ids in datasets.items()})
    chosen = []
    for ds, quota in sorted(ds_quotas.items()):
        groups = {flag: [q for q in datasets[ds] if q in eligible and forced[q] == flag] for flag in (False, True)}
        seats = apportion(quota, {flag: len(ids) for flag, ids in groups.items()})
        for flag, k in seats.items():
            ranked = sorted(groups[flag], key=lambda q: scores[q], reverse=True)
            chosen.extend(ranked[:k])
    return sorted(chosen)


def uniform_expected_effects(gains: dict[str, float], datasets: dict[str, list[str]], forced: dict[str, bool],
                             eligible: set[str], percent: int) -> dict[str, float]:
    """Exact per-question expected gain under stratified uniform sampling."""
    total = (sum(len(ids) for ids in datasets.values()) * percent + 50) // 100
    ds_quotas = apportion(total, {d: len(ids) for d, ids in datasets.items()})
    expected = {}
    for ds, quota in sorted(ds_quotas.items()):
        groups = {flag: [q for q in datasets[ds] if q in eligible and forced[q] == flag] for flag in (False, True)}
        seats = apportion(quota, {flag: len(ids) for flag, ids in groups.items()})
        for flag, k in seats.items():
            n = len(groups[flag])
            prob = (k / n) if n else 0.0
            for q in groups[flag]:
                expected[q] = prob * gains.get(q, 0.0)
    return expected


# ---------------------------------------------------------------------------
# 1. Causal Evidence Ablation (No-probe on all 3,124/3,123 + Donor Swaps)
# ---------------------------------------------------------------------------

def analyze_evidence_ablation(native_dir: Path, runs_dir: Path) -> dict:
    allocs_10 = read_json(runs_dir / "submission/allocations.json")
    allocs_5 = read_json(runs_dir / "matched_budgets/allocations.json")["5"]
    out = {}
    for model_key, folder in MODEL_DIRS.items():
        ab_dir = runs_dir / "evidence_ablation" / folder
        checkpoints = load_records(native_dir / folder / "checkpoints.jsonl")
        predictions = load_records(native_dir / folder / "predictions.jsonl")
        qa_rows = load_records(native_dir / folder / "outcomes.jsonl")
        q_rows = load_records(runs_dir / "query_only" / folder / "question_only.jsonl")
        no_probe_rows = load_records(ab_dir / "no_probe.jsonl")
        cf_rows = load_records(ab_dir / "counterfactual_repairs.jsonl")

        datasets: dict[str, list[str]] = defaultdict(list)
        for qid in sorted(predictions):
            datasets[predictions[qid]["dataset"]].append(qid)
        datasets = dict(sorted(datasets.items()))
        eligible = sorted(no_probe_rows)
        if set(eligible) != set(qa_rows) or set(eligible) != set(q_rows):
            raise ValueError(f"{folder}: no_probe eligible set differs from archived probe arms")

        def arm_metrics(rows: dict[str, dict]) -> tuple[dict[str, float], dict[str, int], dict[str, int]]:
            gains, fixes, breaks = {}, {}, {}
            for qid in eligible:
                pred = predictions[qid]
                ans = rows[qid]["answer"]
                gains[qid] = token_f1(ans, pred["golden_answers"]) - pred["f1"]
                em = exact_match(ans, pred["golden_answers"])
                fixes[qid] = int(em > pred["em"])
                breaks[qid] = int(em < pred["em"])
            return gains, fixes, breaks

        arms = {
            "no_probe": arm_metrics(no_probe_rows),
            QUESTION_QUERY: arm_metrics(q_rows),
            ANSWER_QUERY: arm_metrics(qa_rows),
        }
        lex_10 = set(allocs_10["10"][model_key][ANSWER_QUERY]["lexical"])
        oracle_5 = set(allocs_5[model_key]["oracle"])

        # Collect paired effects for full eligible and 10% lexical subsets.
        effects = {}
        subset_specs = {"all_eligible": set(eligible), "lexical_10pct": lex_10}
        for sub_name, id_set in subset_specs.items():
            for arm_name, (gains, _, _) in arms.items():
                effects[(sub_name, arm_name)] = {q: gains[q] for q in id_set}
            for route in (QUESTION_QUERY, ANSWER_QUERY):
                effects[(sub_name, f"{route}_minus_no_probe")] = {
                    q: arms[route][0][q] - arms["no_probe"][0][q] for q in id_set
                }
        bands = paired_effects(effects, datasets)

        summary_subsets = {}
        for sub_name, id_set in subset_specs.items():
            summary_subsets[sub_name] = {
                "reviews": len(id_set),
                "arms": {
                    arm_name: {
                        "delta_macro_f1": bands[(sub_name, arm_name)],
                        "em_fixes": sum(arms[arm_name][1][q] for q in id_set),
                        "em_breaks": sum(arms[arm_name][2][q] for q in id_set),
                        "positive_f1": sum(arms[arm_name][0][q] > 0 for q in id_set),
                        "negative_f1": sum(arms[arm_name][0][q] < 0 for q in id_set),
                    }
                    for arm_name in ("no_probe", QUESTION_QUERY, ANSWER_QUERY)
                },
                "contrasts": {
                    f"{route}_minus_no_probe": bands[(sub_name, f"{route}_minus_no_probe")]
                    for route in (QUESTION_QUERY, ANSWER_QUERY)
                },
            }

        # Causal breakdown on Table 4's exact 5%-upper-bound Q+A EM fixes AND all outcomes Q+A EM fixes
        groups = {
            "oracle_5pct_qa_fixes": [
                q for q in sorted(cf_rows)
                if cf_rows[q]["in_oracle_5pct"] and cf_rows[q]["outcomes_em_fix"]
            ],
            "all_outcomes_qa_fixes": [
                q for q in sorted(cf_rows) if cf_rows[q]["outcomes_em_fix"]
            ],
        }
        cf_summary = {}
        for gname, gqids in groups.items():
            n = len(gqids)
            has_hist = sum(bool(cf_rows[q]["hist_gold_pids"]) for q in gqids)
            has_new = sum(bool(cf_rows[q]["new_gold_pids"]) for q in gqids)
            np_ret = sum(exact_match(no_probe_rows[q]["answer"], predictions[q]["golden_answers"]) > 0 for q in gqids)
            np_raw = sum(exact_match(no_probe_rows[q]["proposal"], predictions[q]["golden_answers"]) > 0 for q in gqids)
            arm_stats = {}
            for arm in COUNTERFACTUAL_ARMS:
                ret_em = sum(cf_rows[q]["arms"][arm]["returned_em"] for q in gqids)
                raw_em = sum(cf_rows[q]["arms"][arm]["raw_proposal_em"] for q in gqids)
                mean_f1 = fmean(cf_rows[q]["arms"][arm]["returned_f1"] for q in gqids) if n else 0.0
                mean_ptok = fmean(cf_rows[q]["arms"][arm]["prompt_tokens"] for q in gqids) if n else 0.0
                arm_stats[arm] = {
                    "returned_em": ret_em,
                    "raw_proposal_em": raw_em,
                    "mean_f1": mean_f1,
                    "mean_prompt_tokens": mean_ptok,
                }
            # Stratified sub-check: repairs with new_gold only vs history_gold present
            new_only = [q for q in gqids if cf_rows[q]["new_gold_pids"] and not cf_rows[q]["hist_gold_pids"]]
            hist_present = [q for q in gqids if cf_rows[q]["hist_gold_pids"]]
            cf_summary[gname] = {
                "n": n,
                "gold_in_history": has_hist,
                "gold_in_new": has_new,
                "no_probe": {
                    "returned_em": np_ret,
                    "raw_proposal_em": np_raw,
                    "mean_f1": fmean(token_f1(no_probe_rows[q]["answer"], predictions[q]["golden_answers"]) for q in gqids) if n else 0.0,
                },
                "arms": arm_stats,
                "new_gold_only_subset": {
                    "n": len(new_only),
                    "no_probe_em": sum(exact_match(no_probe_rows[q]["answer"], predictions[q]["golden_answers"]) > 0 for q in new_only),
                    "control_em": sum(cf_rows[q]["arms"]["probe_qa_control"]["returned_em"] for q in new_only),
                    "replace_new_gold_returned_em": sum(cf_rows[q]["arms"]["replace_new_gold"]["returned_em"] for q in new_only),
                    "replace_new_gold_raw_em": sum(cf_rows[q]["arms"]["replace_new_gold"]["raw_proposal_em"] for q in new_only),
                },
                "history_gold_subset": {
                    "n": len(hist_present),
                    "no_probe_em": sum(exact_match(no_probe_rows[q]["answer"], predictions[q]["golden_answers"]) > 0 for q in hist_present),
                    "control_em": sum(cf_rows[q]["arms"]["probe_qa_control"]["returned_em"] for q in hist_present),
                    "replace_history_gold_returned_em": sum(cf_rows[q]["arms"]["replace_history_gold"]["returned_em"] for q in hist_present),
                    "replace_history_gold_raw_em": sum(cf_rows[q]["arms"]["replace_history_gold"]["raw_proposal_em"] for q in hist_present),
                    "replace_all_gold_raw_em": sum(cf_rows[q]["arms"]["replace_all_gold"]["raw_proposal_em"] for q in hist_present),
                },
            }

        out[model_key] = {
            "eligible": len(eligible),
            "subsets": summary_subsets,
            "counterfactual_repairs": cf_summary,
        }
    return out


# ---------------------------------------------------------------------------
# 2. Gold-Alias NLI Entailment Audit (Table 6 Wrong-Alias & Table 4 Fixes)
# ---------------------------------------------------------------------------

def analyze_gold_entailment(native_dir: Path, runs_dir: Path) -> dict:
    allocs_5 = read_json(runs_dir / "matched_budgets/allocations.json")["5"]
    out = {}
    for model_key, folder in MODEL_DIRS.items():
        nli_rows = load_records(runs_dir / "layer_a_nli/gold_alias_entailment" / f"{folder}.jsonl")
        predictions = load_records(native_dir / folder / "predictions.jsonl")
        outcomes = load_records(native_dir / folder / "outcomes.jsonl")
        fac_path = runs_dir / ("factorial" if model_key == "qwen" else "semantic") / folder / "factorial.jsonl"
        factorial = load_records(fac_path)
        oracle_5 = set(allocs_5[model_key]["oracle"])

        def summarize_bucket(qids: list[str], allowed_sources: set[str]) -> dict:
            max_ent = []
            argmax_ent = 0
            ge50 = 0
            ge70 = 0
            has_any = 0
            for q in qids:
                row = nli_rows.get(q)
                if row is None:
                    continue
                ps = [p for p in row["passages"] if allowed_sources.intersection(p["sources"])]
                if not ps:
                    continue
                has_any += 1
                best_e = max(p["p_entail"] for p in ps)
                max_ent.append(best_e)
                if any(p["pred_label"] == "entailment" for p in ps):
                    argmax_ent += 1
                if best_e >= 0.5:
                    ge50 += 1
                if best_e >= 0.7:
                    ge70 += 1
            return {
                "n": has_any,
                "entail_ge_05": ge50,
                "entail_ge_05_rate": (ge50 / has_any) if has_any else 0.0,
                "entail_ge_07": ge70,
                "entail_ge_07_rate": (ge70 / has_any) if has_any else 0.0,
                "argmax_entail": argmax_ent,
                "argmax_entail_rate": (argmax_ent / has_any) if has_any else 0.0,
                "median_max_p_entail": median(max_ent) if max_ent else 0.0,
                "mean_max_p_entail": fmean(max_ent) if max_ent else 0.0,
            }

        route_summary = {}
        for route, arm_key, new_src in (
            (QUESTION_QUERY, "question_visible", "new_q"),
            (ANSWER_QUERY, "answer_visible", "new_qa"),
        ):
            allowed = {"history", new_src}
            wrong_alias = []
            fixed_alias = []
            for q in sorted(factorial):
                pred = predictions[q]
                if pred["em"]:
                    continue
                row = nli_rows.get(q)
                if row is None or not any(allowed.intersection(p["sources"]) for p in row["passages"]):
                    continue
                is_fix = exact_match(factorial[q]["reviews"][arm_key]["answer"], pred["golden_answers"]) > 0
                if is_fix:
                    fixed_alias.append(q)
                else:
                    wrong_alias.append(q)
            route_summary[route] = {
                "wrong_alias": summarize_bucket(wrong_alias, allowed),
                "fixed_with_alias": summarize_bucket(fixed_alias, allowed),
            }

        # Also check Table 4's exact 5%-bound fixes split by history vs new_qa passages
        o5_fixes = [
            q for q in sorted(oracle_5)
            if not predictions[q]["em"] and exact_match(outcomes[q]["answer"], predictions[q]["golden_answers"]) > 0
        ]
        out[model_key] = {
            "factorial_routes": route_summary,
            "oracle_5pct_qa_fixes": {
                "n_total": len(o5_fixes),
                "combined": summarize_bucket(o5_fixes, {"history", "new_qa"}),
                "history_gold": summarize_bucket(o5_fixes, {"history"}),
                "new_qa_gold": summarize_bucket(o5_fixes, {"new_qa"}),
            },
        }
    return out


# ---------------------------------------------------------------------------
# 3. Post-Retrieval, Pre-Generation Gating (Reasoning 1,000 & Original 3,125)
# ---------------------------------------------------------------------------

def post_retrieval_feature_map(
    checkpoints: dict[str, dict],
    probe_rows: dict[str, dict],
    nli_new_rows: dict[str, dict],
    route: str,
    hist_nli_map: dict[str, float],
    qids: list[str],
) -> dict[str, dict]:
    """Compute pre- and post-retrieval features using strictly question, draft, history, and top-3 new passages."""
    feats = {}
    for q in qids:
        rec = checkpoints[q]
        base = pre_features(rec)
        q_words = set(normalize(rec["question"]).split()) - STOPWORDS
        hist = {p["pid"]: p for p in rec["passages"]}
        new_ps = [p for p in probe_rows[q]["passages"] if p["pid"] not in hist]
        hist_tokens = set()
        for p in hist.values():
            hist_tokens.update(normalize(f"{p['title']} {p['text']}").split())
        new_q_cov = [
            len(q_words.intersection(normalize(f"{p['title']} {p['text']}").split())) / max(1, len(q_words))
            for p in new_ps
        ]
        max_new_q_cov = max(new_q_cov, default=0.0)
        new_tokens = set()
        for p in new_ps:
            new_tokens.update(normalize(f"{p['title']} {p['text']}").split())
        novelty = len(new_tokens - hist_tokens) / max(1, len(new_tokens)) if new_tokens else 0.0
        draft_in_new = int(bool(rec["answer"].strip()) and includes(passage_fields(new_ps), [rec["answer"]]))
        ev_comb = evidence_for(rec, [])
        from rag_env import Passage
        ev_comb.add_passages([Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in new_ps])
        still_unmatched = int(not ev_comb.grounded(rec["answer"]))

        nli_list = nli_new_rows[q][route]
        max_contra_new = max((x["p_contradict"] for x in nli_list), default=0.0)
        max_ent_new = max((x["p_entail"] for x in nli_list), default=0.0)
        hist_ent = hist_nli_map.get(q, 0.0)
        comb_ent = max(hist_ent, max_ent_new)

        feats[q] = {
            **base,
            "new_passages": float(len(new_ps)),
            "max_new_q_cov": max_new_q_cov,
            "q_cov_gain": max_new_q_cov - base["best_question_token_coverage"],
            "new_novelty": novelty,
            "draft_in_new": float(draft_in_new),
            "still_unmatched": float(still_unmatched),
            "hist_p_entail": float(hist_ent),
            "new_max_p_entail": float(max_ent_new),
            "new_max_p_contradict": float(max_contra_new),
            "combined_max_p_entail": float(comb_ent),
        }
    return feats


POST_RIDGE_COLS = (
    *PRE_FEATURES,
    "new_passages", "max_new_q_cov", "q_cov_gain", "new_novelty",
    "draft_in_new", "still_unmatched", "hist_p_entail",
    "new_max_p_entail", "new_max_p_contradict", "combined_max_p_entail",
)


def fit_ridge_post(feats: dict[str, dict], targets: dict[str, float], cols: tuple[str, ...]) -> dict:
    ids = sorted(feats)
    x = np.asarray([[feats[q][c] for c in cols] for q in ids], dtype=float)
    y = np.asarray([targets[q] for q in ids], dtype=float)
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale == 0] = 1.0
    z = (x - mean) / scale
    w = np.linalg.solve(z.T @ z + ALPHA * np.eye(len(cols)), z.T @ (y - y.mean()))
    return {"cols": list(cols), "mean": mean.tolist(), "scale": scale.tolist(), "w": w.tolist(), "b": float(y.mean())}


def predict_ridge_post(row: dict, model: dict) -> float:
    return model["b"] + sum(
        w * (row[c] - m) / s
        for c, m, s, w in zip(model["cols"], model["mean"], model["scale"], model["w"], strict=True)
    )


def evaluate_post_gates(
    feats: dict[str, dict],
    gains: dict[str, float],
    fixes: dict[str, int],
    breaks: dict[str, int],
    datasets: dict[str, list[str]],
    forced: dict[str, bool],
    eligible: set[str],
    percent: int,
    oos_scores: dict[str, float] | None = None,
    fixed_selections: dict[str, list[str]] | None = None,
) -> dict:
    # Standardized z-scores for composite zero-shot post-retrieval gates (computed on the candidate pool's own unlabeled features)
    ids = sorted(eligible)
    def zscore(vals: dict[str, float]) -> dict[str, float]:
        arr = np.array([vals[q] for q in ids], dtype=float)
        mu, sd = float(arr.mean()), float(arr.std())
        if sd == 0:
            sd = 1.0
        return {q: (vals[q] - mu) / sd for q in ids}

    z_neg_conf = zscore({q: -feats[q]["mean_answer_logprob"] for q in ids})
    z_contra = zscore({q: feats[q]["new_max_p_contradict"] for q in ids})
    z_qcov = zscore({q: feats[q]["max_new_q_cov"] for q in ids})
    z_unm = zscore({q: feats[q]["answer_unmatched"] for q in ids})

    rankings: dict[str, dict[str, tuple]] = {
        "pre_lexical": {q: (feats[q]["answer_unmatched"], tie_hash("pre_lexical", q)) for q in ids},
        "pre_confidence": {q: (-feats[q]["mean_answer_logprob"], tie_hash("pre_conf", q)) for q in ids},
        "pre_hybrid": {q: (feats[q]["answer_unmatched"], -feats[q]["mean_answer_logprob"], tie_hash("pre_hyb", q)) for q in ids},
        "pre_nli": {q: (-feats[q]["hist_p_entail"], tie_hash("pre_nli", q)) for q in ids},
        "post_still_unmatched": {q: (feats[q]["still_unmatched"], tie_hash("post_unm", q)) for q in ids},
        "post_new_q_cov": {q: (feats[q]["max_new_q_cov"], tie_hash("post_qcov", q)) for q in ids},
        "post_q_cov_gain": {q: (feats[q]["q_cov_gain"], tie_hash("post_qgain", q)) for q in ids},
        "post_nli_contradict": {q: (feats[q]["new_max_p_contradict"], tie_hash("post_contra", q)) for q in ids},
        "post_nli_unsupported": {q: (-feats[q]["combined_max_p_entail"], tie_hash("post_unsup", q)) for q in ids},
        "post_lex_plus_q_cov": {q: (feats[q]["answer_unmatched"], feats[q]["max_new_q_cov"], tie_hash("post_lq", q)) for q in ids},
        "post_conf_plus_contra": {q: (z_neg_conf[q] + z_contra[q], tie_hash("post_cc", q)) for q in ids},
        "post_lex_contra_qcov": {q: (z_unm[q] + z_contra[q] + z_qcov[q], tie_hash("post_lcq", q)) for q in ids},
        "oracle": {q: (gains[q], tie_hash("oracle", q)) for q in ids},
    }
    if oos_scores is not None:
        rankings["post_ridge_oos"] = {q: (oos_scores[q], tie_hash("post_ridge", q)) for q in ids}

    uniform_eff = uniform_expected_effects(gains, datasets, forced, eligible, percent)
    selections = {name: select_stratified(rank, datasets, forced, eligible, percent) for name, rank in rankings.items()}
    if fixed_selections:
        for name, chosen in fixed_selections.items():
            selections[name] = sorted(chosen)

    effects = {"uniform": uniform_eff}
    for name, chosen in selections.items():
        chosen_set = set(chosen)
        effects[name] = {q: gains[q] for q in chosen_set}
    for name in selections:
        if name != "oracle":
            effects[f"{name}_minus_uniform"] = {q: effects[name].get(q, 0.0) - uniform_eff.get(q, 0.0) for q in eligible}
            effects[f"{name}_minus_pre_lexical"] = {q: effects[name].get(q, 0.0) - effects["pre_lexical"].get(q, 0.0) for q in eligible}
            effects[f"{name}_minus_pre_confidence"] = {q: effects[name].get(q, 0.0) - effects["pre_confidence"].get(q, 0.0) for q in eligible}
    bands = paired_effects(effects, datasets)

    summary = {"uniform": {"delta_macro_f1": bands["uniform"]}}
    for name, chosen in selections.items():
        entry = {
            "reviews": len(chosen),
            "delta_macro_f1": bands[name],
            "em_fixes": sum(fixes[q] for q in chosen),
            "em_breaks": sum(breaks[q] for q in chosen),
            "positive_f1": sum(gains[q] > 0 for q in chosen),
        }
        if name != "oracle":
            entry["minus_uniform"] = bands[f"{name}_minus_uniform"]
            entry["minus_pre_lexical"] = bands[f"{name}_minus_pre_lexical"]
            entry["minus_pre_confidence"] = bands[f"{name}_minus_pre_confidence"]
        summary[name] = entry
    return summary


def analyze_post_retrieval_gating(native_dir: Path, runs_dir: Path) -> dict:
    # 1. Fit out-of-sample post-retrieval Ridge models on Original Qwen3-8B (completely disjoint from Confirmation!)
    q_folder = MODEL_DIRS["qwen"]
    sub_alloc_10 = read_json(runs_dir / "submission/allocations.json")["10"]
    orig_models = {}
    orig_summary = {}
    for model_key, folder in MODEL_DIRS.items():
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
        orig_summary[model_key] = {}
        for route, arm_rows in ((QUESTION_QUERY, q_arm), (ANSWER_QUERY, qa)):
            feats = post_retrieval_feature_map(cp, arm_rows, n_nli, route, h_nli, elig)
            gains = {q: token_f1(arm_rows[q]["answer"], pred[q]["golden_answers"]) - pred[q]["f1"] for q in elig}
            fixes = {q: int(exact_match(arm_rows[q]["answer"], pred[q]["golden_answers"]) > pred[q]["em"]) for q in elig}
            breaks = {q: int(exact_match(arm_rows[q]["answer"], pred[q]["golden_answers"]) < pred[q]["em"]) for q in elig}
            if model_key == "qwen":
                orig_models[route] = fit_ridge_post(feats, gains, POST_RIDGE_COLS)
            fixed_orig = {
                "pre_lexical": sub_alloc_10[model_key][route]["lexical"],
                "pre_confidence": sub_alloc_10[model_key][route]["confidence"],
                "pre_hybrid": sub_alloc_10[model_key][route]["hybrid"],
                "pre_nli": sub_alloc_10[model_key][route]["nli"],
            }
            orig_summary[model_key][route] = evaluate_post_gates(
                feats, gains, fixes, breaks, datasets, forced, set(elig), 10, fixed_selections=fixed_orig
            )

    # 2. Evaluate on 1,000 frozen Qwen confirmation states (reasoning_review_2048: short vs thinking 2048)
    r_dir = runs_dir / "reasoning_review_2048"
    plan = read_json(r_dir / "protocol.json")
    conf_seed = runs_dir / "routing_study/confirmation" / q_folder
    conf_base = read_study(conf_seed)
    conf_cp = load_records(conf_seed / "checkpoints.jsonl")
    conf_pred = load_records(conf_seed / "predictions.jsonl")
    conf_qa = load_records(conf_seed / "outcomes.jsonl")
    conf_q = load_records(runs_dir / "routing_study/confirmation_questions" / q_folder / "question_only.jsonl")
    r_nli = load_records(runs_dir / "layer_a_nli/post_retrieval_nli/reasoning_1000_Qwen3-8B.jsonl")
    r_hist_nli = {q: max((x["p_entail"] for x in r["history"]), default=0.0) for q, r in r_nli.items()}

    qids = plan["question_ids"]
    r_datasets: dict[str, list[str]] = defaultdict(list)
    for q in qids:
        r_datasets[conf_pred[q]["dataset"]].append(q)
    r_datasets = dict(sorted(r_datasets.items()))
    r_forced = {q: conf_cp[q]["forced"] for q in qids}
    r_elig = set(qids)

    # Match Table 5 / Table A32 exact pre-retrieval selections using read_study's ranked strata.
    total_10 = (len(qids) * 10 + 50) // 100
    ds_quotas_10 = apportion(total_10, {d: len(ids) for d, ids in r_datasets.items()})
    fixed_r1000: dict[str, list[str]] = {"pre_lexical": [], "pre_confidence": [], "pre_hybrid": []}
    for ds, quota in sorted(ds_quotas_10.items()):
        groups = {flag: [q for q in r_datasets[ds] if r_forced[q] == flag] for flag in (False, True)}
        seats = apportion(quota, {flag: len(ids) for flag, ids in groups.items()})
        for flag, k in seats.items():
            for out_key, base_gate in (("pre_lexical", "lexical"), ("pre_confidence", "confidence"), ("pre_hybrid", "hybrid")):
                ordered = [q for q in conf_base["ranked"][(ds, flag)][base_gate] if q in r_elig]
                fixed_r1000[out_key].extend(ordered[:k])

    # Record exact minimum remaining token budget across the 1,000 sampled states (for P0 §3.3 clarity!)
    min_rem_gen = min(initial_budget(conf_cp[q]).remaining()["generated_tokens"] for q in qids)
    min_rem_calls = min(initial_budget(conf_cp[q]).remaining()["llm_calls"] for q in qids)

    reasoning_summary = {
        "questions": len(qids),
        "min_remaining_generated_tokens": int(min_rem_gen),
        "min_remaining_llm_calls": int(min_rem_calls),
        "modes": {},
    }
    for mode in ("short", "thinking"):
        reasoning_summary["modes"][mode] = {}
        for route, probe_rows in ((QUESTION_QUERY, conf_q), (ANSWER_QUERY, conf_qa)):
            decodes = load_records(r_dir / f"{mode}_{route}.jsonl")
            feats = post_retrieval_feature_map(conf_cp, probe_rows, r_nli, route, r_hist_nli, qids)
            oos_scores = {q: predict_ridge_post(feats[q], orig_models[route]) for q in qids}
            gains = {q: token_f1(decodes[q]["answer"], conf_pred[q]["golden_answers"]) - conf_pred[q]["f1"] for q in qids}
            fixes = {q: int(exact_match(decodes[q]["answer"], conf_pred[q]["golden_answers"]) > conf_pred[q]["em"]) for q in qids}
            breaks = {q: int(exact_match(decodes[q]["answer"], conf_pred[q]["golden_answers"]) < conf_pred[q]["em"]) for q in qids}
            # Mean post-retrieval NLI scoring overhead per question (just the 3 new passages!)
            mean_nli_pairs = fmean(len(r_nli[q][route]) for q in qids)
            mean_nli_toks = fmean(sum(x["input_tokens"] for x in r_nli[q][route]) for q in qids)
            reasoning_summary["modes"][mode][route] = {
                "nli_new_pairs_per_q": mean_nli_pairs,
                "nli_new_tokens_per_q": mean_nli_toks,
                "gates": evaluate_post_gates(
                    feats, gains, fixes, breaks, r_datasets, r_forced, r_elig, 10,
                    oos_scores=oos_scores, fixed_selections=fixed_r1000,
                ),
            }

    return {"original_3125": orig_summary, "reasoning_1000": reasoning_summary}


# ---------------------------------------------------------------------------
# 4. P0 Extra Statistical Contrasts (Table 1 vs Uniform + Direct Qwen - Llama)
# ---------------------------------------------------------------------------

def analyze_p0_contrasts(native_dir: Path, runs_dir: Path) -> dict:
    # A. Table 1 gate - uniform paired 95% CIs on Original 3,125 (matching submission/allocations.json!)
    sub_alloc = read_json(runs_dir / "submission/allocations.json")["10"]
    sub_analysis = read_json(runs_dir / "submission/analysis.json")
    policies = [p for p in sub_analysis["policies"] if p not in ("random_expected", "oracle")]

    table1_vs_uniform = {}
    orig_studies = {}
    for model_key, folder in MODEL_DIRS.items():
        qa_study = read_study(native_dir / folder)
        q_study = read_study(native_dir / folder, runs_dir / "query_only" / folder / "question_only.jsonl")
        orig_studies[model_key] = {QUESTION_QUERY: q_study, ANSWER_QUERY: qa_study}
        datasets = qa_study["datasets"]
        forced = {q: qa_study["checkpoints"][q]["forced"] for q in qa_study["gains"]}
        eligible = set(qa_study["gains"])

        table1_vs_uniform[model_key] = {}
        for route, study in ((QUESTION_QUERY, q_study), (ANSWER_QUERY, qa_study)):
            unif = uniform_expected_effects(study["gains"], datasets, forced, eligible, 10)
            effects = {}
            for pol in policies:
                chosen = set(sub_alloc[model_key][route][pol])
                effects[pol] = {q: (study["gains"][q] if q in chosen else 0.0) - unif.get(q, 0.0) for q in eligible}
            table1_vs_uniform[model_key][route] = paired_effects(effects, datasets)

    # B. Direct paired Qwen - Llama macro-F1 contrasts on the EXACT SAME 3,125 questions (Original + Confirmation)
    qwen_minus_llama = {}
    # Original 7-benchmark cohort
    orig_ds = orig_studies["qwen"][ANSWER_QUERY]["datasets"]
    orig_eff = {}
    for route in (QUESTION_QUERY, ANSWER_QUERY):
        for pol in ("lexical", "confidence", "hybrid", "oracle"):
            q_set = set(sub_alloc["qwen"][route][pol])
            l_set = set(sub_alloc["llama"][route][pol])
            q_g = orig_studies["qwen"][route]["gains"]
            l_g = orig_studies["llama"][route]["gains"]
            all_ids = set(q_g) | set(l_g)
            orig_eff[(route, pol)] = {
                q: (q_g[q] if q in q_set else 0.0) - (l_g[q] if q in l_set else 0.0) for q in all_ids
            }
    orig_bands = paired_effects(orig_eff, orig_ds)
    qwen_minus_llama["original"] = {
        route: {pol: orig_bands[(route, pol)] for pol in ("lexical", "confidence", "hybrid", "oracle")}
        for route in (QUESTION_QUERY, ANSWER_QUERY)
    }

    # Disjoint Confirmation 6-benchmark cohort
    conf_root = runs_dir / "routing_study"
    conf_alloc = read_json(conf_root / "confirm_queries/allocations.json")["10"]
    conf_studies = {}
    for model_key, folder in MODEL_DIRS.items():
        qa_study = read_study(conf_root / "confirmation" / folder)
        q_study = read_study(conf_root / "confirmation" / folder, conf_root / "confirmation_questions" / folder / "question_only.jsonl")
        conf_studies[model_key] = {QUESTION_QUERY: q_study, ANSWER_QUERY: qa_study}
    conf_ds = conf_studies["qwen"][ANSWER_QUERY]["datasets"]
    conf_eff = {}
    conf_vs_unif = {}
    for model_key in ("qwen", "llama"):
        conf_vs_unif[model_key] = {}
        for route in (QUESTION_QUERY, ANSWER_QUERY):
            st = conf_studies[model_key][route]
            forced = {q: st["checkpoints"][q]["forced"] for q in st["gains"]}
            elig = set(st["gains"])
            unif = uniform_expected_effects(st["gains"], conf_ds, forced, elig, 10)
            ceff = {}
            for pol in ("lexical", "confidence", "hybrid"):
                chosen = set(conf_alloc[model_key][route][pol])
                ceff[pol] = {q: (st["gains"][q] if q in chosen else 0.0) - unif.get(q, 0.0) for q in elig}
            conf_vs_unif[model_key][route] = paired_effects(ceff, conf_ds)

    for route in (QUESTION_QUERY, ANSWER_QUERY):
        for pol in ("lexical", "confidence", "hybrid", "oracle"):
            q_set = set(conf_alloc["qwen"][route][pol])
            l_set = set(conf_alloc["llama"][route][pol])
            q_g = conf_studies["qwen"][route]["gains"]
            l_g = conf_studies["llama"][route]["gains"]
            all_ids = set(q_g) | set(l_g)
            conf_eff[(route, pol)] = {
                q: (q_g[q] if q in q_set else 0.0) - (l_g[q] if q in l_set else 0.0) for q in all_ids
            }
    conf_bands = paired_effects(conf_eff, conf_ds)
    qwen_minus_llama["confirmation"] = {
        route: {pol: conf_bands[(route, pol)] for pol in ("lexical", "confidence", "hybrid", "oracle")}
        for route in (QUESTION_QUERY, ANSWER_QUERY)
    }

    return {
        "table1_vs_uniform": table1_vs_uniform,
        "confirmation_vs_uniform": conf_vs_unif,
        "qwen_minus_llama": qwen_minus_llama,
    }


def analyze_alias_support_audit(runs_dir: Path) -> dict | None:
    audit_path = runs_dir / "alias_support_audit/judgments.jsonl"
    if not audit_path.is_file():
        return None
    protocol = read_json(runs_dir / "alias_support_audit/protocol.json")
    rows = [json.loads(line) for line in audit_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    out = {"verifier_model": protocol["verifier_model"], "models": {}}
    for model_key in ("qwen", "llama"):
        out["models"][model_key] = {}
        for bucket in ("wrong_alias", "fixed_calibration"):
            sub = [r for r in rows if r["model_key"] == model_key and r["bucket"] == bucket]
            n = len(sub)
            counts = Counter(r["label"] for r in sub)
            out["models"][model_key][bucket] = {
                "n": n,
                "supports": counts["SUPPORTS"],
                "partial": counts["PARTIAL"],
                "mention_only": counts["MENTION_ONLY"],
                "unparsed": counts["UNPARSED"],
                "supports_rate": (counts["SUPPORTS"] / n) if n else 0.0,
                "partial_rate": (counts["PARTIAL"] / n) if n else 0.0,
                "mention_only_rate": (counts["MENTION_ONLY"] / n) if n else 0.0,
            }
    return out


def analyze(native_dir: Path, runs_dir: Path) -> dict:
    report = {
        "evidence_ablation": analyze_evidence_ablation(native_dir, runs_dir),
        "gold_alias_entailment": analyze_gold_entailment(native_dir, runs_dir),
        "post_retrieval_gating": analyze_post_retrieval_gating(native_dir, runs_dir),
        "p0_contrasts": analyze_p0_contrasts(native_dir, runs_dir),
    }
    audit = analyze_alias_support_audit(runs_dir)
    if audit is not None:
        report["alias_support_audit"] = audit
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
