"""CPU replays of archived caches requested in the second ACL 2027 review round.

1. Where each agent stops without searching (per benchmark, single- vs multi-hop), and whether Search-R1's
   concise-answer example changed its zero-search rate or search depth.
2. Table 2b subgroups under common acceptance rules (deployed, permissive, old-history guard, expanded guard),
   including the decomposition of Original Qwen's searched-unmatched Retrieve-minus-Reread gain.
3. Single- vs multi-hop split of the 10% budgeted gain (Table 2a) and of the runtime rules (Table 3b).
4. Table 3b crossed with acceptance rules (forced search vs. reviews under the same guard), paired break-count
   differences, and per-question cost (LLM calls, retrievals, input and generated tokens).
5. Table 6 additions: probe/review counts, in-domain cross-fitted Ridge and boosted-tree routers, and
   reselection-in-bootstrap intervals for every matched-cap policy.
6. Which questions the three-run paired replication fixes.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_matched_budgets import LEXICAL_TIE_SEED, apportion
from analyze_par_nonlinear_routing import TREE_OPTIONS
from analyze_par_revision_controls import datasets
from analyze_par_reviewer_diagnostics import analyze_matched_cap_learned_routers
from analyze_par_routing import normalized_digest, write_json
from analyze_par_submission import FOLDS
from par_budget_study import evidence_for, load_records, proposal_matched
from par_routing_features import FEATURES, features
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_action_validation import allocations, input_groups
from run_par_native_study import MAX_ANSWER_CHARS

MULTI_HOP = {"hotpotqa", "2wikimultihopqa", "musique", "bamboogle"}
DRAWS = 10_000
SEED = 2027


def hop(dataset: str) -> str:
    return "multi" if dataset.lower() in MULTI_HOP else "single"


def effect(vec: dict[str, float], preds: dict, ids) -> dict:
    return paired_effects({"x": {q: vec[q] for q in ids}}, datasets(preds, list(ids)))["x"]


def pts(e: dict) -> str:
    return f"{100 * e['estimate']:+.2f} [{100 * e['ci95'][0]:+.2f}, {100 * e['ci95'][1]:+.2f}]"


# 1. Zero-search profile -----------------------------------------------------------------------------------------

def zero_search_profile(native: Path, runs: Path) -> dict:
    sources = {
        "qwen_original": native / "Qwen3-8B",
        "llama_original": native / "Llama-3.1-8B-Instruct",
        "qwen_confirmation": runs / "routing_study/confirmation/Qwen3-8B",
        "qwen_new_validation": runs / "action_validation",
        "search_r1_trained_validation": runs / "search_r1_independent",
        "search_r1_pilot_500": runs / "search_r1_validation",
        "search_r1_concise_500": runs / "search_r1_brief_prompt",
    }
    out = {}
    for name, src in sources.items():
        cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
        depth = {q: cp[q]["usage"]["retrieval_calls"] for q in cp}
        by_ds, by_hop = defaultdict(list), defaultdict(list)
        for q in cp:
            by_ds[pr[q]["dataset"]].append(depth[q] == 0)
            by_hop[hop(pr[q]["dataset"])].append(depth[q] == 0)
        d0 = [q for q in cp if depth[q] == 0]
        out[name] = {
            "n": len(cp), "zero_search": len(d0), "zero_search_rate": len(d0) / len(cp),
            "mean_depth": sum(depth.values()) / len(cp),
            "per_dataset": {ds: sum(v) / len(v) for ds, v in sorted(by_ds.items())},
            "per_hop": {h: {"n": len(v), "rate": sum(v) / len(v)} for h, v in sorted(by_hop.items())},
            "zero_search_initial_em": sum(int(exact_match(cp[q]["answer"], pr[q]["golden_answers"])) for q in d0) / max(1, len(d0)),
        }
    pilot = load_records(sources["search_r1_pilot_500"] / "checkpoints.jsonl")
    concise = load_records(sources["search_r1_concise_500"] / "checkpoints.jsonl")
    shared = sorted(set(pilot) & set(concise))
    dp = {q: pilot[q]["usage"]["retrieval_calls"] for q in shared}
    dc = {q: concise[q]["usage"]["retrieval_calls"] for q in shared}
    out["search_r1_prompt_edit"] = {
        "shared": len(shared),
        "zero_search_pilot": sum(dp[q] == 0 for q in shared), "zero_search_concise": sum(dc[q] == 0 for q in shared),
        "mean_depth_pilot": sum(dp.values()) / len(shared), "mean_depth_concise": sum(dc.values()) / len(shared),
        "same_depth": sum(dp[q] == dc[q] for q in shared),
    }
    return out


# 2. Common acceptance -------------------------------------------------------------------------------------------

def common_acceptance(native: Path, runs: Path) -> dict:
    cohorts = {
        "qwen_original": (native / "Qwen3-8B/checkpoints.jsonl", native / "Qwen3-8B/predictions.jsonl",
                          runs / "evidence_ablation/Qwen3-8B/no_probe.jsonl", runs / "query_only/Qwen3-8B/question_only.jsonl"),
        "qwen_new_validation": (runs / "action_validation/checkpoints.jsonl", runs / "action_validation/predictions.jsonl",
                                runs / "action_validation/reread.jsonl", runs / "action_validation/retrieve.jsonl"),
    }
    out = {}
    for name, (cp_p, pr_p, rr_p, rt_p) in cohorts.items():
        cp, pr, rr, rt = (load_records(p) for p in (cp_p, pr_p, rr_p, rt_p))
        groups = input_groups(cp)
        res = {}
        for group in ("searched_unmatched", "zero_unmatched"):
            ids = sorted(q for q, g in groups.items() if g == group and q in rr and q in rt)
            f1, em = defaultdict(dict), defaultdict(dict)
            for q in ids:
                golds, draft = pr[q]["golden_answers"], cp[q]["answer"]
                ev_old = evidence_for(cp[q])
                ev_new = evidence_for(cp[q], [Passage(**{**p, "score": 0.0}) for p in rt[q]["passages"]])
                for arm, row in (("R", rr[q]), ("T", rt[q])):
                    rules = {
                        "deployed": row["proposal_matched"],
                        "permissive": row["proposal"].strip().lower() not in {"", "unknown"},
                        "old_guard": proposal_matched(row["proposal"], ev_old),
                        "expanded_guard": proposal_matched(row["proposal"], ev_new),
                    }
                    for rule, ok in rules.items():
                        ans = (row["proposal"] if ok else draft).strip()[:MAX_ANSWER_CHARS]
                        f1[f"{arm}_{rule}"][q] = float(token_f1(ans, golds)) - float(pr[q]["f1"])
                        em[f"{arm}_{rule}"][q] = int(exact_match(ans, golds)) - int(pr[q]["em"])
            vecs = {}
            for rule in ("deployed", "permissive", "old_guard", "expanded_guard"):
                vecs[f"T_minus_R_{rule}"] = {q: f1[f"T_{rule}"][q] - f1[f"R_{rule}"][q] for q in ids}
                vecs[f"T_minus_K_{rule}"] = f1[f"T_{rule}"]
                vecs[f"R_minus_K_{rule}"] = f1[f"R_{rule}"]
            vecs["T_expanded_minus_T_old"] = {q: f1["T_expanded_guard"][q] - f1["T_old_guard"][q] for q in ids}
            vecs["T_old_minus_R_old"] = {q: f1["T_old_guard"][q] - f1["R_old_guard"][q] for q in ids}
            fb = {k: {"fix": sum(v[q] > 0 for q in ids), "break": sum(v[q] < 0 for q in ids)} for k, v in em.items()}
            res[group] = {"n": len(ids), "contrasts": paired_effects(vecs, datasets(pr, ids)), "em": fb}
        out[name] = res
    return out


# 3. Hop split of the 10% budgeted gain ----------------------------------------------------------------------------

def budget_hop_split(native: Path, runs: Path) -> dict:
    cohorts = {
        "qwen_original": (native / "Qwen3-8B", runs / "evidence_ablation/Qwen3-8B/no_probe.jsonl",
                          runs / "query_only/Qwen3-8B/question_only.jsonl"),
        "qwen_new_validation": (runs / "action_validation", runs / "action_validation/reread.jsonl",
                                runs / "action_validation/retrieve.jsonl"),
    }
    out = {}
    for name, (src, rr_p, rt_p) in cohorts.items():
        cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
        seats = set(allocations(cp, pr)["lexical"])
        s_rt = score_answers(pr, load_records(rt_p))
        s_rr = score_answers(pr, load_records(rr_p))
        ids = sorted(pr)
        vecs = {}
        for h in ("single", "multi"):
            for depth_name, test in (("zero", lambda q: cp[q]["usage"]["retrieval_calls"] == 0),
                                     ("searched", lambda q: cp[q]["usage"]["retrieval_calls"] > 0)):
                keep = {q for q in seats if hop(pr[q]["dataset"]) == h and test(q)}
                vecs[f"T_minus_K_{h}_{depth_name}"] = {q: s_rt[q]["f1"] if q in keep else 0.0 for q in ids}
                vecs[f"T_minus_R_{h}_{depth_name}"] = {q: s_rt[q]["f1"] - s_rr[q]["f1"] if q in keep else 0.0 for q in ids}
            keep = {q for q in seats if hop(pr[q]["dataset"]) == h}
            vecs[f"T_minus_K_{h}"] = {q: s_rt[q]["f1"] if q in keep else 0.0 for q in ids}
        seat_counts = Counter((hop(pr[q]["dataset"]), "zero" if cp[q]["usage"]["retrieval_calls"] == 0 else "searched") for q in seats)
        fixes = Counter((hop(pr[q]["dataset"]), "zero" if cp[q]["usage"]["retrieval_calls"] == 0 else "searched")
                        for q in seats if s_rt[q]["em_fix"])
        out[name] = {"seats": {f"{h}_{d}": c for (h, d), c in sorted(seat_counts.items())},
                     "retrieve_fixes": {f"{h}_{d}": c for (h, d), c in sorted(fixes.items())},
                     "contributions": paired_effects(vecs, datasets(pr, ids))}
    return out


# 4. Runtime rules crossed with acceptance -----------------------------------------------------------------------

def runtime_cohorts(runs: Path) -> dict:
    s1 = json.loads((runs / "reasoning_review_2048/protocol.json").read_text(encoding="utf-8"))["question_ids"]
    s2 = json.loads((runs / "fresh_cascade_eval/protocol.json").read_text(encoding="utf-8"))["question_ids"]
    conf = runs / "routing_study/confirmation/Qwen3-8B"
    return {
        "confirmation_2000": (load_records(conf / "checkpoints.jsonl"), load_records(conf / "predictions.jsonl"),
                              s1 + s2, runs / "depth0_branch_control"),
        "new_validation_2700": (load_records(runs / "action_validation/checkpoints.jsonl"),
                                load_records(runs / "action_validation/predictions.jsonl"), None,
                                runs / "depth0_runtime_newval"),
    }


def pooled_diff_ci(a: dict[str, int], b: dict[str, int], preds: dict, ids: list[str]) -> dict:
    """Dataset-stratified bootstrap of the pooled count difference sum(a - b), expressed per 1,000 questions."""
    rng = np.random.default_rng(SEED)
    by_ds = defaultdict(list)
    for q in ids:
        by_ds[preds[q]["dataset"]].append(a[q] - b[q])
    arrays = [np.array(v, dtype=float) for v in by_ds.values()]
    n = len(ids)
    est = sum(arr.sum() for arr in arrays)
    draws = np.zeros(DRAWS)
    for arr in arrays:
        draws += arr[rng.integers(0, len(arr), size=(DRAWS, len(arr)))].sum(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"count": float(est), "per_1k": 1000 * est / n, "ci95_per_1k": [1000 * lo / n, 1000 * hi / n]}


def runtime_crossed(runs: Path) -> dict:
    out = {}
    for name, (cp, pr, ids, arm_dir) in runtime_cohorts(runs).items():
        ids = sorted(ids or pr)
        d0 = {q for q in ids if cp[q]["usage"]["retrieval_calls"] == 0}
        arms = {a: load_records(arm_dir / f"{a}.jsonl") for a in
                ("pre_forced_searchr1", "short_q_show", "thinking_q_hide", "thinking_q_show")}
        p1 = load_records(runs / "depth0_followup_2x2/rankings_p1_p2.jsonl")

        def final(arm: str, rule: str, q: str) -> str:
            draft = cp[q]["answer"]
            row = arms[arm][q]
            if arm == "pre_forced_searchr1":
                if rule == "lexical_all":
                    ev = evidence_for(cp[q], [Passage(**{**p, "score": 0.0}) for p in p1[q]["p1"]]) if q in p1 else None
                    ok = row.get("grounded") if ev is None else proposal_matched(row["answer"], ev)
                    return row["answer"] if ok else draft
                return row["answer"]
            if rule == "no_guard":
                return row["answer_permissive_fallback"]
            return row["answer"]

        res = {}
        for rule in ("deployed", "no_guard", "lexical_all"):
            deltas, brk, fix = {}, {}, {}
            for arm in arms:
                d, b, f = {}, {}, {}
                for q in ids:
                    if q in d0:
                        ans = final(arm, rule, q)
                        golds = pr[q]["golden_answers"]
                        d[q] = float(token_f1(ans, golds)) - float(pr[q]["f1"])
                        e1, e0 = int(exact_match(ans, golds)), int(exact_match(pr[q]["answer"], golds))
                        b[q], f[q] = int(e0 == 1 and e1 == 0), int(e0 == 0 and e1 == 1)
                    else:
                        d[q], b[q], f[q] = 0.0, 0, 0
                deltas[arm], brk[arm], fix[arm] = d, b, f
            vecs = dict(deltas)
            for arm in ("short_q_show", "thinking_q_hide", "thinking_q_show"):
                vecs[f"{arm}_minus_forced"] = {q: deltas[arm][q] - deltas["pre_forced_searchr1"][q] for q in ids}
            eff = paired_effects(vecs, datasets(pr, ids))
            res[rule] = {
                "effects": eff,
                "fix_break": {arm: {"fix": sum(fix[arm].values()), "break": sum(brk[arm].values())} for arm in arms},
                "forced_minus_review_breaks": {arm: pooled_diff_ci(brk["pre_forced_searchr1"], brk[arm], pr, ids)
                                               for arm in ("short_q_show", "thinking_q_hide", "thinking_q_show")},
            }
        n = len(ids)
        base = {k: sum(cp[q]["usage"][k] for q in ids) for k in ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")}
        costs = {"keep": {k: v / n for k, v in base.items()}}
        for arm, rows in arms.items():
            extra = {"llm_calls": sum(rows[q].get("llm_calls", 1) for q in d0),
                     "retrieval_calls": len(d0),
                     "prompt_tokens": sum(rows[q]["prompt_tokens"] for q in d0),
                     "generated_tokens": sum(rows[q]["generated_tokens"] for q in d0)}
            costs[arm] = {k: (base[k] + extra[k]) / n for k in base}
            costs[arm]["per_stop_generated"] = extra["generated_tokens"] / len(d0)
            costs[arm]["per_stop_prompt"] = extra["prompt_tokens"] / len(d0)
            if arm == "pre_forced_searchr1":
                costs[arm]["second_search_requested_then_forced"] = sum(bool(rows[q]["forced"]) for q in d0)
        hop_eff = {}
        for h in ("single", "multi"):
            hq = [q for q in sorted(d0) if hop(pr[q]["dataset"]) == h]
            conditional = {}
            for arm in arms:
                vec = {q: float(token_f1(final(arm, "deployed", q), pr[q]["golden_answers"])) - float(pr[q]["f1"]) for q in hq}
                conditional[arm] = effect(vec, pr, hq)
            hop_eff[h] = {"stops": len(hq), "conditional": conditional}
        out[name] = {"n": n, "zero_search_stops": len(d0), "rules": res, "costs": costs, "zero_search_by_hop": hop_eff}
    return out


# 5. Table 6 additions -------------------------------------------------------------------------------------------

def crossfit_scores(cp: dict, pr: dict, ids: list[str], target: dict[str, float]) -> dict[str, dict[str, float]]:
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x = np.array([[features(cp[q])[k] for k in FEATURES] for q in ids], dtype=float)
    y = np.array([target[q] for q in ids])
    folds = np.array([int(normalized_digest(pr[q]["question"])[:12], 16) % FOLDS for q in ids])
    scores = {"ridge_crossfit": np.zeros(len(ids)), "tree_crossfit": np.zeros(len(ids))}
    for k in range(FOLDS):
        train, test = folds != k, folds == k
        ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0)).fit(x[train], y[train])
        tree = HistGradientBoostingRegressor(**TREE_OPTIONS).fit(x[train], y[train])
        scores["ridge_crossfit"][test] = ridge.predict(x[test])
        scores["tree_crossfit"][test] = tree.predict(x[test])
    return {name: dict(zip(ids, arr.tolist())) for name, arr in scores.items()}


def matched_cap_extensions(native: Path, runs: Path) -> dict:
    from analyze_par_layer_b import post_retrieval_feature_map, predict_ridge_post
    from analyze_par_submission import QUESTION_QUERY
    from run_par_repeated_e2e_runs import fit_locked_models

    base = analyze_matched_cap_learned_routers(native, runs)
    m_pre15, m_postlex = fit_locked_models(native, runs)
    out = {}
    for label, src, restrict in (("new_qwen", runs / "action_validation", True),
                                 ("ppo_search_r1", runs / "search_r1_independent", False)):
        cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
        rr, rt = load_records(src / "reread.jsonl"), load_records(src / "retrieve.jsonl")
        groups = input_groups(cp)
        elig = sorted(q for q in groups if (q in rr or not restrict))
        s_rr, s_rt = score_answers(pr, rr), score_answers(pr, rt)
        d_rr = {q: s_rr[q]["f1"] for q in elig}
        d_rt = {q: s_rt[q]["f1"] for q in elig}
        depth = {q: cp[q]["usage"]["retrieval_calls"] for q in elig}
        matched = {q: groups[q].endswith("_matched") for q in elig}
        tie = {q: hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest() for q in elig}
        dummy_n = {q: {"history": [], QUESTION_QUERY: []} for q in elig}
        feats = post_retrieval_feature_map(cp, rt, dummy_n, QUESTION_QUERY, {q: 0.0 for q in elig}, elig)
        pre15 = {q: predict_ridge_post(feats[q], m_pre15) for q in elig}
        postlex = {q: predict_ridge_post(feats[q], m_postlex) for q in elig}
        cf = crossfit_scores(cp, pr, elig, d_rt)
        cf_tr = crossfit_scores(cp, pr, elig, {q: d_rt[q] - d_rr[q] for q in elig})
        cf_rk = crossfit_scores(cp, pr, elig, d_rr)

        # Static ranks (lower = earlier) for every policy, mirroring analyze_matched_cap_learned_routers
        def rank(key) -> dict[str, int]:
            return {q: i for i, q in enumerate(sorted(elig, key=key))}
        ranks = {
            "pre_lex": (rank(lambda q: (matched[q], tie[q], q)), None),
            "zero_first": (rank(lambda q: (depth[q] > 0, matched[q], tie[q], q)), None),
            "history": (rank(lambda q: (matched[q], depth[q] > 0, tie[q], q)),
                        rank(lambda q: (not depth[q], not matched[q], -depth[q], tie[q], q))),
            "pre15_ridge": (rank(lambda q: (-pre15[q], tie[q], q)), None),
            "ridge_crossfit": (rank(lambda q: (-cf["ridge_crossfit"][q], tie[q], q)), None),
            "tree_crossfit": (rank(lambda q: (-cf["tree_crossfit"][q], tie[q], q)), None),
            # Retrieval slots by predicted T-R, remaining seats by predicted R-K
            "tr_ridge_crossfit": (rank(lambda q: (-cf_tr["ridge_crossfit"][q], tie[q], q)),
                                  rank(lambda q: (-cf_rk["ridge_crossfit"][q], tie[q], q))),
            "tr_tree_crossfit": (rank(lambda q: (-cf_tr["tree_crossfit"][q], tie[q], q)),
                                 rank(lambda q: (-cf_rk["tree_crossfit"][q], tie[q], q))),
        }
        pre15_rank = ranks["pre15_ridge"][0]

        n_by_ds = Counter(pr[q]["dataset"] for q in pr)
        ds_names = sorted(n_by_ds)
        ds_seats = apportion((len(pr) * 10 + 50) // 100, n_by_ds)
        total_ret = (5 * len(pr) + 50) // 100
        # Ineligible questions stay in the sample (they set dataset sizes) but are never selected
        all_by_ds = {ds: [q for q in sorted(pr) if pr[q]["dataset"] == ds] for ds in ds_names}

        def run(sample):
            picks = select_resampled(sample, ranks, postlex, pre15_rank, ds_names, ds_seats, total_ret, cp, d_rt)
            return picks, value_resampled(sample, picks, pr, d_rt, d_rr, ds_names)

        point_picks, point = run(all_by_ds)
        rng = np.random.default_rng(SEED)
        names = sorted(point)
        draws = {p: [] for p in names}
        n_draws = 2_000
        for _ in range(n_draws):
            # Resampled duplicates keep distinct keys so selection treats them as separate questions
            sample = {}
            for ds in ds_names:
                base_q = all_by_ds[ds]
                idx = rng.integers(0, len(base_q), size=len(base_q))
                sample[ds] = [f"{base_q[i]}#{j}" for j, i in enumerate(idx)]
            _, v = run(sample)
            for p in names:
                draws[p].append(v[p])
        arr = {p: np.array(v) for p, v in draws.items()}

        def ci(x: np.ndarray, est: float) -> dict:
            lo, hi = np.quantile(x, [0.025, 0.975])
            return {"estimate": est, "ci95": [float(lo), float(hi)]}

        resel = {p: ci(arr[p], point[p]) for p in names}
        for p in names:
            if p != "history":
                resel[f"history_minus_{p}"] = ci(arr["history"] - arr[p], point["history"] - point[p])
        resel["zero_first_minus_pre_lex"] = ci(arr["zero_first"] - arr["pre_lex"], point["zero_first"] - point["pre_lex"])

        # Fixed-selection effects and counts for the in-domain routers
        fixed = {}
        for pol in ("ridge_crossfit", "tree_crossfit", "tr_ridge_crossfit", "tr_tree_crossfit"):
            retr, rere = point_picks[pol]
            vec = {q: 0.0 for q in pr}
            for q in retr:
                vec[q] = d_rt[q]
            for q in rere:
                vec[q] = d_rr[q]
            hist = {q: 0.0 for q in pr}
            for q in point_picks["history"][0]:
                hist[q] = d_rt[q]
            for q in point_picks["history"][1]:
                hist[q] = d_rr[q]
            eff = paired_effects({"minus_keep": vec, "history_minus": {q: hist[q] - vec[q] for q in pr}}, datasets(pr, pr))
            fixed[pol] = {
                **eff, "retrievals": len(retr), "rereads": len(rere),
                "zero_search_retrievals": sum(depth[q] == 0 for q in retr),
                "em_fix": sum(s_rt[q]["em_fix"] for q in retr) + sum(s_rr[q]["em_fix"] for q in rere),
                "em_break": sum(s_rt[q]["em_break"] for q in retr) + sum(s_rr[q]["em_break"] for q in rere),
            }
        out[label] = {"counts": {p: {k: v for k, v in s.items() if k != "minus_keep"} for p, s in base[label]["policies"].items()},
                      "in_domain_routers": fixed, "reselection": resel, "reselection_draws": n_draws,
                      "point_check": {p: point[p] for p in names}}
    return out


def strip(q: str) -> str:
    return q.split("#", 1)[0]


def select_resampled(sample, ranks, postlex, pre15_rank, ds_names, ds_seats, total_ret, cp, d_rt):
    cells = {}
    for ds in ds_names:
        el = [q for q in sample[ds] if strip(q) in d_rt]
        for forced, quota in apportion(ds_seats[ds], {f: sum(cp[strip(q)]["forced"] == f for q in el) for f in (False, True)}).items():
            cells[ds, forced] = (quota, [q for q in el if cp[strip(q)]["forced"] == forced])
    ret_quota = apportion(total_ret, Counter({c: v[0] for c, v in cells.items()}))
    picks = defaultdict(lambda: ([], []))
    for cell, (seats, items) in cells.items():
        k = ret_quota[cell]
        for pol, (r1, r2) in ranks.items():
            order = sorted(range(len(items)), key=lambda i: (r1[strip(items[i])], i))
            retr = order[:k]
            if r2 is None:
                rere = order[k:seats]
            else:
                taken = set(retr)
                rest = sorted((i for i in range(len(items)) if i not in taken), key=lambda i: (r2[strip(items[i])], i))
                rere = rest[:seats - len(retr)]
            picks[pol][0].extend(items[i] for i in retr)
            picks[pol][1].extend(items[i] for i in rere)
        order = sorted(range(len(items)), key=lambda i: (ranks["pre_lex"][0][strip(items[i])], i))
        retr = [i for i in order[:k] if postlex[strip(items[i])] > 0]
        taken = set(retr)
        rest = sorted((i for i in range(len(items)) if i not in taken), key=lambda i: (pre15_rank[strip(items[i])], i))
        picks["capped_postlex"][0].extend(items[i] for i in retr)
        picks["capped_postlex"][1].extend(items[i] for i in rest[:seats - len(retr)])
    return picks


def value_resampled(sample, picks, pr, d_rt, d_rr, ds_names):
    res = {}
    sizes = {ds: len(sample[ds]) for ds in ds_names}
    for pol, (retr, rere) in picks.items():
        tot = defaultdict(float)
        for q in retr:
            tot[pr[strip(q)]["dataset"]] += d_rt[strip(q)]
        for q in rere:
            tot[pr[strip(q)]["dataset"]] += d_rr[strip(q)]
        res[pol] = sum(tot[ds] / sizes[ds] for ds in ds_names) / len(ds_names)
    return res


# 6. Three-run replication fixes ---------------------------------------------------------------------------------

def cross_run_fixes(runs: Path) -> dict:
    out = {}
    for i in range(3):
        pr = load_records(runs / f"repeated_e2e_runs/run{i}/predictions.jsonl")
        rows = load_records(runs / f"cross_run_paired_check/run{i}_retrieve.jsonl")
        fixes = sorted(q for q, r in rows.items()
                       if exact_match(r["answer"], pr[q]["golden_answers"]) > exact_match(pr[q]["answer"], pr[q]["golden_answers"]))
        seats = sorted(rows)
        out[f"run{i}"] = {"fixes": fixes, "seats": len(seats)}
    sets = [set(v["fixes"]) for v in out.values()]
    seat_sets = [set(load_records(runs / f"cross_run_paired_check/run{i}_retrieve.jsonl")) for i in range(3)]
    out["same_fixes_all_runs"] = sets[0] == sets[1] == sets[2]
    out["shared_seats_all_runs"] = len(seat_sets[0] & seat_sets[1] & seat_sets[2])
    return out


# 7. Rerun noise versus review effect, measured directly on the three 500-question reruns ---------------------------

def rerun_covariance(runs: Path) -> dict:
    keep, delta = {}, {}
    for i in range(3):
        pr = load_records(runs / f"repeated_e2e_runs/run{i}/predictions.jsonl")
        scores = score_answers(pr, load_records(runs / f"cross_run_paired_check/run{i}_retrieve.jsonl"))
        keep[i] = pr
        delta[i] = {q: scores[q]["f1"] if q in scores else 0.0 for q in pr}
    ids = sorted(keep[0])
    out = {}
    for j in range(3):
        for k in range(3):
            if j == k:
                continue
            noise = {q: float(keep[k][q]["f1"]) - float(keep[j][q]["f1"]) for q in ids}
            e2e = {q: delta[k][q] + noise[q] for q in ids}
            eff = paired_effects({"paired": delta[k], "end_to_end": e2e, "noise": noise}, datasets(keep[k], ids))
            d, z = np.array([delta[k][q] for q in ids]), np.array([noise[q] for q in ids])
            se = {key: (v["ci95"][1] - v["ci95"][0]) / (2 * 1.959964) for key, v in eff.items()}
            out[f"keep{j}_review{k}"] = {
                "paired": eff["paired"], "end_to_end": eff["end_to_end"],
                "covariance_review_noise": float(np.cov(d, z)[0, 1]),
                "correlation_review_noise": float(np.corrcoef(d, z)[0, 1]) if d.std() > 0 and z.std() > 0 else 0.0,
                "var_review": float(d.var(ddof=1)), "var_noise": float(z.var(ddof=1)),
                "variance_ratio_direct": float(np.var(d + z, ddof=1) / d.var(ddof=1)),
                "variance_ratio_independent": float((d.var(ddof=1) + z.var(ddof=1)) / d.var(ddof=1)),
                "se_ratio_squared_bootstrap": (se["end_to_end"] / se["paired"]) ** 2 if se["paired"] > 0 else None,
            }
    return out


# 8. Retrieve minus Reread by search depth under shared acceptance ------------------------------------------------

def depth_shared_acceptance(runs: Path) -> dict:
    out = {}
    for label, src in (("qwen_new_validation", runs / "action_validation"), ("search_r1", runs / "search_r1_independent")):
        cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
        rr, rt = load_records(src / "reread.jsonl"), load_records(src / "retrieve.jsonl")
        ids = sorted(q for q in input_groups(cp) if q in rr and q in rt)
        f1 = defaultdict(dict)
        for q in ids:
            golds, draft, prev = pr[q]["golden_answers"], cp[q]["answer"], float(pr[q]["f1"])
            ev_new = evidence_for(cp[q], [Passage(**{**p, "score": 0.0}) for p in rt[q]["passages"]])
            for arm, row in (("R", rr[q]), ("T", rt[q])):
                rules = {"deployed": row["proposal_matched"],
                         "permissive": row["proposal"].strip().lower() not in {"", "unknown"},
                         "expanded_guard": proposal_matched(row["proposal"], ev_new)}
                for rule, ok in rules.items():
                    ans = (row["proposal"] if ok else draft).strip()[:MAX_ANSWER_CHARS]
                    f1[f"{arm}_{rule}"][q] = float(token_f1(ans, golds)) - prev
        res = {}
        for name, test in (("0", lambda d: d == 0), ("1", lambda d: d == 1), ("2", lambda d: d == 2), ("3+", lambda d: d >= 3)):
            qs = [q for q in ids if test(cp[q]["usage"]["retrieval_calls"])]
            vecs = {rule: {q: f1[f"T_{rule}"][q] - f1[f"R_{rule}"][q] for q in qs} for rule in ("deployed", "permissive", "expanded_guard")}
            res[name] = {"n": len(qs), "t_minus_r": paired_effects(vecs, datasets(pr, qs))}
        out[label] = res
    return out


# 9. Forced-search breaks by whether the agent wanted a second search; thinking closure --------------------------

def forced_breakdown(runs: Path) -> dict:
    out = {}
    for name, (cp, pr, ids, arm_dir) in runtime_cohorts(runs).items():
        d0 = sorted(q for q in (ids or pr) if cp[q]["usage"]["retrieval_calls"] == 0)
        arms = {a: load_records(arm_dir / f"{a}.jsonl") for a in
                ("pre_forced_searchr1", "short_q_show", "thinking_q_hide", "thinking_q_show")}
        forced = arms["pre_forced_searchr1"]
        res = {}
        for stop, test in (("answered_after_one_search", lambda q: not forced[q]["forced"]),
                           ("asked_for_another_search", lambda q: forced[q]["forced"])):
            qs = [q for q in d0 if test(q)]
            correct = [q for q in qs if int(exact_match(pr[q]["answer"], pr[q]["golden_answers"]))]
            res[stop] = {"stops": len(qs), "initially_correct": len(correct),
                         "breaks": {a: sum(int(exact_match(rows[q]["answer"], pr[q]["golden_answers"])) == 0 for q in correct)
                                    for a, rows in arms.items()}}
        closure = {a: {"closed": sum(bool(arms[a][q]["closed"]) for q in d0), "stops": len(d0),
                       "unclosed_with_substantive_proposal": sum((not arms[a][q]["closed"]) and arms[a][q]["substantive"] for q in d0)}
                   for a in ("thinking_q_hide", "thinking_q_show")}
        out[name] = {"by_stop_type": res, "thinking_closure": closure}
    return out


# 10. Where 2,048-token thinking review helps on Confirmation Slice 1 ---------------------------------------------

def thinking_by_state(runs: Path) -> dict:
    from rag_env.scoring import normalize_answer
    rr_dir = runs / "reasoning_review_2048"
    cp = load_records(runs / "routing_study/confirmation/Qwen3-8B/checkpoints.jsonl")
    pr = load_records(runs / "routing_study/confirmation/Qwen3-8B/predictions.jsonl")
    sh, th = load_records(rr_dir / "short_question_only.jsonl"), load_records(rr_dir / "thinking_question_only.jsonl")
    groups = input_groups(cp)
    ids_all = sorted(sh)

    def gold_in(passages, q):
        golds = [normalize_answer(g) for g in pr[q]["golden_answers"] if normalize_answer(g)]
        text = " " + " ".join(normalize_answer(p["text"]) for p in passages) + " "
        return any(f" {g} " in text for g in golds)

    out = {"n": len(ids_all)}
    for g in ("zero_unmatched", "searched_unmatched", "searched_matched", "zero_matched"):
        ids = [q for q in ids_all if groups.get(q) == g]
        if not ids:
            continue
        d_th = {q: float(token_f1(th[q]["answer"], pr[q]["golden_answers"])) - float(pr[q]["f1"]) for q in ids}
        d_sh = {q: float(token_f1(sh[q]["answer"], pr[q]["golden_answers"])) - float(pr[q]["f1"]) for q in ids}
        em0 = {q: int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in ids}
        fixes = [q for q in ids if em0[q] == 0 and int(exact_match(th[q]["answer"], pr[q]["golden_answers"]))]
        breaks = [q for q in ids if em0[q] == 1 and not int(exact_match(th[q]["answer"], pr[q]["golden_answers"]))]
        contrib_th = {q: (d_th[q] if q in set(ids) else 0.0) for q in ids_all}
        out[g] = {
            "n": len(ids),
            "think_minus_keep": paired_effects({"x": d_th}, datasets(pr, ids))["x"],
            "short_minus_keep": paired_effects({"x": d_sh}, datasets(pr, ids))["x"],
            "think_fixes": len(fixes), "think_breaks": len(breaks),
            "fixes_with_gold_in_history": sum(gold_in(cp[q]["passages"], q) for q in fixes),
            "draft_wrong": sum(1 - em0[q] for q in ids),
            "wrong_with_gold_in_history": sum(gold_in(cp[q]["passages"], q) for q in ids if em0[q] == 0),
            "think_generated_tokens": sum(th[q]["generated_tokens"] for q in ids) / len(ids),
            "contribution_to_cohort": paired_effects({"x": {q: d_th[q] if groups.get(q) == g else 0.0 for q in ids_all}},
                                                     datasets(pr, ids_all))["x"],
        }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path, help="eval_runs/par_native_controls")
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027")
    parser.add_argument("output", type=Path)
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()
    parts = {
        "zero_search_profile": lambda: zero_search_profile(args.native, args.runs),
        "common_acceptance": lambda: common_acceptance(args.native, args.runs),
        "budget_hop_split": lambda: budget_hop_split(args.native, args.runs),
        "runtime_crossed": lambda: runtime_crossed(args.runs),
        "matched_cap_extensions": lambda: matched_cap_extensions(args.native, args.runs),
        "cross_run_fixes": lambda: cross_run_fixes(args.runs),
        "rerun_covariance": lambda: rerun_covariance(args.runs),
        "depth_shared_acceptance": lambda: depth_shared_acceptance(args.runs),
        "forced_breakdown": lambda: forced_breakdown(args.runs),
        "thinking_by_state": lambda: thinking_by_state(args.runs),
    }
    report = json.loads(args.output.read_text(encoding="utf-8")) if args.output.exists() else {}
    for name, fn in parts.items():
        if args.only is None or name in args.only:
            report[name] = fn()
            write_json(args.output, report)
            print(f"done {name}", flush=True)


if __name__ == "__main__":
    main()
