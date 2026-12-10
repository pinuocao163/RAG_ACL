"""CPU replays of archived caches requested in the third ACL 2027 review round.

1. Runtime zero-search direct re-answer baseline (Hide, short: same top-3 Q passages, draft hidden, 32-token cap)
   across BOTH Confirmation (2,000; 558 stops) and New validation (2,700; 796 stops), under deployed, shared lexical,
   and no-guard acceptance rules, with fix rate on wrong drafts, break rate on correct drafts, paired contrasts vs.
   Forced search and Show-short/Show-thinking, and per-stop vs. per-question generated tokens. Also reports the
   archived parametric-fallback RAG arms (pre_rag_parametric_{short,think}) on Confirmation.
2. Pre-guard raw proposal EM/F1 for the equal-length history replacement controls (1,580 initially wrong deep-history
   Llama states: Empty, Unrelated, Real histories; Llama and Qwen reviewers).
3. Per-depth x hop diagnostic decomposition: draft error rate, selection share, conditional fix rate (on wrong drafts),
   conditional break rate (on correct drafts), and per-seat net macro-F1 gain under deployed and permissive rules.
4. Search-R1 training-overlap summary and qualitative single-hop vs. multi-hop zero-search examples on New validation.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_revision_round2 import hop, pooled_diff_ci, runtime_cohorts
from analyze_par_routing import write_json
from par_budget_study import evidence_for, load_records, proposal_matched
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_action_validation import allocations, input_groups
from run_par_native_study import MAX_ANSWER_CHARS


def fmt_pt(eff: dict) -> str:
    return f"{100 * eff['estimate']:+.2f} [{100 * eff['ci95'][0]:+.2f}, {100 * eff['ci95'][1]:+.2f}]"


def analyze_hide_short_runtime(runs: Path) -> dict:
    """Extend Table 3b / Table A4b with Hide-short (direct RAG re-answer) + parametric-fallback check."""
    out = {}
    p1 = load_records(runs / "depth0_followup_2x2/rankings_p1_p2.jsonl")

    for name, (cp, pr, ids, arm_dir) in runtime_cohorts(runs).items():
        ids = sorted(ids or pr)
        d0 = sorted(q for q in ids if cp[q]["usage"]["retrieval_calls"] == 0)
        d0_set = set(d0)
        init_em = {q: int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in d0}
        n_wrong = sum(1 - init_em[q] for q in d0)
        n_correct = sum(init_em[q] for q in d0)

        arm_names = ["pre_forced_searchr1", "short_q_hide", "short_q_show", "thinking_q_hide", "thinking_q_show"]
        if (arm_dir / "pre_rag_parametric_short.jsonl").is_file():
            arm_names.extend(["pre_rag_parametric_short", "pre_rag_parametric_think"])
        arms = {a: load_records(arm_dir / f"{a}.jsonl") for a in arm_names}

        def final_ans(arm: str, rule: str, q: str) -> str:
            draft = cp[q]["answer"]
            row = arms[arm][q]
            if arm == "pre_forced_searchr1":
                if rule == "lexical_all":
                    ev = evidence_for(cp[q], [Passage(**{**p, "score": 0.0}) for p in p1[q]["p1"]]) if q in p1 else None
                    ok = row.get("grounded") if ev is None else proposal_matched(row["answer"], ev)
                    return row["answer"] if ok else draft
                return row["answer"]
            if arm.startswith("pre_rag_parametric_"):
                prop = row["proposal"].strip()[:MAX_ANSWER_CHARS]
                if rule == "lexical_all":
                    return prop if row.get("proposal_matched") else draft
                if rule == "no_guard":
                    return prop if prop.lower() not in {"", "unknown"} else draft
                # deployed: parametric RAG returns its direct answer without guard
                return row["answer"]
            if rule == "no_guard":
                if "answer_permissive_fallback" in row:
                    return row["answer_permissive_fallback"]
                prop = row["proposal"].strip()[:MAX_ANSWER_CHARS]
                return prop if prop.lower() not in {"", "unknown"} else draft
            return row["answer"]

        rules_out = {}
        for rule in ("deployed", "no_guard", "lexical_all"):
            deltas, brk, fix = {}, {}, {}
            for arm in arm_names:
                d, b, f = {}, {}, {}
                for q in ids:
                    if q in d0_set:
                        ans = final_ans(arm, rule, q)
                        golds = pr[q]["golden_answers"]
                        d[q] = float(token_f1(ans, golds)) - float(pr[q]["f1"])
                        e1, e0 = int(exact_match(ans, golds)), init_em[q]
                        b[q], f[q] = int(e0 == 1 and e1 == 0), int(e0 == 0 and e1 == 1)
                    else:
                        d[q], b[q], f[q] = 0.0, 0, 0
                deltas[arm], brk[arm], fix[arm] = d, b, f

            vecs = dict(deltas)
            for arm in arm_names:
                if arm != "pre_forced_searchr1":
                    vecs[f"{arm}_minus_forced"] = {q: deltas[arm][q] - deltas["pre_forced_searchr1"][q] for q in ids}
            vecs["short_show_minus_short_hide"] = {q: deltas["short_q_show"][q] - deltas["short_q_hide"][q] for q in ids}
            vecs["think_show_minus_short_hide"] = {q: deltas["thinking_q_show"][q] - deltas["short_q_hide"][q] for q in ids}
            vecs["think_hide_minus_short_hide"] = {q: deltas["thinking_q_hide"][q] - deltas["short_q_hide"][q] for q in ids}
            eff = paired_effects(vecs, datasets(pr, ids))

            fb_stats = {}
            for arm in arm_names:
                fx = sum(fix[arm].values())
                bk = sum(brk[arm].values())
                fb_stats[arm] = {
                    "fix": fx,
                    "break": bk,
                    "brk_per_1k": 1000.0 * bk / len(ids),
                    "fix_rate_on_wrong": fx / n_wrong if n_wrong else 0.0,
                    "break_rate_on_correct": bk / n_correct if n_correct else 0.0,
                }

            brk_diffs = {
                arm: pooled_diff_ci(brk["pre_forced_searchr1"], brk[arm], pr, ids)
                for arm in arm_names if arm != "pre_forced_searchr1"
            }
            brk_diffs["short_hide_minus_short_show"] = pooled_diff_ci(brk["short_q_hide"], brk["short_q_show"], pr, ids)
            rules_out[rule] = {"effects": eff, "fix_break": fb_stats, "break_diffs": brk_diffs}

        # Costs (full cohort + per stop)
        n = len(ids)
        base = {k: sum(cp[q]["usage"][k] for q in ids) for k in ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")}
        costs = {"keep": {k: v / n for k, v in base.items()}}
        for arm in arm_names:
            rows = arms[arm]
            extra = {
                "llm_calls": sum(rows[q].get("llm_calls", 1) for q in d0),
                "retrieval_calls": len(d0),
                "prompt_tokens": sum(rows[q]["prompt_tokens"] for q in d0),
                "generated_tokens": sum(rows[q]["generated_tokens"] for q in d0),
            }
            costs[arm] = {k: (base[k] + extra[k]) / n for k in base}
            costs[arm]["per_stop_generated"] = extra["generated_tokens"] / len(d0)
            costs[arm]["per_stop_prompt"] = extra["prompt_tokens"] / len(d0)

        out[name] = {
            "n": n,
            "zero_search_stops": len(d0),
            "init_wrong": n_wrong,
            "init_correct": n_correct,
            "rules": rules_out,
            "costs": costs,
        }
    return out


def analyze_history_preguard(runs: Path) -> dict:
    """Report pre-guard raw proposal EM & F1 on the 1,580 initially wrong deep-history Llama states."""
    rev_path = runs / "revision_controls/analysis.json"
    rev = json.loads(rev_path.read_text()) if rev_path.is_file() else {}

    # Load Llama checkpoints & predictions from Original (native)
    native = runs.parent / "par_native_controls/Llama-3.1-8B-Instruct"
    cp = load_records(native / "checkpoints.jsonl")
    pr = load_records(native / "predictions.jsonl")

    # Load all three conditions (Empty, Unrelated/Donor, Real) if present
    donor_dir = runs / "unselected_equal_length_history"
    out = {}
    for reviewer, fname in (("llama", "reviewer_llama.jsonl"), ("qwen", "reviewer_qwen.jsonl")):
        p = donor_dir / fname
        if not p.is_file():
            continue
        rows = load_records(p)
        # Inspect structure of donor records
        sample = next(iter(rows.values()))
        # Also pull from revision_controls if structured differently
        out[reviewer] = {"file": str(p.name), "n": len(rows), "sample_keys": sorted(sample.keys())}
        # Group by condition if multiple conditions or compute directly for donor/real/empty
        if "donor_proposal" in sample or "proposal" in sample:
            # Check what fields exist
            ids = sorted(q for q in rows if q in pr)
            strata = datasets(pr, ids)
            if "proposal" in sample:
                # single condition (donor)
                raw_em = sum(int(exact_match(rows[q]["proposal"].strip()[:MAX_ANSWER_CHARS], pr[q]["golden_answers"])) for q in ids)
                acc_em = sum(int(exact_match(rows[q]["answer"], pr[q]["golden_answers"])) for q in ids)
                raw_f1 = fmean(fmean(float(token_f1(rows[q]["proposal"].strip()[:MAX_ANSWER_CHARS], pr[q]["golden_answers"])) for q in qs) for qs in strata.values())
                non_unk = sum(rows[q]["proposal"].strip().lower() not in {"", "unknown"} for q in ids)
                out[reviewer]["donor_direct"] = {
                    "n": len(ids), "non_unknown": non_unk, "raw_em_fixes": raw_em,
                    "acc_em_fixes": acc_em, "raw_proposal_macro_f1": raw_f1,
                }
    # Extract the exact summary table from revision_controls/analysis.json too
    if "equal_length_history" in rev:
        out["from_revision_controls"] = rev["equal_length_history"]
    elif "unselected_equal_length_history" in rev:
        out["from_revision_controls"] = rev["unselected_equal_length_history"]
    else:
        out["revision_controls_top_keys"] = sorted(rev.keys())
    return out


def analyze_depth_hop_diagnostics(native: Path, runs: Path) -> dict:
    """Per-depth x hop draft error rate, seat share, conditional fix/break rates, and per-seat gain."""
    cohorts = {
        "qwen_original": (
            native / "Qwen3-8B/checkpoints.jsonl",
            native / "Qwen3-8B/predictions.jsonl",
            runs / "evidence_ablation/Qwen3-8B/no_probe.jsonl",
            runs / "query_only/Qwen3-8B/question_only.jsonl",
            True,
        ),
        "qwen_new_val": (
            runs / "action_validation/checkpoints.jsonl",
            runs / "action_validation/predictions.jsonl",
            runs / "action_validation/reread.jsonl",
            runs / "action_validation/retrieve.jsonl",
            False,
        ),
        "llama_original": (
            native / "Llama-3.1-8B-Instruct/checkpoints.jsonl",
            native / "Llama-3.1-8B-Instruct/predictions.jsonl",
            runs / "evidence_ablation/Llama-3.1-8B-Instruct/no_probe.jsonl",
            runs / "query_only/Llama-3.1-8B-Instruct/question_only.jsonl",
            True,
        ),
        "search_r1": (
            runs / "search_r1_independent/checkpoints.jsonl",
            runs / "search_r1_independent/predictions.jsonl",
            runs / "search_r1_independent/reread.jsonl",
            runs / "search_r1_independent/retrieve.jsonl",
            True,
        ),
    }

    out = {}
    for cname, (cp_p, pr_p, rr_p, rt_p, all_elig_cached) in cohorts.items():
        cp, pr, rr, rt = (load_records(p) for p in (cp_p, pr_p, rr_p, rt_p))
        groups = input_groups(cp)
        seats_10 = set(allocations(cp, pr, all_eligible=True)["lexical"])
        n_total = len(cp)

        def dbucket(q: str) -> str:
            d = cp[q]["usage"]["retrieval_calls"]
            return "d0" if d == 0 else ("d1" if d == 1 else "d2+")

        rows_out = {}
        for h_filter in ("all", "single", "multi"):
            for db in ("d0", "d1", "d2+"):
                all_ids = [
                    q for q in cp
                    if dbucket(q) == db and (h_filter == "all" or hop(pr[q]["dataset"]) == h_filter)
                ]
                if not all_ids:
                    continue
                n_all = len(all_ids)
                err_all = sum(1 - int(exact_match(cp[q]["answer"], pr[q]["golden_answers"])) for q in all_ids) / n_all
                sel_ids = [q for q in all_ids if q in seats_10]
                # Unmatched eligible with both arms cached
                unm_ids = [
                    q for q in all_ids
                    if q in groups and groups[q].endswith("_unmatched") and q in rr and q in rt
                ]
                stats = {
                    "n_total": n_all,
                    "share_of_cohort": n_all / n_total,
                    "draft_error_rate": err_all,
                    "seats_10pct": len(sel_ids),
                    "seat_share": len(sel_ids) / len(seats_10) if seats_10 else 0.0,
                    "n_unmatched_cached": len(unm_ids),
                }
                if unm_ids:
                    for rule in ("deployed", "permissive"):
                        wrong_u = [q for q in unm_ids if not exact_match(cp[q]["answer"], pr[q]["golden_answers"])]
                        corr_u = [q for q in unm_ids if exact_match(cp[q]["answer"], pr[q]["golden_answers"])]
                        for arm_name, amap in (("reread", rr), ("retrieve", rt)):
                            fx = bk = 0
                            df1_list = []
                            for q in unm_ids:
                                row = amap[q]
                                prop = row["proposal"].strip()[:MAX_ANSWER_CHARS]
                                ok = row["proposal_matched"] if rule == "deployed" else (prop.lower() not in {"", "unknown"})
                                ans = prop if ok else cp[q]["answer"]
                                e0 = int(exact_match(cp[q]["answer"], pr[q]["golden_answers"]))
                                e1 = int(exact_match(ans, pr[q]["golden_answers"]))
                                fx += int(e0 == 0 and e1 == 1)
                                bk += int(e0 == 1 and e1 == 0)
                                df1_list.append(float(token_f1(ans, pr[q]["golden_answers"])) - float(pr[q]["f1"]))
                            stats[f"{arm_name}_{rule}"] = {
                                "fix": fx,
                                "break": bk,
                                "fix_rate_on_wrong": fx / len(wrong_u) if wrong_u else 0.0,
                                "break_rate_on_correct": bk / len(corr_u) if corr_u else 0.0,
                                "mean_df1_per_review": fmean(df1_list),
                            }
                rows_out[f"{h_filter}_{db}"] = stats
        out[cname] = {"n_total": n_total, "seats_total": len(seats_10), "cells": rows_out}
    return out


def analyze_overlap_and_examples(runs: Path) -> dict:
    """Extract exact Search-R1 training overlap counts + clean qualitative single-hop vs multi-hop depth-0 examples."""
    out = {}
    s1_path = runs / "search_r1_independent/analysis.json"
    if s1_path.is_file():
        s1 = json.loads(s1_path.read_text())
        rob = s1.get("robustness", {})
        out["search_r1_overlap"] = {
            "training_overlap": rob.get("training_overlap"),
            "without_training_matches": rob.get("without_training_matches"),
            "without_training_benchmarks": rob.get("without_training_benchmarks"),
            "without_training_benchmarks_and_matches": rob.get("without_training_benchmarks_and_matches"),
        }

    # Qualitative examples on New validation Qwen3-8B depth-0 stops
    src = runs / "action_validation"
    cp = load_records(src / "checkpoints.jsonl")
    pr = load_records(src / "predictions.jsonl")
    rt = load_records(src / "retrieve.jsonl")
    sh_fixes, mh_fails = [], []
    for q in sorted(rt):
        if cp[q]["usage"]["retrieval_calls"] != 0:
            continue
        ds = pr[q]["dataset"]
        e0 = int(exact_match(cp[q]["answer"], pr[q]["golden_answers"]))
        e1 = int(exact_match(rt[q]["answer"], pr[q]["golden_answers"]))
        if e0 == 0 and e1 == 1 and hop(ds) == "single" and len(pr[q]["question"]) < 95:
            sh_fixes.append({
                "qid": q, "dataset": ds, "question": pr[q]["question"],
                "draft": cp[q]["answer"], "retrieved_answer": rt[q]["answer"],
                "gold": pr[q]["golden_answers"][:3],
                "top_title": rt[q]["passages"][0]["title"] if rt[q].get("passages") else "",
            })
        if e0 == 0 and e1 == 0 and hop(ds) == "multi" and len(pr[q]["question"]) < 105 and rt[q]["proposal"].strip().upper() == "UNKNOWN":
            mh_fails.append({
                "qid": q, "dataset": ds, "question": pr[q]["question"],
                "draft": cp[q]["answer"], "proposal": rt[q]["proposal"],
                "gold": pr[q]["golden_answers"][:3],
                "top_titles": [p["title"] for p in rt[q].get("passages", [])[:3]],
            })
    out["qualitative_examples"] = {
        "single_hop_d0_fixes_sample": sh_fixes[:5],
        "multi_hop_d0_fails_sample": mh_fails[:5],
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native", type=Path, default=Path("eval_runs/par_native_controls"))
    parser.add_argument("--runs", type=Path, default=Path("eval_runs/par_acl2027"))
    parser.add_argument("--output", type=Path, default=Path("eval_runs/par_acl2027/revision_round3/analysis.json"))
    args = parser.parse_args()

    report = {
        "runtime_hide_short": analyze_hide_short_runtime(args.runs),
        "history_preguard": analyze_history_preguard(args.runs),
        "depth_hop_diagnostics": analyze_depth_hop_diagnostics(args.native, args.runs),
        "overlap_and_examples": analyze_overlap_and_examples(args.runs),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)

    print("=== 1. RUNTIME ZERO-SEARCH ARMS INCLUDING HIDE-SHORT ===")
    for cname, data in report["runtime_hide_short"].items():
        print(f"\n[{cname}: N={data['n']}, d0={data['zero_search_stops']} (wrong={data['init_wrong']}, corr={data['init_correct']})]")
        for rule in ("deployed", "lexical_all", "no_guard"):
            print(f"  -- Rule: {rule} --")
            r = data["rules"][rule]
            for arm, fb in r["fix_break"].items():
                eff = r["effects"][arm]
                c = data["costs"][arm]
                print(
                    f"    {arm:26s} dF1={fmt_pt(eff):24s} F/B={fb['fix']:3d}/{fb['break']:2d} "
                    f"brk/1k={fb['brk_per_1k']:4.1f} fixW={100*fb['fix_rate_on_wrong']:4.1f}% "
                    f"brkC={100*fb['break_rate_on_correct']:4.1f}% tok/stop={c['per_stop_generated']:5.1f} tok/q={c['generated_tokens']:5.1f}"
                )
            for ck in ("short_q_hide_minus_forced", "short_show_minus_short_hide", "think_show_minus_short_hide"):
                if ck in r["effects"]:
                    print(f"    contrast {ck:30s}: {fmt_pt(r['effects'][ck])}")
            bd = r["break_diffs"].get("short_q_hide")
            if bd:
                print(f"    brk_diff forced - short_hide  : {bd['per_1k']:+.1f} [{bd['ci95_per_1k'][0]:+.1f}, {bd['ci95_per_1k'][1]:+.1f}] /1k")
            bd2 = r["break_diffs"].get("short_hide_minus_short_show")
            if bd2:
                print(f"    brk_diff short_hide - show    : {bd2['per_1k']:+.1f} [{bd2['ci95_per_1k'][0]:+.1f}, {bd2['ci95_per_1k'][1]:+.1f}] /1k")

    print("\n=== 2. HISTORY PRE-GUARD PROPOSALS ===")
    print(json.dumps(report["history_preguard"], indent=2)[:2500])

    print("\n=== 3. PER-DEPTH x HOP DIAGNOSTICS (New val Qwen3-8B) ===")
    for cell, st in report["depth_hop_diagnostics"]["qwen_new_val"]["cells"].items():
        if not cell.startswith("all_") and not cell.endswith("_d0"):
            pass
        rt_d = st.get("retrieve_deployed", {})
        rt_p = st.get("retrieve_permissive", {})
        print(
            f"  {cell:10s} n={st['n_total']:4d} ({100*st['share_of_cohort']:4.1f}%) err={100*st['draft_error_rate']:4.1f}% "
            f"seats={st['seats_10pct']:3d} ({100*st['seat_share']:4.1f}%) | unm={st['n_unmatched_cached']:3d} "
            f"dep: fixW={100*rt_d.get('fix_rate_on_wrong',0):4.1f}% brkC={100*rt_d.get('break_rate_on_correct',0):4.1f}% gain/rev={100*rt_d.get('mean_df1_per_review',0):+5.2f} | "
            f"perm: gain/rev={100*rt_p.get('mean_df1_per_review',0):+5.2f}"
        )

    print("\n=== 4. QUALITATIVE EXAMPLES ===")
    for k, v in report["overlap_and_examples"]["qualitative_examples"].items():
        print(f"  {k}:")
        for ex in v[:2]:
            print("   ", ex)


if __name__ == "__main__":
    main()
