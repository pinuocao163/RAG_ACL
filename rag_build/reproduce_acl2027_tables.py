"""Recompute the main tables of the ACL 2027 submission on CPU from archived per-question outputs.

    CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 python -B reproduce_acl2027_tables.py eval_runs/par_acl2027 eval_runs/par_native_controls {table2,table3a,table3b,table4,tableA2b,tableA4b,tableA8,tableA9,all}

Each subcommand prints the recomputed cells next to the values printed in the paper and exits non-zero on a mismatch
larger than 0.005 macro-F1 points.  No model or GPU is used.
"""

from __future__ import annotations

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import fmean

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_revision_controls import datasets
from par_budget_study import load_records
from run_par_action_validation import allocations, input_groups

TOLERANCE = 0.005  # macro-F1 points


def check(rows: list[tuple[str, float, float]]) -> int:
    bad = 0
    for name, got, paper in rows:
        ok = abs(got - paper) <= TOLERANCE + 1e-9
        bad += not ok
        print(f"  {'OK  ' if ok else 'DIFF'} {name:58s} recomputed {got:+.2f}  paper {paper:+.2f}")
    return bad


def pts(effect: dict) -> float:
    return round(100 * effect["estimate"], 2)


def table2(runs: Path, native: Path) -> int:
    """Table 2, New-validation rows: 10% budgeted and conditional Keep/Reread/Retrieve contrasts."""
    src = runs / "action_validation"
    cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
    s_rr = score_answers(pr, load_records(src / "reread.jsonl"))
    s_rt = score_answers(pr, load_records(src / "retrieve.jsonl"))
    seats, groups, ids = set(allocations(cp, pr)["lexical"]), input_groups(cp), sorted(pr)
    rows = []
    for label, keep, paper in (("all", lambda q: True, (0.01, 0.40, 0.39)),
                               ("zero-search", lambda q: cp[q]["usage"]["retrieval_calls"] == 0, (0.00, 0.37, 0.37)),
                               ("searched", lambda q: cp[q]["usage"]["retrieval_calls"] > 0, (0.01, 0.03, 0.02))):
        chosen = {q for q in seats if keep(q)}
        eff = paired_effects({
            "R-K": {q: s_rr[q]["f1"] if q in chosen else 0.0 for q in ids},
            "T-K": {q: s_rt[q]["f1"] if q in chosen else 0.0 for q in ids},
            "T-R": {q: s_rt[q]["f1"] - s_rr[q]["f1"] if q in chosen else 0.0 for q in ids},
        }, datasets(pr, ids))
        rows += [(f"(a) {label} seats {k}", pts(eff[k]), v) for k, v in zip(("R-K", "T-K", "T-R"), paper)]
    for group, paper in (("searched_unmatched", (0.58, 1.45, 0.87)), ("zero_unmatched", (0.00, 4.85, 4.85))):
        sub = sorted(q for q, g in groups.items() if g == group)
        eff = paired_effects({"R-K": {q: s_rr[q]["f1"] for q in sub}, "T-K": {q: s_rt[q]["f1"] for q in sub},
                              "T-R": {q: s_rt[q]["f1"] - s_rr[q]["f1"] for q in sub}}, datasets(pr, sub))
        rows += [(f"(b) {group} (n={len(sub)}) {k}", pts(eff[k]), v) for k, v in zip(("R-K", "T-K", "T-R"), paper)]
    print("Table 2 (New validation, 2,700 questions)")
    return check(rows)


def table3a(runs: Path, native: Path) -> int:
    """Table 3a: same-query and bridge-query 2x2 interventions under permissive acceptance."""
    import run_par_depth0_bridge_2x2 as bridge
    report = bridge.analyze(runs, runs / "depth0_bridge_2x2")["cohorts"]
    paper = {"confirmation_558": ((1.73, -0.05, 1.78), (2.22, 0.35, 1.88)),
             "new_qwen_796": ((2.36, -0.42, 2.77), (2.16, -0.07, 2.23))}
    rows = []
    for cohort, (same, br) in paper.items():
        ct = report[cohort]["modes"]["permissive"]["contrasts"]
        for name, keys, values in (("P2", ("tr_same_empty_a0", "tr_same_p1_a1", "interaction_same"), same),
                                   ("P2b", ("tr_bridge_empty_a0", "tr_bridge_p1_a1", "interaction_bridge"), br)):
            rows += [(f"{cohort} {name} {k}", pts(ct[k]), v) for k, v in zip(keys, values)]
    print("Table 3a (permissive acceptance)")
    return check(rows)


def table3b(runs: Path, native: Path) -> int:
    """Table 3b: runtime rules (including Hide, short) on all Confirmation (2,000) and locked New-validation (2,700) questions."""
    from analyze_par_revision_round3 import analyze_hide_short_runtime
    report = analyze_hide_short_runtime(runs)
    conf = report["confirmation_2000"]["rules"]["deployed"]["effects"]
    newval = report["new_validation_2700"]["rules"]["deployed"]["effects"]
    paper = {
        "pre_forced_searchr1": (2.17, 2.59),
        "short_q_hide": (1.46, 1.51),
        "short_q_show": (1.46, 1.56),
        "thinking_q_hide": (2.34, 2.30),
        "thinking_q_show": (2.13, 2.12),
    }
    rows = []
    for key, (c, n) in paper.items():
        rows += [(f"Confirmation {key}", pts(conf[key]), c),
                 (f"New val. {key}", pts(newval[key]), n)]
    print("Table 3b (macro-F1 vs. Keep over the full cohorts)")
    return check(rows)


def table4(runs: Path, native: Path) -> int:
    """Table 4: matched-cap routing on New-validation Qwen3-8B and Trained-validation Search-R1."""
    from analyze_par_reviewer_diagnostics import analyze_matched_cap_learned_routers
    report = analyze_matched_cap_learned_routers(native, runs)
    paper = {"new_qwen": {"pre_lex": 0.31, "zero_first": 0.34, "history": 0.34, "pre15_ridge": 0.26, "capped_postlex": 0.30},
             "ppo_search_r1": {"pre_lex": 0.07, "zero_first": 0.02, "history": 0.08, "pre15_ridge": 0.12, "capped_postlex": 0.17}}
    rows = [(f"{cohort} {pol}", pts(report[cohort]["policies"][pol]["minus_keep"]), v)
            for cohort, pols in paper.items() for pol, v in pols.items()]
    print("Table 4 (macro-F1 vs. Keep under matched caps)")
    return check(rows)


def tableA2b(runs: Path, native: Path) -> int:
    """Table A2b: Equal-3 unseen-passage control (conditional slices + exact 270-seat budgeted Table 2a check)."""
    src = runs / "action_validation"
    cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
    rr, rt = load_records(src / "reread.jsonl"), load_records(src / "retrieve.jsonl")
    eq_rev = load_records(runs / "equal_unseen_newval/equal3_reviews.jsonl")
    eq_all = dict(rt)
    eq_all.update(eq_rev)
    s_rr, s_rt, s_eq = score_answers(pr, rr), score_answers(pr, rt), score_answers(pr, eq_all)

    # Exact 270-seat budgeted check
    seats, ids = set(allocations(cp, pr)["lexical"]), sorted(pr)
    ds_all = datasets(pr, ids)
    rows = []
    for label, keep, paper in (
        ("270-seat all", lambda q: True, (0.40, 0.39, 0.00)),
        ("270-seat zero-search", lambda q: cp[q]["usage"]["retrieval_calls"] == 0, (0.37, 0.37, 0.00)),
        ("270-seat searched", lambda q: cp[q]["usage"]["retrieval_calls"] > 0, (0.03, 0.02, 0.00)),
    ):
        chosen = {q for q in seats if keep(q)}
        eff = paired_effects({
            "Eq3 T-K": {q: s_eq[q]["f1"] if q in chosen else 0.0 for q in ids},
            "Eq3 T-R": {q: s_eq[q]["f1"] - s_rr[q]["f1"] if q in chosen else 0.0 for q in ids},
            "Eq3-Std": {q: s_eq[q]["f1"] - s_rt[q]["f1"] if q in chosen else 0.0 for q in ids},
        }, ds_all)
        rows += [(f"{label} {k}", pts(eff[k]), v) for k, v in zip(("Eq3 T-K", "Eq3 T-R", "Eq3-Std"), paper)]

    # Conditional slices of Table A2b (lexical guard)
    from analyze_par_revision_round2 import hop
    groups = input_groups(cp)
    srch = sorted(q for q, g in groups.items() if g == "searched_unmatched")
    slices = {
        "All d>=1": (srch, 0.58, -0.30),
        "d=1": ([q for q in srch if cp[q]["usage"]["retrieval_calls"] == 1], -0.41, -0.85),
        "d=2": ([q for q in srch if cp[q]["usage"]["retrieval_calls"] == 2], 0.00, 0.00),
        "d>=3": ([q for q in srch if cp[q]["usage"]["retrieval_calls"] >= 3], 2.28, 0.00),
        "Single-hop d>=1": ([q for q in srch if hop(pr[q]["dataset"]) == "single"], 0.29, -0.59),
        "Multi-hop d>=1": ([q for q in srch if hop(pr[q]["dataset"]) == "multi"], 0.87, 0.00),
    }
    for name, (sub, p_tr, p_diff) in slices.items():
        eff = paired_effects({
            "Eq3 T-R": {q: s_eq[q]["f1"] - s_rr[q]["f1"] for q in sub},
            "Eq3-Std": {q: s_eq[q]["f1"] - s_rt[q]["f1"] for q in sub},
        }, datasets(pr, sub))
        rows += [(f"A2b {name} Eq3 T-R", pts(eff["Eq3 T-R"]), p_tr),
                 (f"A2b {name} Eq3-Std", pts(eff["Eq3-Std"]), p_diff)]

    # Qwen3-8B history-conditioned query rewriting (RW) on same 317 searched stops + exact 270 seats
    import json as _json
    rw_rev = {}
    with (runs / "query_rewrite_control/reviews.jsonl").open(encoding="utf-8") as fh:
        for line in fh:
            rec = _json.loads(line)
            if rec.get("cohort") == "new_qwen" or rec.get("qid", "").startswith("new_qwen"):
                q = rec["qid"].split("::")[-1]
                rec["qid"] = q
                rw_rev[q] = rec
    rw_all = dict(rt)
    rw_all.update(rw_rev)
    s_rw = score_answers(pr, rw_all)
    eff_rw270 = paired_effects({
        "RW T-K": {q: s_rw[q]["f1"] if q in seats else 0.0 for q in ids},
        "RW-Q": {q: s_rw[q]["f1"] - s_rt[q]["f1"] if q in seats else 0.0 for q in ids},
    }, ds_all)
    eff_rw317 = paired_effects({
        "RW T-R": {q: s_rw[q]["f1"] - s_rr[q]["f1"] for q in srch},
        "RW-Q": {q: s_rw[q]["f1"] - s_rt[q]["f1"] for q in srch},
    }, datasets(pr, srch))
    rows += [
        ("270-seat all RW T-K", pts(eff_rw270["RW T-K"]), 0.35),
        ("270-seat all RW-Q", pts(eff_rw270["RW-Q"]), -0.04),
        ("317 searched RW T-R", pts(eff_rw317["RW T-R"]), 1.56),
        ("317 searched RW-Q", pts(eff_rw317["RW-Q"]), 0.68),
    ]
    print("Table A2b (Equal-3 unseen-passage + Qwen3-8B RW control + 270-seat budgeted check)")
    return check(rows)


def tableA4b(runs: Path, native: Path) -> int:
    """Table A4b: Prompt-level always-search E2E baseline and Qwen3-14B runtime Show vs. Hide."""
    src = runs / "action_validation"
    cp, pr = load_records(src / "checkpoints.jsonl"), load_records(src / "predictions.jsonl")
    asp = load_records(runs / "always_search_prompt/predictions.jsonl")
    ids = sorted(pr)
    ds = datasets(pr, ids)
    d0 = {q for q in ids if cp[q]["usage"]["retrieval_calls"] == 0}
    eff = paired_effects({
        "all": {q: asp[q]["f1"] - pr[q]["f1"] for q in ids},
        "zero": {q: (asp[q]["f1"] - pr[q]["f1"]) if q in d0 else 0.0 for q in ids},
        "searched": {q: (asp[q]["f1"] - pr[q]["f1"]) if q not in d0 else 0.0 for q in ids},
    }, ds)
    rows = [
        ("New val. prompt always-search E2E (all)", pts(eff["all"]), 2.01),
        ("New val. prompt always-search (orig. d=0)", pts(eff["zero"]), 1.59),
        ("New val. prompt always-search (orig. d>=1)", pts(eff["searched"]), 0.42),
    ]
    # Qwen3-14B zero-search runtime replication (500 Confirmation questions, 97 stops)
    q14 = runs / "scale_generalization_14b/Qwen3-14B"
    cp14, pr14 = load_records(q14 / "checkpoints.jsonl"), load_records(q14 / "predictions.jsonl")
    s14 = score_answers(pr14, load_records(q14 / "q_show.jsonl"))
    h14 = score_answers(pr14, load_records(q14 / "q_hide.jsonl"))
    d0_14 = {q for q, r in cp14.items() if r["usage"]["retrieval_calls"] == 0}
    ids14 = sorted(pr14)
    eff14 = paired_effects({
        "show": {q: s14[q]["f1"] if q in d0_14 else 0.0 for q in ids14},
        "hide": {q: h14[q]["f1"] if q in d0_14 else 0.0 for q in ids14},
        "diff": {q: (s14[q]["f1"] - h14[q]["f1"]) if q in d0_14 else 0.0 for q in ids14},
    }, datasets(pr14, ids14))
    rows += [
        ("Qwen3-14B Show, short vs. Keep (500 Qs)", pts(eff14["show"]), 0.63),
        ("Qwen3-14B Hide, short vs. Keep (500 Qs)", pts(eff14["hide"]), -0.28),
        ("Qwen3-14B Show - Hide (short, 500 Qs)", pts(eff14["diff"]), 0.91),
    ]
    print("Table A4b / Appendix D (Prompt always-search E2E + Qwen3-14B runtime check)")
    return check(rows)


def _macro_f1(pr: dict, qids: list[str]) -> float:
    by_ds: dict[str, list[float]] = defaultdict(list)
    for q in qids:
        by_ds[pr[q]["dataset"]].append(float(pr[q]["f1"]))
    return round(100 * fmean(fmean(v) for v in by_ds.values()), 2)


def tableA8(runs: Path, native: Path) -> int:
    """Table A8: Three-run independent Original vs. Always-search + paired PAR replication on 500 locked New-val Qs."""
    mr = runs / "multirun_newval500"
    qids = sorted(load_records(mr / "orig_run1/predictions.jsonl"))
    qset = set(qids)
    av, asp, d0nv = runs / "action_validation", runs / "always_search_prompt", runs / "depth0_runtime_newval"
    orig_data = {
        "run0": (
            {q: r for q, r in load_records(av / "checkpoints.jsonl").items() if q in qset},
            {q: r for q, r in load_records(av / "predictions.jsonl").items() if q in qset},
            {q: r for q, r in load_records(av / "retrieve.jsonl").items() if q in qset},
            {q: r for q, r in load_records(d0nv / "short_q_show.jsonl").items() if q in qset},
            {q: r for q, r in load_records(d0nv / "short_q_hide.jsonl").items() if q in qset},
        ),
    }
    always_data = {"run0": {q: r for q, r in load_records(asp / "predictions.jsonl").items() if q in qset}}
    for idx in (1, 2):
        od, ad = mr / f"orig_run{idx}", mr / f"always_run{idx}"
        orig_data[f"run{idx}"] = (
            load_records(od / "checkpoints.jsonl"),
            load_records(od / "predictions.jsonl"),
            load_records(od / "retrieve_q_show.jsonl"),
            load_records(od / "retrieve_q_show.jsonl"),
            load_records(od / "retrieve_q_hide.jsonl"),
        )
        always_data[f"run{idx}"] = load_records(ad / "predictions.jsonl")

    ds = datasets(orig_data["run0"][1], qids)
    paper = {
        "run0": (42.64, 0.71, 2.21, 1.72, 46.68, 4.04),
        "run1": (43.12, 0.62, 2.20, 1.51, 46.45, 3.33),
        "run2": (43.31, 0.71, 2.41, 1.84, 47.28, 3.97),
    }
    rows = []
    for rk, (p_bf1, p_tk, p_sh, p_hi, p_af1, p_diff) in paper.items():
        cp, pr, rt_s, d0_s, d0_h = orig_data[rk]
        apr = always_data[rk]
        seats = set(allocations(cp, pr)["lexical"])
        d0 = {q for q in qids if cp[q]["usage"]["retrieval_calls"] == 0}
        s_rt, s_sh, s_hi = score_answers(pr, rt_s), score_answers(pr, d0_s), score_answers(pr, d0_h)
        eff = paired_effects({
            "T-K": {q: s_rt[q]["f1"] if q in seats else 0.0 for q in qids},
            "Show": {q: s_sh[q]["f1"] if q in d0 else 0.0 for q in qids},
            "Hide": {q: s_hi[q]["f1"] if q in d0 else 0.0 for q in qids},
            "Alw-Orig": {q: float(apr[q]["f1"]) - float(pr[q]["f1"]) for q in qids},
        }, ds)
        rows += [
            (f"{rk} Orig Base F1", _macro_f1(pr, qids), p_bf1),
            (f"{rk} 10% T-K", pts(eff["T-K"]), p_tk),
            (f"{rk} d0 Show, short", pts(eff["Show"]), p_sh),
            (f"{rk} d0 Hide, short", pts(eff["Hide"]), p_hi),
            (f"{rk} Always Base F1", _macro_f1(apr, qids), p_af1),
            (f"{rk} Always - Orig", pts(eff["Alw-Orig"]), p_diff),
        ]
    cross_diffs = [
        paired_effects({"d": {q: float(always_data[ak][q]["f1"]) - float(orig_data[ok][1][q]["f1"]) for q in qids}}, ds)["d"]["estimate"]
        for ok in ("run0", "run1", "run2") for ak in ("run0", "run1", "run2")
    ]
    rows.append(("9 cross-run pairs Always - Orig mean", round(100 * fmean(cross_diffs), 2), 3.78))
    print("Table A8 (Three-run independent replication on 500 locked New-validation Qs)")
    return check(rows)


def tableA9(runs: Path, native: Path) -> int:
    """Table A9: Cross-family and cross-scale replication on the same 500 locked New-validation Qs."""
    cf = runs / "cross_family_500"
    av = runs / "action_validation"
    qids = sorted(load_records(cf / "qwen3_4b/predictions.jsonl"))
    qset = set(qids)
    rows = []

    # Qwen3-8B Run 0 conditional T-R on same 500
    cp0 = {q: r for q, r in load_records(av / "checkpoints.jsonl").items() if q in qset}
    pr0 = {q: r for q, r in load_records(av / "predictions.jsonl").items() if q in qset}
    rr0 = {q: r for q, r in load_records(av / "reread.jsonl").items() if q in qset}
    rt0 = {q: r for q, r in load_records(av / "retrieve.jsonl").items() if q in qset}
    s_rr0, s_rt0 = score_answers(pr0, rr0), score_answers(pr0, rt0)
    g0 = input_groups(cp0)
    for gname, paper_v in (("zero_unmatched", 4.90), ("searched_unmatched", 3.74)):
        sub = sorted(q for q, g in g0.items() if g == gname)
        eff = paired_effects({"T-R": {q: s_rt0[q]["f1"] - s_rr0[q]["f1"] for q in sub}}, datasets(pr0, sub))
        rows.append((f"Qwen3-8B run0 cond {gname} T-R", pts(eff["T-R"]), paper_v))

    specs = [
        ("qwen3_4b", "qwen3_4b", 40.99, 0.00, 1.04, 0.00, 0.20, -0.16),
        ("internlm3_8b", "internlm3_8b", 43.55, -0.20, None, 0.00, 0.00, 0.00),
        ("mistral_7b", "mistral_7b", 33.95, -1.03, 0.18, 0.33, -2.49, -1.61),
        ("mistral_7b", "mistral_7b_concise_self", None, 0.14, 1.10, 2.33, 1.88, 1.52),
        ("mistral_7b", "mistral_7b_ext_qwen3", None, 0.61, 5.29, 2.87, 3.29, 4.14),
    ]
    for base_tag, rev_tag, p_bf1, p_tk, p_c0, p_cs, p_sh, p_hi in specs:
        cp = load_records(cf / base_tag / "checkpoints.jsonl")
        pr = load_records(cf / base_tag / "predictions.jsonl")
        rr = load_records(cf / rev_tag / "reread_show.jsonl")
        rt_s = load_records(cf / rev_tag / "retrieve_q_show.jsonl")
        rt_h = load_records(cf / rev_tag / "retrieve_q_hide.jsonl")
        ds = datasets(pr, qids)
        seats = set(allocations(cp, pr)["lexical"])
        d0 = {q for q in qids if cp[q]["usage"]["retrieval_calls"] == 0 and q in rt_s and q in rt_h}
        s_rr, s_rs, s_rh = score_answers(pr, rr), score_answers(pr, rt_s), score_answers(pr, rt_h)
        if p_bf1 is not None:
            rows.append((f"{rev_tag} Base F1", _macro_f1(pr, qids), p_bf1))
        eff10 = paired_effects({"T-K": {q: s_rs[q]["f1"] if q in seats else 0.0 for q in qids}}, ds)
        rows.append((f"{rev_tag} 10% T-K", pts(eff10["T-K"]), p_tk))
        groups = input_groups(cp)
        for gname, pv in (("zero_unmatched", p_c0), ("searched_unmatched", p_cs)):
            if pv is None:
                continue
            sub = sorted(q for q, g in groups.items() if g == gname)
            ef = paired_effects({"T-R": {q: s_rs[q]["f1"] - s_rr[q]["f1"] for q in sub}}, datasets(pr, sub))
            rows.append((f"{rev_tag} cond {gname} T-R", pts(ef["T-R"]), pv))
        eff_rt = paired_effects({
            "Show": {q: s_rs[q]["f1"] if q in d0 else 0.0 for q in qids},
            "Hide": {q: s_rh[q]["f1"] if q in d0 else 0.0 for q in qids},
        }, ds)
        rows += [
            (f"{rev_tag} d0 Show, short", pts(eff_rt["Show"]), p_sh),
            (f"{rev_tag} d0 Hide, short", pts(eff_rt["Hide"]), p_hi),
        ]
    print("Table A9 (Cross-family and cross-scale replication on 500 locked New-validation Qs)")
    return check(rows)


TABLES = {
    "table2": table2,
    "table3a": table3a,
    "table3b": table3b,
    "table4": table4,
    "tableA2b": tableA2b,
    "tableA4b": tableA4b,
    "tableA8": tableA8,
    "tableA9": tableA9,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027")
    parser.add_argument("native", type=Path, help="eval_runs/par_native_controls")
    parser.add_argument("table", choices=(*TABLES, "all"))
    args = parser.parse_args()
    bad = sum(fn(args.runs, args.native) for name, fn in TABLES.items() if args.table in (name, "all"))
    print(f"{'All cells match' if not bad else f'{bad} cells differ'}.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
