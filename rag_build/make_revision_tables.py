"""Numbers and LaTeX rows for the revised paper, computed from the sealed held-out runs.

    OPENBLAS_NUM_THREADS=1 python make_revision_tables.py [--runs eval_runs/heldout] [--out revision_numbers.json]

* main: macro F1 / EM (mean over datasets), per-dataset F1, cost, and the paired difference
  ETT - program with a dataset-stratified bootstrap CI (10k draws) for every valid run;
* 2x2: answer check x query check on the ETT core, main effects and interaction (paired);
* controls: matched-rate checks (dual queries per query, review turns per question) and paired
  differences against ETT;
* replicates: for <name>_rep2 runs, run-to-run macro-F1 difference (paired CI) and answer churn;
  comparisons are then repeated on per-question F1 averaged over the two runs.
All differences are computed from unrounded per-question scores.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_BOOT = 10_000
REF = "ett"
DATASETS = ["nq", "triviaqa", "popqa", "hotpotqa", "2wikimultihopqa", "musique", "bamboogle"]
SHORT = {"nq": "NQ", "triviaqa": "TQ", "popqa": "PopQA", "hotpotqa": "HP",
         "2wikimultihopqa": "2W", "musique": "MQ", "bamboogle": "Bamb."}


def resample(rng: np.random.RandomState, n: int) -> np.ndarray:
    # Legacy MT19937: the PCG64 Generator is pathologically slow on this host.
    return rng.randint(0, n, size=(N_BOOT, n))


class Run:
    def __init__(self, path: Path) -> None:
        self.name = path.name
        self.metrics = json.loads((path / "metrics.json").read_text())
        self.preds = {}
        for line in (path / "predictions.jsonl").open(encoding="utf-8"):
            row = json.loads(line)
            self.preds[row["qid"]] = row
        self.diags = {}
        diag_path = path / "analysis" / "question_diagnostics.jsonl"
        if diag_path.is_file():
            rows = [json.loads(line) for line in diag_path.open(encoding="utf-8")]
            tokens = [r["run_token"] for r in rows if r.get("kind") == "header"]
            self.diags = {r["qid"]: r for r in rows
                          if r.get("kind") == "question" and r.get("run_token") == tokens[-1]}

    def f1(self) -> dict[str, float]:
        return {q: (r["f1"] or 0.0) for q, r in self.preds.items()}

    def em(self) -> dict[str, float]:
        return {q: (r["em"] or 0.0) for q, r in self.preds.items()}


def load_runs(root: Path) -> dict[str, Run]:
    runs = {}
    for d in sorted(root.iterdir()):
        if not (d / "metrics.json").is_file() or not (d / "predictions.jsonl").is_file():
            continue
        correct = d / "correct.json"
        if not correct.is_file() or json.loads(correct.read_text()).get("correct") is not True:
            continue
        runs[d.name] = Run(d)
    return runs


def macro(scores: dict[str, float], by_ds: dict[str, list[str]]) -> float:
    return float(np.mean([np.mean([scores[q] for q in qids]) for qids in by_ds.values()]))


def paired(a: dict, b: dict, by_ds: dict[str, list[str]], rng) -> dict:
    """Macro difference a-b with a dataset-stratified paired bootstrap."""
    boot = np.zeros(N_BOOT)
    point = []
    for qids in by_ds.values():
        delta = np.array([a[q] - b[q] for q in qids])
        point.append(delta.mean())
        boot += delta[resample(rng, len(delta))].mean(axis=1)
    boot /= len(point)
    return {"delta": float(np.mean(point)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "p_two_sided": float(min(1.0, 2 * min((boot <= 0).mean(), (boot >= 0).mean())))}


def contrast(terms: list[tuple[float, dict]], by_ds, rng) -> dict:
    """Paired bootstrap of a linear contrast sum_i w_i * macro(run_i)."""
    boot = np.zeros(N_BOOT)
    point = []
    for qids in by_ds.values():
        values = np.array([sum(w * s[q] for w, s in terms) for q in qids])
        point.append(values.mean())
        boot += values[resample(rng, len(values))].mean(axis=1)
    boot /= len(point)
    return {"estimate": float(np.mean(point)),
            "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))]}


def fmt_delta(d: dict) -> str:
    lo, hi = d["ci95"]
    return f"{100 * d['delta']:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]"


def analyze_runs(runs: dict[str, Run], ref_name: str = REF) -> dict:
    ref = runs[ref_name]
    by_ds: dict[str, list[str]] = defaultdict(list)
    for q, r in sorted(ref.preds.items()):
        by_ds[r["dataset"]].append(q)
    by_ds = {d: by_ds[d] for d in DATASETS if d in by_ds}
    rng = np.random.RandomState(0)
    out: dict = {"n_questions": len(ref.preds), "per_dataset_n": {d: len(v) for d, v in by_ds.items()},
                 "programs": {}, "vs_ett": {}, "two_by_two": {}, "controls": {}, "replicates": {}}

    f1 = {n: r.f1() for n, r in runs.items()}
    for name, run in runs.items():
        pub = run.metrics.get("public", {})
        em = run.em()
        out["programs"][name] = {
            "macro_f1": macro(f1[name], by_ds), "macro_em": macro(em, by_ds),
            "per_dataset_f1": {d: float(np.mean([f1[name][q] for q in qids])) for d, qids in by_ds.items()},
            "error_rate": pub.get("error_rate"), "infra_failures": pub.get("infra_failures"),
            **{k: pub.get(k) for k in ("avg_llm_calls", "avg_retrieval_calls", "avg_passages",
                                       "avg_generated_tokens", "avg_prompt_tokens")},
        }
        if run.diags and all("n_dual" in x for x in run.diags.values()):
            d = run.diags.values()
            nq = sum(x["n_queries"] for x in d)
            out["programs"][name]["triggers"] = {
                "dual_per_query": sum(x["n_dual"] for x in d) / max(nq, 1),
                "dual_per_question": sum(x["n_dual"] for x in d) / len(run.diags),
                "review_turns_per_question": sum(x["sanitize_rounds"] for x in d) / len(run.diags),
                "reviewed_questions": sum(x["sanitize_rounds"] > 0 for x in d) / len(run.diags),
                "unmatched_final": sum(x.get("final_tier") == "tainted" for x in d) / len(run.diags),
                "solve_errors": sum(bool(x.get("solve_error")) for x in d),
            }
        if name != ref_name and not name.endswith("_rep2"):
            out["vs_ett"][name] = paired(f1[ref_name], f1[name], by_ds, rng)

    cells = {("on", "on"): "ett", ("on", "off"): "ett_no_dual_query",
             ("off", "on"): "ett_no_sanitization", ("off", "off"): "ett_no_sinks"}  # (answer, query)
    if all(c in f1 for c in cells.values()):
        s = {k: f1[v] for k, v in cells.items()}
        out["two_by_two"] = {
            "cells": {f"answer_{a}/query_{q}": out["programs"][n]["macro_f1"] for (a, q), n in cells.items()},
            "answer_main": contrast([(.5, s["on", "on"]), (.5, s["on", "off"]), (-.5, s["off", "on"]),
                                     (-.5, s["off", "off"])], by_ds, rng),
            "query_main": contrast([(.5, s["on", "on"]), (.5, s["off", "on"]), (-.5, s["on", "off"]),
                                    (-.5, s["off", "off"])], by_ds, rng),
            "interaction": contrast([(1, s["on", "on"]), (-1, s["on", "off"]), (-1, s["off", "on"]),
                                     (1, s["off", "off"])], by_ds, rng),
            "answer_given_query_off": paired(s["on", "off"], s["off", "off"], by_ds, rng),
            "query_given_answer_off": paired(s["off", "on"], s["off", "off"], by_ds, rng),
        }

    for a, b in (("a_taint_neutral", "a_random_neutral"), ("ett", "a_taint_neutral"),
                 ("ett", "q_random_rewrite"), ("ett", "q_conf_mask"), ("q_random_rewrite", "ett_no_dual_query"),
                 ("q_conf_mask", "ett_no_dual_query"), ("a_random_neutral", "ett_no_sanitization"),
                 ("a_taint_neutral", "ett_no_sanitization")):
        if a in f1 and b in f1:
            out["controls"][f"{a} - {b}"] = paired(f1[a], f1[b], by_ds, rng)

    for name in [n for n in runs if n.endswith("_rep2")]:
        base = name[: -len("_rep2")]
        if base not in runs:
            continue
        churn = np.mean([(runs[base].preds[q]["answer"] or "").strip().lower()
                         != (runs[name].preds[q]["answer"] or "").strip().lower() for q in ref.preds])
        out["replicates"][base] = {"run1": out["programs"][base]["macro_f1"],
                                   "run2": out["programs"][name]["macro_f1"],
                                   "run1_minus_run2": paired(f1[base], f1[name], by_ds, rng),
                                   "answer_churn": float(churn)}
        f1[f"{base}_avg"] = {q: (f1[base][q] + f1[name][q]) / 2 for q in ref.preds}
    avg = {n[: -len("_avg")] for n in f1 if n.endswith("_avg")}
    if ref_name in avg:
        out["vs_ett_two_run_avg"] = {b: paired(f1[f"{ref_name}_avg"], f1[f"{b}_avg"], by_ds, rng)
                                     for b in avg if b != ref_name}

    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", default=str(HERE / "eval_runs" / "heldout"))
    parser.add_argument("--out", default=None)
    parser.add_argument("--ref", default=REF, help="reference run for the paired differences")
    args = parser.parse_args()
    root = Path(args.runs)
    out = analyze_runs(load_runs(root), args.ref)
    path = Path(args.out or root / "revision_numbers.json")
    path.write_text(json.dumps(out, indent=2))
    print(f"n={out['n_questions']} per dataset {out['per_dataset_n']}")
    for name, p in sorted(out["programs"].items(), key=lambda kv: -kv[1]["macro_f1"]):
        vs = out["vs_ett"].get(name)
        trig = p.get("triggers", {})
        print(f"{name:30s} F1 {100 * p['macro_f1']:5.1f} EM {100 * p['macro_em']:5.1f} "
              f"{'' if not vs else 'ETT-x ' + fmt_delta(vs):30s} "
              f"dual/q {trig.get('dual_per_query', float('nan')):.3f} review/q "
              f"{trig.get('review_turns_per_question', float('nan')):.3f} err {p['error_rate']}")
    for k, v in out["two_by_two"].items():
        print("2x2", k, v)
    for k, v in out["controls"].items():
        print("control", k, fmt_delta(v))
    for k, v in out["replicates"].items():
        print("replicate", k, v)


if __name__ == "__main__":
    main()
