"""Statistical power of end-to-end vs. frozen-state paired evaluation of the 10% Retrieve review.

The paired effect is the locked New-validation 10% lexical Retrieve-minus-Keep vector.  Trajectory noise is the
per-question F1 difference between matched greedy reruns of the same Qwen3-8B agent on the 3,125 Original
questions.  An end-to-end comparison (one run with review, an independent run without) carries both terms.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from par_budget_study import load_records

Z_POWER = 1.959964 + 0.841621  # two-sided alpha = 0.05, power = 0.80
RERUN_PAIRS = {
    "Seed": ("seed", "seed_rep2"),
    "Tagged, sanitized": ("ett", "ett_rep2"),
    "Tagged, raw": ("ett_no_sanitization", "ett_no_sanitization_rep2"),
    "Search-o1 style": ("search_o1", "search_o1_rep2"),
}


def standard_error(effect: dict) -> float:
    low, high = effect["ci95"]
    return (high - low) / (2 * 1.959964)


def paired_review(action_dir: Path) -> tuple[dict, int, set[str]]:
    preds = load_records(action_dir / "predictions.jsonl")
    seats = set(json.loads((action_dir / "allocations.json").read_text(encoding="utf-8"))["lexical"])
    scores = score_answers(preds, load_records(action_dir / "retrieve.jsonl"))
    delta = {q: scores[q]["f1"] if q in seats else 0.0 for q in preds}
    effect = paired_effects({"retrieve_minus_keep": delta}, datasets(preds, preds))["retrieve_minus_keep"]
    return effect, len(preds), {row["dataset"] for row in preds.values()}


def rerun_noise(heldout: Path, keep: set[str]) -> dict:
    """Restricted to the review cohort's benchmarks so both macro averages weight the same datasets."""
    out = {}
    for label, (first, second) in RERUN_PAIRS.items():
        a = load_records(heldout / first / "predictions.jsonl")
        b = load_records(heldout / second / "predictions.jsonl")
        if a.keys() != b.keys():
            raise ValueError(f"{label}: reruns cover different questions")
        ids = [q for q in a if a[q]["dataset"] in keep]
        delta = {q: float(b[q]["f1"]) - float(a[q]["f1"]) for q in ids}
        out[label] = {"n": len(ids), **paired_effects({"rerun": delta}, datasets(a, ids))["rerun"]}
    return out


def analyze(runs: Path, heldout: Path) -> dict:
    review, n_review, benchmarks = paired_review(runs / "action_validation")
    se_review = standard_error(review)
    var_review = se_review ** 2 * n_review  # per-question-equivalent variance of the macro-F1 contrast
    delta = review["estimate"]
    noise = rerun_noise(heldout, benchmarks)
    designs = {"paired_frozen_state": {
        "mde_at_n": Z_POWER * se_review,
        "n_for_80pct_power": (Z_POWER / delta) ** 2 * var_review,
    }}
    for label, row in noise.items():
        var_noise = standard_error(row) ** 2 * row["n"]
        designs[f"end_to_end ({label})"] = {
            "mde_at_n": Z_POWER * ((var_review + var_noise) / n_review) ** 0.5,
            "n_for_80pct_power": (Z_POWER / delta) ** 2 * (var_review + var_noise),
            "variance_ratio_vs_paired": (var_review + var_noise) / var_review,
        }
    return {"review_effect": review, "review_n": n_review, "benchmarks": sorted(benchmarks),
            "rerun_noise": noise, "designs": designs,
            "assumptions": "Rerun noise and the review effect are independent; macro-F1 variances scale as 1/N."}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027 directory")
    parser.add_argument("heldout", type=Path, help="eval_runs/heldout directory with the matched reruns")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report = analyze(args.runs, args.heldout)
    write_json(args.output, report)
    r = report["review_effect"]
    print(f"Paired 10% Retrieve-Keep (N={report['review_n']}): {100 * r['estimate']:+.2f} "
          f"[{100 * r['ci95'][0]:+.2f}, {100 * r['ci95'][1]:+.2f}]")
    for label, row in report["rerun_noise"].items():
        print(f"Rerun {label} (N={row['n']}): {100 * row['estimate']:+.2f} [{100 * row['ci95'][0]:+.2f}, {100 * row['ci95'][1]:+.2f}]")
    for label, row in report["designs"].items():
        ratio = row.get("variance_ratio_vs_paired")
        print(f"{label}: MDE@N={100 * row['mde_at_n']:.2f} pts, N for 80% power={row['n_for_80pct_power']:,.0f}"
              + (f", variance x{ratio:.1f}" if ratio else ""))


if __name__ == "__main__":
    main()
