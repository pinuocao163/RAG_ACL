"""Fit development-only routing models and evaluate them at the shared review quotas."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

from analyze_par_matched_budgets import (
    MODEL_DIRS,
    POLICIES,
    PRIMARY_PERCENTAGE,
    apportion,
    compare,
    match_budget,
    read_study,
)
from make_revision_tables import N_BOOT
from par_routing_features import ALPHA, POLICY_TARGETS, features, fit_rows, score
from prepare_par_confirmation import fingerprint, question_key

COMPARISONS = (
    ("predicted_gain", "confidence"),
    ("predicted_gain_lexical", "predicted_gain"),
    ("predicted_gain_lexical", "predicted_error"),
    ("predicted_gain_lexical", "hybrid"),
    ("hybrid", "predicted_gain"),
)
POLICY_ORDER = (*POLICIES[:-1], *POLICY_TARGETS, "oracle")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8", delete=False) as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    Path(stream.name).replace(path)


def normalized_digest(question: str) -> str:
    return hashlib.sha256(question_key(question).encode()).hexdigest()


def fit(development: Path) -> dict:
    reports = {}
    for model, directory in MODEL_DIRS.items():
        source = development / directory
        study = read_study(source)
        if len(study["checkpoints"]) != 800 or not study["gains"]:
            raise ValueError("The router needs the complete 800-question development run")
        inputs = {qid: features(study["checkpoints"][qid]) for qid in study["gains"]}
        targets = {"first_f1_error": {qid: 1 - study["predictions"][qid]["f1"] for qid in inputs},
                   "review_delta_f1": study["gains"]}
        reports[model] = {
            "training_questions": len(study["checkpoints"]), "training_eligible": len(inputs),
            "positive_f1_gains": sum(value > 0 for value in study["gains"].values()),
            "negative_f1_gains": sum(value < 0 for value in study["gains"].values()),
            "training_ids": sorted(study["checkpoints"]),
            "normalized_training_question_digests": sorted({normalized_digest(row["question"])
                                                            for row in study["checkpoints"].values()}),
            "sha256": {name: fingerprint(source / name)
                       for name in ("checkpoints.jsonl", "predictions.jsonl", "outcomes.jsonl")},
            "parameters": fit_rows(inputs, targets),
        }
    return {"alpha": ALPHA, "reference_review": "question_and_answer", "models": reports}


def ranked_policies(study: dict, fitted: dict) -> dict:
    if set(fitted["parameters"]) != set(POLICY_TARGETS):
        raise ValueError("Unexpected fitted routing policies")
    checkpoints = study["checkpoints"]
    previous_questions = set(fitted["normalized_training_question_digests"])
    if (checkpoints.keys() & set(fitted["training_ids"]) or
            any(normalized_digest(row["question"]) in previous_questions for row in checkpoints.values())):
        raise ValueError("Evaluation questions overlap development")
    inputs = {qid: features(checkpoints[qid]) for qid in study["gains"]}
    scores = {policy: {qid: score(row, params) for qid, row in inputs.items()}
              for policy, params in fitted["parameters"].items()}
    return {key: {policy: sorted(group, key=lambda q: (-values[q], q)) for policy, values in scores.items()}
            for key, group in study["strata"].items()}


def evaluate(run: Path, fitted: dict | None, question_only: Path | None) -> tuple[dict, dict]:
    policies = POLICY_ORDER if fitted is not None else POLICIES
    contrasts = COMPARISONS if fitted is not None else ()
    reports, allocations, changes = {}, {}, {}
    first_answers = datasets = counts = None
    routes = ("question_and_answer", "question_only") if question_only is not None else ("question_and_answer",)
    for model, directory in MODEL_DIRS.items():
        studies = {route: read_study(run / directory, (question_only / directory / "question_only.jsonl")
                                     if route == "question_only" else None) for route in routes}
        base = studies["question_and_answer"]
        reference = {qid: (row["question"], row["dataset"], row["golden_answers"])
                     for qid, row in base["predictions"].items()}
        if first_answers is None:
            first_answers, datasets = reference, base["datasets"]
            budget = (len(reference) * PRIMARY_PERCENTAGE + 50) // 100
            counts = apportion(budget, {name: len(qids) for name, qids in datasets.items()})
        if reference != first_answers:
            raise ValueError("Models must share exact question IDs, datasets and reference answers")
        learned_order = ranked_policies(base, fitted["models"][model]) if fitted else {}
        reports[model], allocations[model], changes[model] = {}, {}, {}
        for route, study in studies.items():
            for key, supported_rank in learned_order.items():
                study["ranked"][key].update(supported_rank)
            summary, effects, picks = match_budget(study, counts, policies=policies, extra_contrasts=contrasts)
            reports[model][route], allocations[model][route], changes[model][route] = summary, picks, effects
        if len(routes) == 2:
            a, q = (changes[model][route] for route in routes)
            picks = allocations[model]
            if any(picks[routes[0]][name] != picks[routes[1]][name] for name in picks[routes[0]] if name != "oracle"):
                raise ValueError("Allocation may not depend on the extra retrieval or review outcome")
            pairs = (("hybrid", "confidence"), *contrasts)
            reports[model]["query_interactions"] = {
                f"{left}_minus_{right}": compare([(1, a[left]), (-1, a[right]), (-1, q[left]), (1, q[right])], datasets)
                for left, right in pairs
            }
    cross = {}
    for route in routes:
        q, l = (changes[m][route] for m in MODEL_DIRS)
        cross[route] = {
            f"{left}_minus_{right}": compare([(1, q[left]), (-1, q[right]), (-1, l[left]), (1, l[right])], datasets)
            for left, right in (("hybrid", "confidence"), *contrasts)
        }
    return {"questions": len(first_answers), "percent": PRIMARY_PERCENTAGE, "review_count": sum(counts.values()),
            "dataset_quotas": counts, "bootstrap_draws": N_BOOT, "models": reports,
            "cross_model_contrasts": cross}, allocations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    train = subparsers.add_parser("fit")
    train.add_argument("development", type=Path)
    train.add_argument("output", type=Path)
    validation = subparsers.add_parser("evaluate")
    validation.add_argument("run", type=Path)
    validation.add_argument("output", type=Path)
    validation.add_argument("--fit", type=Path)
    validation.add_argument("--question-only", type=Path)
    args = parser.parse_args()
    if args.command == "fit":
        write_json(args.output, fit(args.development))
        print(args.output, flush=True)
        return
    fitted = json.loads(args.fit.read_text()) if args.fit else None
    summary, picks = evaluate(args.run, fitted, args.question_only)
    write_json(args.output / "allocations.json", picks)
    write_json(args.output / "analysis.json", summary)
    print(args.output / "analysis.json", flush=True)


if __name__ == "__main__":
    main()
