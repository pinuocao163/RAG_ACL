"""Compare a fixed boosted-tree gain predictor with Ridge on the same held-out folds."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analyze_par_budget_interventions import difference, paired_effects, read, review_replay
from analyze_par_matched_budgets import MODEL_DIRS, read_study
from analyze_par_routing import normalized_digest, write_json
from analyze_par_submission import ANSWER_QUERY, CV_CONFIDENCE, FOLDS, QUESTION_QUERY, fixed_fold_selections
from par_routing_features import FEATURES, features

TREE_OPTIONS = {"max_iter": 100, "learning_rate": 0.05, "max_leaf_nodes": 7, "min_samples_leaf": 50,
                "l2_regularization": 1.0, "early_stopping": False, "random_state": 0}
RIDGE = "crossfit_full_predicted_gain_lexical"


def tree_scores(study):
    from sklearn.ensemble import HistGradientBoostingRegressor

    ids = sorted(study["gains"])
    digests = {qid: normalized_digest(study["predictions"][qid]["question"]) for qid in ids}
    folds = {qid: int(key[:12], 16) % FOLDS for qid, key in digests.items()}
    extracted = [features(study["checkpoints"][qid]) for qid in ids]
    x = np.array([[row[key] for key in FEATURES] for row in extracted])
    y = np.array([study["gains"][qid] for qid in ids])
    positions = np.array([folds[qid] for qid in ids])
    predictions = np.empty(len(ids))
    for fold in range(FOLDS):
        valid = positions == fold
        model = HistGradientBoostingRegressor(loss="squared_error", **TREE_OPTIONS)
        model.fit(x[~valid], y[~valid])
        predictions[valid] = model.predict(x[valid])
    return {qid: float(value) for qid, value in zip(ids, predictions, strict=True)}, folds


def analyze(native, runs):
    previous = read(runs / "submission/analysis.json")
    ten = next(row for row in previous["levels"] if row["percent"] == 10)
    plans = read(runs / "submission/allocations.json")["10"]
    summaries = {}
    for name, folder in MODEL_DIRS.items():
        qa = read_study(native / folder)
        q = read_study(native / folder, runs / "query_only" / folder / "question_only.jsonl")
        if q["datasets"] != qa["datasets"] or q["strata"] != qa["strata"]:
            raise ValueError("The two reviewer queries must share eligibility")
        scores, folds = tree_scores(qa)
        if folds != previous["models"][name]["crossfit"]["fold_by_qid"]:
            raise ValueError("Boosted trees and Ridge must share the same held-out folds")
        picks = fixed_fold_selections(qa, {"tree": scores}, folds, ten["dataset_quotas"])
        trees = sorted(qid for local in picks.values() for qid in local["tree"])
        confidence = sorted(qid for local in picks.values() for qid in local[CV_CONFIDENCE])
        plan = plans[name][ANSWER_QUERY]
        if confidence != plan[CV_CONFIDENCE] or any(plan[gate] != plans[name][QUESTION_QUERY][gate]
                                                    for gate in (RIDGE, CV_CONFIDENCE)):
            raise ValueError("The archive comparators do not use the same fold quotas")
        ids = {"tree": trees, "ridge": plan[RIDGE], "confidence": confidence}
        if any(len(chosen) != ten["review_count"] or len(set(chosen)) != len(chosen) for chosen in ids.values()):
            raise ValueError("A fitted policy changed the matched budget")
        data = review_replay(qa, {"question_visible": q["reviews"], "answer_visible": qa["reviews"]}, ids)
        effects = {}
        for route, study in ((QUESTION_QUERY, q), (ANSWER_QUERY, qa)):
            gains = {policy: {qid: study["gains"].get(qid, 0.0) for qid in chosen} for policy, chosen in ids.items()}
            for reference in ("ridge", "confidence"):
                left, right = (dict.fromkeys(qa["predictions"], 0.0) | gains[key] for key in ("tree", reference))
                effects[f"{route}_tree_minus_{reference}"] = difference(left, right)
        summaries[name] = {"gates": data["gates"], "paired": paired_effects(effects, qa["datasets"]), "ids": ids}
    return {"folds": FOLDS, "features": FEATURES, "tree_parameters": TREE_OPTIONS, "models": summaries}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.native, args.experiments))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
