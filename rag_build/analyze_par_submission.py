"""Replay both review queries at three budgets with frozen or cross-fitted gates."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from analyze_par_matched_budgets import MODEL_DIRS, PERCENTAGES, POLICIES, apportion, compare, match_budget, read_study
from analyze_par_routing import normalized_digest, ranked_policies, write_json
from par_verifier_ranks import add_verifier_rankings, verifier_definitions
from make_revision_tables import N_BOOT
from par_routing_features import ALPHA, POLICY_TARGETS, features, fit_rows, score

ANSWER_QUERY = "question_and_answer"
QUESTION_QUERY = "question_only"
ROUTES = (ANSWER_QUERY, QUESTION_QUERY)
FOLDS = 5
SUBSAMPLE = 800
CROSSFIT_REGIMES = ("crossfit_800", "crossfit_full")
CV_CONFIDENCE = "crossfit_confidence"


def crossfit_rankings(study: dict) -> tuple[dict, dict]:
    inputs = {qid: features(study["checkpoints"][qid]) for qid in sorted(study["gains"])}
    predictions = study["predictions"]
    digests = {qid: normalized_digest(predictions[qid]["question"]) for qid in inputs}
    folds = {qid: int(digest[:12], 16) % FOLDS for qid, digest in digests.items()}
    targets = {"first_f1_error": {qid: 1 - predictions[qid]["f1"] for qid in inputs},
               "review_delta_f1": study["gains"]}
    scores = {f"{regime}_{policy}": {} for regime in CROSSFIT_REGIMES for policy in POLICY_TARGETS}
    details = []
    for fold in range(FOLDS):
        train = [qid for qid, group in folds.items() if group != fold]
        valid = [qid for qid, group in folds.items() if group == fold]
        if not train or not valid or {digests[qid] for qid in train} & {digests[qid] for qid in valid}:
            raise ValueError(f"Cross-fitting fold {fold} is empty or shares questions with training")
        order = sorted(train, key=lambda qid: (hashlib.sha256(f"par-routing-subsample/{fold}/{qid}".encode()).digest(), qid))
        record = {"fold": fold, "validation_count": len(valid), "training": {}}
        for regime, ids in zip(CROSSFIT_REGIMES, (order[:SUBSAMPLE], train), strict=True):
            params = fit_rows({qid: inputs[qid] for qid in ids}, targets)
            record["training"][regime] = {"n": len(ids), "positive": sum(study["gains"][qid] > 0 for qid in ids),
                                          "negative": sum(study["gains"][qid] < 0 for qid in ids)}
            for policy, fit in params.items():
                scores[f"{regime}_{policy}"].update({qid: score(inputs[qid], fit) for qid in valid})
        details.append(record)
    if any(values.keys() != inputs.keys() for values in scores.values()):
        raise ValueError("Missing out-of-fold score")
    return scores, {"fold_by_qid": folds, "folds": details}


def fixed_fold_selections(study: dict, scores: dict, folds: dict, dataset_quotas: dict) -> dict:
    """Allocate fixed fold seats so each candidate competes only with its held-out fold."""
    rankings = {}
    confidence = {qid: row["mean_logprob"] for qid, row in study["checkpoints"].items()}
    for dataset, quota in dataset_quotas.items():
        types = (False, True)
        groups = {forced: study["strata"].get((dataset, forced), ()) for forced in types}
        for forced, seats in apportion(quota, {flag: len(ids) for flag, ids in groups.items()}).items():
            group = groups[forced]
            if not group:
                continue
            bins = {fold: [qid for qid in group if folds[qid] == fold] for fold in range(FOLDS)}
            by_fold = apportion(seats, {fold: len(ids) for fold, ids in bins.items()})
            picks = {
                policy: [qid for fold, ids in bins.items()
                         for qid in sorted(ids, key=lambda qid: (-per_qid[qid], qid))[:by_fold[fold]]]
                for policy, per_qid in scores.items()
            }
            picks[CV_CONFIDENCE] = [qid for fold, ids in bins.items()
                                    for qid in sorted(ids, key=lambda qid: (confidence[qid], qid))[:by_fold[fold]]]
            rankings[dataset, forced] = picks
    return rankings


def evaluate(native: Path, question: Path, fitted: dict | None = None, scores: Path | None = None,
             self_verification: bool = False, crossfit: bool = False) -> tuple[dict, dict]:
    definitions = verifier_definitions(self_verification) if scores is not None else {}
    learned = list(POLICY_TARGETS) if fitted is not None else []
    folded = ([CV_CONFIDENCE] + [f"{regime}_{policy}" for regime in CROSSFIT_REGIMES for policy in POLICY_TARGETS]
              if crossfit else [])
    policies = (*POLICIES[:-1], *learned, *definitions, *folded, "oracle")
    contrasts = [(gate, "confidence") for gate in definitions]
    if learned:
        contrasts.extend((("predicted_gain", "confidence"), ("predicted_gain_lexical", "predicted_gain")))
    if crossfit:
        for regime in CROSSFIT_REGIMES:
            contrasts.extend(((f"{regime}_predicted_gain", CV_CONFIDENCE),
                              (f"{regime}_predicted_gain", f"{regime}_predicted_error")))
        contrasts.append(("crossfit_full_predicted_gain", "crossfit_800_predicted_gain"))
    metadata, levels, allocations = {}, {}, {}
    cohort = None
    for model, folder in MODEL_DIRS.items():
        base = read_study(native / folder)
        question_only = read_study(native / folder, question / folder / "question_only.jsonl")
        studies = dict(zip(ROUTES, (base, question_only), strict=True))
        reference = {qid: (row["question"], row["dataset"], row["golden_answers"])
                     for qid, row in base["predictions"].items()}
        if cohort is None:
            cohort = reference
        if reference != cohort or question_only["strata"] != base["strata"]:
            raise ValueError("Both review queries and generators must share questions, with eligibility fixed within generator")
        meta = {"n_eligible": len(base["gains"])}
        if fitted is not None:
            rankings = ranked_policies(base, fitted["models"][model])
            for key, ranks in rankings.items():
                base["ranked"][key].update(ranks)
        if crossfit:
            fold_scores, meta["crossfit"] = crossfit_rankings(base)
        if definitions:
            meta["scoring_cost"] = add_verifier_rankings(base, scores / folder, definitions)
        for key, ranks in base["ranked"].items():
            question_only["ranked"][key].update({policy: ids for policy, ids in ranks.items() if policy != "oracle"})
        metadata[model] = meta
        sizes = {dataset: len(ids) for dataset, ids in base["datasets"].items()}
        for percent in PERCENTAGES:
            quota = (len(reference) * percent + 50) // 100
            by_dataset = apportion(quota, sizes)
            level = levels.setdefault(percent, {"percent": percent, "review_count": quota,
                                                "dataset_quotas": by_dataset, "models": {}})
            rows, picks, effects = {}, {}, {}
            folded_rankings = (fixed_fold_selections(base, fold_scores, meta["crossfit"]["fold_by_qid"], by_dataset)
                               if crossfit else {})
            for route, study in studies.items():
                for key, ranks in folded_rankings.items():
                    study["ranked"][key].update(ranks)
                rows[route], effects[route], picks[route] = match_budget(study, by_dataset, policies=policies,
                                                                       extra_contrasts=contrasts)
            for policy in policies[1:-1]:
                if picks[QUESTION_QUERY][policy] != picks[ANSWER_QUERY][policy]:
                    raise ValueError(f"{model}/{policy}: pre-review selection depends on the subsequent query")
            rows["oracle_question_minus_answer"] = compare(
                [(1, effects[QUESTION_QUERY]["oracle"]), (-1, effects[ANSWER_QUERY]["oracle"])], base["datasets"])
            level["models"][model] = rows
            allocations.setdefault(str(percent), {})[model] = picks
    return {"questions": len(cohort), "bootstrap_draws": N_BOOT, "alpha": ALPHA, "policies": list(policies),
            "models": metadata, "levels": list(levels.values())}, allocations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("question_only", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--fitted", type=Path)
    parser.add_argument("--scores", type=Path)
    parser.add_argument("--self-verification", action="store_true")
    parser.add_argument("--crossfit", action="store_true")
    args = parser.parse_args()
    if args.self_verification and args.scores is None:
        parser.error("--self-verification requires --scores")
    fit = json.loads(args.fitted.read_text(encoding="utf-8")) if args.fitted else None
    report, allocations = evaluate(args.native, args.question_only, fit, args.scores, args.self_verification, args.crossfit)
    write_json(args.output / "allocations.json", allocations)
    write_json(args.output / "analysis.json", report)
    print(args.output / "analysis.json", flush=True)


if __name__ == "__main__":
    main()
