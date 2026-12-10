"""Compare cached review policies at the same actual review rates on two models."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from pathlib import Path

import numpy as np

from analyze_par_native_study import BOOT_SEED, COST_KEYS, LEXICAL_TIE_SEED, validate
from make_revision_tables import N_BOOT, contrast, macro
from par_budget_study import load_records
from rag_env.scoring import exact_match, token_f1

MODEL_DIRS = {"qwen": "Qwen3-8B", "llama": "Llama-3.1-8B-Instruct"}
PERCENTAGES = (5, 10, 15)
PRIMARY_PERCENTAGE = 10
POLICIES = ("random_expected", "lexical", "confidence", "hybrid", "oracle")


def apportion(total: int, counts: dict) -> dict:
    """Use largest remainders, with ties broken by the stratum key."""
    population = sum(counts.values())
    if not 0 <= total <= population:
        raise ValueError(f"Cannot allocate {total} reviews across {population} eligible cases")
    if not population:
        return dict.fromkeys(counts, 0)
    seats = {key: total * size // population for key, size in counts.items()}
    order = sorted(counts, key=lambda key: (-(total * counts[key] % population), key))
    for key in order[:total - sum(seats.values())]:
        seats[key] += 1
    if any(seats[key] > size for key, size in counts.items()):
        raise ValueError("A stratum has more allocated reviews than eligible cases")
    return seats


def read_study(run: Path, review_file: Path | None = None) -> dict:
    checkpoints = load_records(run / "checkpoints.jsonl")
    predictions = load_records(run / "predictions.jsonl")
    reviews = load_records(review_file if review_file is not None else run / "outcomes.jsonl")
    datasets, strata, mismatches = validate(checkpoints, predictions, reviews)
    gains, fixes, breaks = {}, {}, {}
    for qid, outcome in reviews.items():
        first = predictions[qid]
        gold = first["golden_answers"]
        gains[qid] = token_f1(outcome["answer"], gold) - first["f1"]
        final_em = exact_match(outcome["answer"], gold)
        fixes[qid] = int(final_em > first["em"])
        breaks[qid] = int(final_em < first["em"])

    ranked = {}
    for key, group in sorted(strata.items()):
        confidence = sorted(group, key=lambda qid: (checkpoints[qid]["mean_logprob"], qid))
        ranked[key] = {
            "lexical": sorted(group, key=lambda qid: (
                qid not in mismatches, hashlib.sha256(f"{LEXICAL_TIE_SEED}/{qid}".encode()).digest(),
            )),
            "confidence": confidence,
            "hybrid": sorted(confidence, key=lambda qid: qid not in mismatches),
            "oracle": sorted(group, key=lambda qid: (-gains[qid], qid)),
        }
    return {"checkpoints": checkpoints, "predictions": predictions, "reviews": reviews, "datasets": datasets, "strata": strata,
            "gains": gains, "fixes": fixes, "breaks": breaks, "ranked": ranked}


def compare(terms: list, datasets: dict) -> dict:
    return contrast(terms, datasets, np.random.RandomState(BOOT_SEED))


def match_budget(study: dict, dataset_quotas: dict, policies=POLICIES, extra_contrasts=()) -> tuple[dict, dict, dict]:
    n = len(study["predictions"])
    expected_count = sum(dataset_quotas.values())
    strata = study["strata"]
    chosen = {policy: {} for policy in policies}
    quota_rows = []
    for dataset, quota in dataset_quotas.items():
        type_counts = {forced: len(strata.get((dataset, forced), ())) for forced in (False, True)}
        for forced, seats in apportion(quota, type_counts).items():
            group = strata.get((dataset, forced), ())
            quota_rows.append({"dataset": dataset, "forced": forced, "eligible": len(group), "reviews": seats})
            if not seats:
                continue
            chosen["random_expected"].update(dict.fromkeys(group, seats / len(group)))
            for policy in policies[1:]:
                chosen[policy].update(dict.fromkeys(study["ranked"][dataset, forced][policy][:seats], 1))

    reviews, datasets = study["reviews"], study["datasets"]
    seed_f1 = macro({q: row["f1"] for q, row in study["predictions"].items()}, datasets)
    seed_em = macro({q: row["em"] for q, row in study["predictions"].items()}, datasets)
    effects, rows = {}, {}
    for policy, weights in chosen.items():
        cost = {k: sum(w * reviews[qid][k] for qid, w in weights.items()) for k in COST_KEYS}
        if not all(math.isclose(x, expected_count, abs_tol=1e-8) for x in (
            cost["llm_calls"], cost["retrieval_calls"], sum(weights.values()),
        )):
            raise ValueError(f"{policy}: incorrect review call budget")
        for k in ("llm_calls", "retrieval_calls"):
            cost[k] = expected_count
        em_delta = dict.fromkeys(study["predictions"], 0.0)
        effect = dict.fromkeys(study["predictions"], 0.0)
        for qid, weight in weights.items():
            effect[qid] = study["gains"][qid] * weight
            em_delta[qid] = (study["fixes"][qid] - study["breaks"][qid]) * weight
        effects[policy] = effect
        gains = compare([(1, effect)], datasets)
        rows[policy] = {"reviewed": expected_count, "delta_macro_f1": gains,
                        "macro_f1": seed_f1 + gains["estimate"], "macro_em": seed_em + macro(em_delta, datasets),
                        "em_fixes": sum(w * study["fixes"][q] for q, w in weights.items()),
                        "em_breaks": sum(w * study["breaks"][q] for q, w in weights.items()),
                        "review_cost_total": cost,
                        "review_cost_per_test_question": {k: value/n for k, value in cost.items()}}

    oracle_gain = rows["oracle"]["delta_macro_f1"]["estimate"]
    if any(row["delta_macro_f1"]["estimate"] > oracle_gain + 1e-12 for row in rows.values()):
        raise ValueError("A policy exceeds the within-stratum F1 oracle")
    contrasts = {}
    for left, right in (("hybrid", "confidence"), ("hybrid", "lexical"), ("hybrid", "random_expected"),
                        ("oracle", "hybrid"), ("oracle", "random_expected"), *extra_contrasts):
        contrasts[f"{left}_minus_{right}"] = compare([(1, effects[left]), (-1, effects[right])], datasets)
    report = {"first_macro_f1": seed_f1, "first_macro_em": seed_em, "policies": rows,
              "contrasts": contrasts, "strata": quota_rows}
    selections = {name: sorted(chosen[name]) for name in policies[1:]}
    return report, effects, selections


def analyze(studies: dict) -> tuple[dict, dict]:
    qwen, llama = (studies[name]["predictions"] for name in MODEL_DIRS)
    if qwen.keys() != llama.keys() or any(qwen[q][k] != llama[q][k] for q in qwen
                                         for k in ("dataset", "question", "golden_answers")):
        raise ValueError("Cross-model contrasts require identical question IDs, datasets and gold answers")
    datasets = studies["qwen"]["datasets"]
    n = len(qwen)
    report = {"questions": n, "primary_percent": PRIMARY_PERCENTAGE, "bootstrap_draws": N_BOOT,
              "bootstrap_seed": BOOT_SEED, "models": MODEL_DIRS, "levels": []}
    plan = {}
    for percent in PERCENTAGES:
        review_count = (n * percent + 50) // 100
        dataset_quotas = apportion(review_count, {name: len(ids) for name, ids in datasets.items()})
        rows, effects, selections = {}, {}, {}
        for model, study in studies.items():
            rows[model], effects[model], selections[model] = match_budget(study, dataset_quotas)
        q, l = (effects[model] for model in MODEL_DIRS)
        cross = {
            "hybrid_minus_confidence_qwen_minus_llama": compare([
                (1, q["hybrid"]), (-1, q["confidence"]), (-1, l["hybrid"]), (1, l["confidence"]),
            ], datasets),
            "oracle_qwen_minus_llama": compare([(1, q["oracle"]), (-1, l["oracle"])], datasets),
            "hybrid_qwen_minus_llama": compare([(1, q["hybrid"]), (-1, l["hybrid"])], datasets),
            "random_qwen_minus_llama": compare([(1, q["random_expected"]), (-1, l["random_expected"])], datasets),
        }
        report["levels"].append({"percent": percent, "review_count": review_count, "dataset_quotas": dataset_quotas,
                                 "models": rows, "cross_model_contrasts": cross})
        plan[str(percent)] = selections
    return report, plan


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    report, plan = analyze({model: read_study(args.native / folder) for model, folder in MODEL_DIRS.items()})
    args.output.mkdir(parents=True, exist_ok=True)
    for name, data in (("allocations", plan), ("analysis", report)):
        with tempfile.NamedTemporaryFile(mode="w", dir=args.output, prefix=f".{name}.", encoding="utf-8", delete=False) as stream:
            json.dump(data, stream, indent=2, allow_nan=False)
            stream.write("\n")
        Path(stream.name).replace(args.output / f"{name}.json")
    for level in report["levels"]:
        print(level["percent"], level["review_count"], level["cross_model_contrasts"], flush=True)


if __name__ == "__main__":
    main()
