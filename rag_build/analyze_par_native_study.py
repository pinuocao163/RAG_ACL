"""Compare PAR allocation policies on a complete, generation-time confidence run."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from make_revision_tables import N_BOOT, contrast, macro
from par_budget_study import (
    MAX_ANSWER_TOKENS,
    PROBE_K,
    Passage,
    budget_eligible,
    evidence_for,
    load_records,
    proposal_matched,
)
from par_query_provenance import match_source
from rag_env.scoring import exact_match, token_f1
from run_par_native_study import MAX_ANSWER_CHARS

QUOTA_NUMERATORS = (1, 2, 3)
QUOTA_DENOMINATOR = 3
N_RANDOM = 256
RANDOM_SEED = 7327
LEXICAL_TIE_SEED = 7627
BOOT_SEED = 0
COST_KEYS = ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")


def validate(records, predictions, outcomes):
    if not records or records.keys() != predictions.keys():
        raise ValueError("First-answer checkpoints and full seed predictions must cover the same questions")

    datasets, strata = defaultdict(list), defaultdict(list)
    lexical = set()
    for qid, record in sorted(records.items()):
        pred = predictions[qid]
        if record["error"] or any(record[k] != pred[k] for k in ("question", "answer", "usage")):
            raise ValueError(f"{qid}: invalid first-answer checkpoint")
        gold = pred["golden_answers"]
        if pred["em"] != exact_match(record["answer"], gold) or not math.isclose(
            pred["f1"], token_f1(record["answer"], gold), abs_tol=1e-12
        ):
            raise ValueError(f"{qid}: first-answer score does not match the evaluator")
        native = [row["logprob"] for row in record["answer_token_scores"]]
        if record["answer"]:
            if (not native or any(not math.isfinite(x) or x > 0 for x in native)
                    or not math.isclose(mean(native), record["mean_logprob"], abs_tol=1e-12)):
                raise ValueError(f"{qid}: missing or inconsistent generation-time confidence")
        elif native or record["mean_logprob"] is not None:
            raise ValueError(f"{qid}: an empty answer cannot have answer-token confidence")
        dataset = pred["dataset"]
        datasets[dataset].append(qid)
        if budget_eligible(record):
            strata[dataset, record["forced"]].append(qid)
            if not evidence_for(record).grounded(record["answer"]):
                lexical.add(qid)

    eligible = {qid for group in strata.values() for qid in group}
    if outcomes.keys() != eligible:
        raise ValueError(f"Review outcomes must cover all eligible questions ({len(outcomes)}/{len(eligible)})")
    for qid, row in outcomes.items():
        if (row["mode"] != "probe" or row["llm_calls"] != 1 or row["retrieval_calls"] != 1
                or len(row["passages"]) != PROBE_K or row["prompt_tokens"] <= 0
                or not 0 <= row["generated_tokens"] <= MAX_ANSWER_TOKENS):
            raise ValueError(f"{qid}: missing review or cost outside the matched protocol")
        record = records[qid]
        probe = [Passage(**passage) for passage in row["passages"]]
        matched = proposal_matched(row["proposal"], evidence_for(record, probe))
        answer = (row["proposal"] if matched else record["answer"]).strip()[:MAX_ANSWER_CHARS]
        if row["proposal_matched"] != matched or row["answer"] != answer:
            raise ValueError(f"{qid}: final answer differs from the shared acceptance rule")
    return datasets, strata, lexical


def scale_quota(full: int, numerator: int) -> int:
    """Round the fraction of the stratum's full lexical quota to the nearest integer."""
    return (full * numerator + QUOTA_DENOMINATOR // 2) // QUOTA_DENOMINATOR


def order_mismatches(group, lexical):
    return sorted(
        (qid for qid in group if qid in lexical),
        key=lambda qid: hashlib.sha256(f"{LEXICAL_TIE_SEED}/{qid}".encode()).digest(),
    )


def describe_random(values):
    return {
        "mean": float(np.mean(values)),
        "allocation_range95": [float(x) for x in np.quantile(values, (0.025, 0.975))],
    }


def analyze(records, predictions, outcomes) -> tuple[dict, list[dict]]:
    datasets, strata, lexical = validate(records, predictions, outcomes)
    n = len(records)
    first_f1 = {qid: row["f1"] for qid, row in predictions.items()}
    first_em = {qid: row["em"] for qid, row in predictions.items()}
    seed_costs = {key: sum(row["usage"][key] for row in records.values()) for key in COST_KEYS}
    seed_macro_f1, seed_macro_em = macro(first_f1, datasets), macro(first_em, datasets)
    f1_change = dict.fromkeys(records, 0.0)
    em_fix = dict.fromkeys(records, 0)
    em_break = dict.fromkeys(records, 0)
    for qid, row in outcomes.items():
        gold = predictions[qid]["golden_answers"]
        f1_change[qid] = token_f1(row["answer"], gold) - first_f1[qid]
        revised_em = exact_match(row["answer"], gold)
        em_fix[qid] = int(revised_em > first_em[qid])
        em_break[qid] = int(revised_em < first_em[qid])

    sources = {qid: match_source(records[qid]) for qid in outcomes}
    source_summary = {}
    for source, count in sorted(Counter(sources.values()).items()):
        cases = [qid for qid, value in sources.items() if value == source]
        source_summary[source] = {"count": count, "first_em_correct": sum(first_em[qid] for qid in cases),
                                  "fixes": sum(em_fix[qid] for qid in cases),
                                  "breaks": sum(em_break[qid] for qid in cases),
                                  "mean_f1_change": mean(f1_change[qid] for qid in cases)}

    permutations = np.random.RandomState(RANDOM_SEED)
    ordered_strata = []
    for (dataset, forced), group in sorted(strata.items()):
        confidence_order = sorted(group, key=lambda qid: (records[qid]["mean_logprob"], qid))
        ordered_strata.append({
            "dataset": dataset,
            "forced": forced,
            "group": group,
            "mismatches": order_mismatches(group, lexical),
            "confidence": confidence_order,
            "lexical_confidence": sorted(confidence_order, key=lambda qid: qid not in lexical),
            "query_provenance_confidence": sorted(confidence_order, key=lambda qid: sources[qid] not in {
                "unmatched", "answer_bearing_queries_only",
            }),
            "random_orders": np.stack([permutations.permutation(len(group)) for _ in range(N_RANDOM)]),
        })

    def policy(weights):
        effect = {qid: f1_change[qid] * weights.get(qid, 0) for qid in records}
        em_effect = {qid: (em_fix[qid] - em_break[qid]) * weights.get(qid, 0) for qid in records}
        cost = {key: sum(weight * outcomes[qid][key] for qid, weight in weights.items())
                for key in COST_KEYS}
        reviewed = sum(weights.values())
        return effect, {
            "reviewed": reviewed,
            "review_rate": reviewed / n,
            "macro_f1": seed_macro_f1 + macro(effect, datasets),
            "macro_em": seed_macro_em + macro(em_effect, datasets),
            "delta_macro_f1": macro(effect, datasets),
            "delta_macro_em": macro(em_effect, datasets),
            "em_fixes": sum(weight * em_fix[qid] for qid, weight in weights.items()),
            "em_breaks": sum(weight * em_break[qid] for qid, weight in weights.items()),
            "total_review_costs": cost,
            "mean_review_costs": {key: cost[key] / n for key in COST_KEYS},
            "mean_end_to_end_costs": {key: (seed_costs[key] + cost[key]) / n for key in COST_KEYS},
        }

    results = {"num_questions": n, "eligible": len(outcomes),
               "seed_macro_f1": seed_macro_f1, "seed_macro_em": seed_macro_em,
               "seed_mean_costs": {key: value / n for key, value in seed_costs.items()},
               "num_random_allocations": N_RANDOM, "random_seed": RANDOM_SEED,
               "lexical_tie_seed": LEXICAL_TIE_SEED, "bootstrap_draws": N_BOOT,
               "match_sources": source_summary, "levels": []}
    allocations = []
    for numerator in QUOTA_NUMERATORS:
        deterministic_gates = ("lexical", "confidence", "lexical_confidence", "query_provenance_confidence")
        selected = {gate: {} for gate in deterministic_gates}
        random_weights = {}
        draw_values = defaultdict(lambda: np.zeros(N_RANDOM))
        groups = []
        for stratum in ordered_strata:
            dataset, group = stratum["dataset"], stratum["group"]
            quota = scale_quota(len(stratum["mismatches"]), numerator)
            groups.append({"dataset": dataset, "forced": stratum["forced"],
                           "eligible": len(group), "quota": quota})
            selected["lexical"].update(dict.fromkeys(stratum["mismatches"][:quota], 1))
            for gate in deterministic_gates[1:]:
                selected[gate].update(dict.fromkeys(stratum[gate][:quota], 1))
            if quota == 0:
                continue
            random_weights.update(dict.fromkeys(group, quota / len(group)))
            picks = stratum["random_orders"][:, :quota]
            metric_values = {
                "delta_macro_f1": [f1_change[qid] / (len(datasets) * len(datasets[dataset])) for qid in group],
                "em_fixes": [em_fix[qid] for qid in group],
                "em_breaks": [em_break[qid] for qid in group],
                **{f"{key}_per_question": [outcomes[qid][key] / n for qid in group] for key in COST_KEYS},
            }
            for key, values in metric_values.items():
                draw_values[key] += np.asarray(values)[picks].sum(axis=1)

        if numerator == QUOTA_DENOMINATOR and selected["lexical"] != selected["lexical_confidence"]:
            raise ValueError("The full quota must select the same lexical mismatches with either tie order")

        effects, policies = {}, {}
        for name, weights in {**selected, "random_expected": random_weights}.items():
            effects[name], policies[name] = policy(weights)
        quota_total = sum(group["quota"] for group in groups)
        for name, row in policies.items():
            if (not math.isclose(row["reviewed"], quota_total, abs_tol=1e-8)
                    or any(not math.isclose(row["total_review_costs"][k], quota_total, abs_tol=1e-8)
                           for k in ("llm_calls", "retrieval_calls"))):
                raise ValueError(f"{name}: allocations differ in review call counts")
            row["reviewed"] = quota_total
            for key in ("llm_calls", "retrieval_calls"):
                row["total_review_costs"][key] = quota_total

        for name, effect in effects.items():
            policies[name]["paired_change"] = contrast(
                [(1.0, effect)], datasets, np.random.RandomState(BOOT_SEED)
            )
        differences = {}
        for left, right in (("lexical", "confidence"), ("lexical", "random_expected"),
                            ("confidence", "random_expected"),
                            ("lexical_confidence", "confidence"), ("lexical_confidence", "lexical"),
                            ("query_provenance_confidence", "confidence"),
                            ("query_provenance_confidence", "lexical_confidence")):
            terms = [(1.0, effects[left]), (-1.0, effects[right])]
            differences[f"{left}_minus_{right}"] = contrast(terms, datasets, np.random.RandomState(BOOT_SEED))
        # Allocation variability uses question outcomes held fixed; bootstrap intervals resample questions.
        random_draws = {key: describe_random(draw_values[key]) for key in (
            "delta_macro_f1", "em_fixes", "em_breaks", *(f"{key}_per_question" for key in COST_KEYS),
        )}
        random_draws["lexical_minus_random_delta_macro_f1"] = describe_random(
            policies["lexical"]["delta_macro_f1"] - draw_values["delta_macro_f1"]
        )
        fraction = f"{numerator}/{QUOTA_DENOMINATOR}"
        allocations.append({"fraction": fraction, "strata": groups,
                            **{gate: sorted(qids) for gate, qids in selected.items()}})
        results["levels"].append({"fraction": fraction, "strata": groups, "policies": policies,
                                  "lexical_confidence_overlap": len(selected["lexical"].keys() & selected["confidence"].keys()),
                                  "contrasts": differences, "random_draws": random_draws})
    return results, allocations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--previous-predictions", type=Path)
    args = parser.parse_args()

    records = load_records(args.run / "checkpoints.jsonl")
    predictions = load_records(args.run / "predictions.jsonl")
    outcomes = load_records(args.run / "outcomes.jsonl")
    results, allocations = analyze(records, predictions, outcomes)
    if args.previous_predictions:
        previous = load_records(args.previous_predictions)
        if previous.keys() != predictions.keys() or any(
            row["question"] != previous[qid]["question"] for qid, row in predictions.items()
        ):
            raise ValueError("Previous predictions must cover the same questions")
        results["different_first_answers_vs_previous_seed"] = sum(
            row["answer"] != previous[qid]["answer"] for qid, row in predictions.items()
        )
    for name, data in (("allocations.json", allocations), ("analysis.json", results)):
        with tempfile.NamedTemporaryFile(mode="w", dir=args.run, prefix=f".{name}.", encoding="utf-8", delete=False) as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
        Path(stream.name).replace(args.run / name)
    print(json.dumps({"questions": results["num_questions"], "eligible": results["eligible"],
                      "first_macro_f1": results["seed_macro_f1"], "levels": [
                          {"fraction": row["fraction"], "reviews": row["policies"]["lexical"]["reviewed"],
                           **row["contrasts"]} for row in results["levels"]]}, indent=2))


if __name__ == "__main__":
    main()
