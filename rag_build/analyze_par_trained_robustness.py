"""Replay trained-agent acceptance, subgroup contrasts and capped review policies."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from analyze_par_action_factorial import REREAD_LEX, RETRIEVE_LEX, score_arms
from analyze_par_budget_interventions import paired_effects, read, score_answers
from analyze_par_matched_budgets import LEXICAL_TIE_SEED, apportion
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from analyze_par_trained_actions import ARMS, row_stats
from par_budget_study import evidence_for, load_records, normalize, proposal_matched
from rag_env import Passage
from run_par_action_validation import PRIMARY, allocations, input_groups
from run_par_native_study import MAX_ANSWER_CHARS


def replay_acceptance(states, predictions, reviews, ids):
    arms = {arm: {rule: {} for rule in ("proposal", "permissive", "history", "expanded")} for arm in ARMS}
    for q in ids:
        draft = states[q]["answer"]
        historical = evidence_for(states[q])
        expanded = evidence_for(states[q], [Passage(**p) for p in reviews["retrieve"][q]["passages"]])
        for arm, rules in arms.items():
            review = reviews[arm][q]
            proposal = review["proposal"].strip()[:MAX_ANSWER_CHARS]
            substantive = normalize(proposal) not in {"", "unknown"}
            allowed = (substantive, substantive, proposal_matched(proposal, historical), proposal_matched(proposal, expanded))
            for (rule, records), accept in zip(rules.items(), allowed, strict=True):
                fallback = "" if rule == "proposal" else draft
                records[q] = {**review, "proposal_matched": accept, "answer": proposal if accept else fallback}
            actual_rule = "history" if arm == "reread" else "expanded"
            actual = rules[actual_rule][q]
            if any(actual[key] != review[key] for key in ("answer", "proposal_matched")):
                raise ValueError(f"Acceptance replay changed the archived answer for {q}")
    strata = datasets(predictions, ids)
    base = fmean(fmean(predictions[q]["f1"] for q in group) for group in strata.values())
    scored = {arm: {rule: score_answers(predictions, rows) for rule, rows in rules.items()}
              for arm, rules in arms.items()}
    gain = {f"{arm}_{rule}": {q: row["f1"] for q, row in rows.items()}
            for arm, rules in scored.items() for rule, rows in rules.items()}
    pairs = {rule: (f"retrieve_{rule}", f"reread_{rule}") for rule in arms["reread"]}
    pairs.update({"actual": ("retrieve_expanded", "reread_history"),
                  "expand_reread": ("reread_expanded", "reread_history"),
                  "expand_retrieve": ("retrieve_expanded", "retrieve_history")})
    deltas = {rule: {q: gain[a][q] - gain[b][q] for q in ids} for rule, (a, b) in pairs.items()}
    estimates = paired_effects({**gain, **deltas}, strata)
    def arm_summary(arm, rule, rows):
        effect = estimates[f"{arm}_{rule}"]
        return {"f1": base + effect["estimate"], "minus_keep": effect,
                **{key: sum(row[key] for row in rows.values())
                   for key in ("em_fix", "em_break", "accepted", "wrong_repeat", "wrong_fallback")}}
    return {"n": len(ids), "keep_f1": base, "contrasts": {k: estimates[k] for k in pairs},
            "outcomes": {rule: {arm: arm_summary(arm, rule, arm_rules[rule]) for arm, arm_rules in scored.items()}
                         for rule in arms["reread"]}}


def match_difference(predictions, scores, matched, unmatched):
    groups = {label: datasets(predictions, ids) for label, ids in (("matched", matched), ("unmatched", unmatched))}
    if groups["matched"].keys() != groups["unmatched"].keys():
        raise ValueError("Both match strata must cover the same datasets for the macro interaction")
    strata = {(label, dataset): questions for label, partition in groups.items() for dataset, questions in partition.items()}
    relative = {"minus_reread": REREAD_LEX, "minus_keep": None}
    effects = {name: {q: scores[RETRIEVE_LEX][q]["f1"] - (scores[arm][q]["f1"] if arm else 0.0)
                      for q in (*matched, *unmatched)} for name, arm in relative.items()}
    interaction = {name: {q: 2 * effect[q] * (1 if q in unmatched else -1) for q in effect}
                   for name, effect in effects.items()}
    by_dataset = {}
    for dataset in groups["matched"]:
        counts = {label: len(group[dataset]) for label, group in groups.items()}
        deltas = {label: {name: fmean(effect[q] for q in group[dataset]) for name, effect in effects.items()}
                  for label, group in groups.items()}
        by_dataset[dataset] = {"counts": counts, "deltas": deltas, "macro_contribution": {
            name: (deltas["unmatched"][name] - deltas["matched"][name]) / len(groups["matched"]) for name in relative}}
    return {"contrasts": paired_effects(interaction, strata), "datasets": by_dataset}


def review_policies(states, predictions, groups):
    """Rank at the first-answer stop using depth, match and the fixed lexical tie hash."""
    depth = {q: states[q]["usage"]["retrieval_calls"] for q in groups}
    matched = {q: groups[q].endswith("_matched") for q in groups}
    tie = {q: (hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest(), q) for q in groups}
    chosen = allocations(states, predictions, all_eligible=True)["lexical"]
    review_budget = Counter((predictions[q]["dataset"], states[q]["forced"]) for q in chosen)
    retrieval_budget = apportion((5 * len(states) + 50) // 100, review_budget)
    cells = defaultdict(list)
    for q in groups:
        cells[predictions[q]["dataset"], states[q]["forced"]].append(q)
    key = {
        "lexical": lambda q: (matched[q], tie[q]),
        "zero_first": lambda q: (depth[q] > 0, matched[q], tie[q]),
        "history": lambda q: (matched[q], depth[q] > 0, tie[q]),
    }
    policies = {"keep": {"reread": [], "retrieve": []}}
    for name, rank in key.items():
        picks = {"reread": [], "retrieve": []}
        for cell, seats in review_budget.items():
            ranked = sorted(cells[cell], key=rank)
            retr = ranked[:retrieval_budget[cell]]
            rest = ranked[retrieval_budget[cell]:]
            if name == "history":
                rest.sort(key=lambda q: (not depth[q], not matched[q], -depth[q], tie[q]))
            picks["retrieve"].extend(retr)
            picks["reread"].extend(rest[:seats - len(retr)])
        picks = {arm: sorted(ids) for arm, ids in picks.items()}
        if sum(map(len, picks.values())) != len(chosen) or len(picks["retrieve"]) != sum(retrieval_budget.values()):
            raise ValueError("The active review policies must use identical generation and retrieval quotas")
        policies[name] = picks
    if set(policies["lexical"]["reread"] + policies["lexical"]["retrieve"]) != set(chosen):
        raise ValueError("The matched-budget lexical baseline changed its review allocation")
    return policies


def policy_replay(states, predictions, groups, scores, reviews):
    policies = review_policies(states, predictions, groups)
    costs = ("prompt_tokens", "generated_tokens", "llm_calls", "retrieval_calls", "new_passages")
    results, deltas = {}, {}
    wrong = {q for q, row in predictions.items() if not row["em"]}
    strata = datasets(predictions, predictions)
    n = len(predictions)
    for name, picks in policies.items():
        active = [(q, arm) for arm, ids in picks.items() for q in ids]
        outcomes = {q: scores[ARMS[arm]][q] for q, arm in active}
        deltas[name] = {q: row["f1"] for q, row in outcomes.items()}
        counts = {key: sum(row[key] for row in outcomes.values()) for key in ("em_fix", "em_break")}
        results[name] = {"cost": {key: sum(reviews[arm][q][key] for q, arm in active) for key in costs},
                         "first_search_retrievals": sum(not states[q]["usage"]["retrieval_calls"] for q in picks["retrieve"]),
                         "fix_break": counts, "fix_rate": counts["em_fix"] / len(wrong),
                         "break_rate": counts["em_break"] / (n - len(wrong)), "ids": picks}
    comparisons = {name: {q: deltas["history"].get(q, 0.0) - deltas[name].get(q, 0.0) for q in predictions}
                   for name in ("lexical", "zero_first")}
    estimates = paired_effects({**deltas, **{f"history_minus_{k}": v for k, v in comparisons.items()}}, strata)
    return {"questions": n, "results": {k: {**v, "minus_keep": estimates[k]} for k, v in results.items()},
            "contrasts": {k: estimates[f"history_minus_{k}"] for k in comparisons}}


def restricted_cohort(predictions, scores, reviews, groups, selected, retained):
    primary = {q for q in retained if groups.get(q) == PRIMARY}
    return {"datasets": sorted({predictions[q]["dataset"] for q in retained}),
            "primary": row_stats(predictions, scores, reviews, primary, primary),
            "fixed": row_stats(predictions, scores, reviews, selected & retained, retained)}


def analyze(source, training=None):
    states = load_records(source / "checkpoints.jsonl")
    predictions = load_records(source / "predictions.jsonl")
    reviews = {arm: load_records(source / f"{arm}.jsonl") for arm in ARMS}
    scores, _, _ = score_arms(states, predictions, reviews["reread"], reviews["retrieve"])
    groups = input_groups(states)
    if states.keys() != predictions.keys() or any(rows.keys() != groups.keys() for rows in reviews.values()):
        raise ValueError("Review outcomes must cover exactly the eligible Search-R1 cohort")
    primary = {q for q, group in groups.items() if group == PRIMARY}
    matched = {q for q, group in groups.items() if group == "searched_matched"}
    selected = set(read(source / "allocations.json")["lexical"])
    no_training_benchmarks = {q for q, record in predictions.items() if record["dataset"] not in {"nq", "hotpotqa"}}
    report = {"acceptance": replay_acceptance(states, predictions, reviews, sorted(primary)),
              "match_interaction": match_difference(predictions, scores, matched, primary),
              "without_training_benchmarks": restricted_cohort(predictions, scores, reviews, groups, selected, no_training_benchmarks),
              "policy_replay": policy_replay(states, predictions, groups, scores, reviews)}
    if training is not None:
        report["training_overlap"] = training
        overlap = set(training["overlapping_ids"])
        if overlap:
            report["without_training_matches"] = restricted_cohort(predictions, scores, reviews, groups, selected, set(predictions) - overlap)
            report["without_training_benchmarks_and_matches"] = restricted_cohort(
                predictions, scores, reviews, groups, selected, no_training_benchmarks - overlap)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training-overlap", type=Path)
    args = parser.parse_args()
    report = analyze(args.source, read(args.training_overlap) if args.training_overlap else None)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, report)
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
