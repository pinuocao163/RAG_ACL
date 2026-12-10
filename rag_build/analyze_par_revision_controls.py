"""Recompute three review actions, the related-history control and the run comparison."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean

from analyze_par_budget_interventions import paired_effects, read, score_answers
from analyze_par_matched_budgets import MODEL_DIRS
from analyze_par_native_study import COST_KEYS
from analyze_par_question_only import includes, passage_fields
from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY
from par_budget_study import evidence_for, load_records, proposal_matched
from rag_env.scoring import exact_match, token_f1
from run_par_evidence_ablation import sha256_file, unique_passages
from run_par_frozen_e2e_bridge import POLICIES, paths as bridge_paths
from run_par_native_study import MAX_ANSWER_CHARS
from run_par_related_history_control import ARMS, MAX_PROMPT_GAP, accepted_ids, read_plan

STATE_GROUPS = ("zero_unmatched", "zero_matched", "searched_unmatched", "searched_matched")
REVIEW_ACTIONS = ("reread", "retrieve")


def datasets(predictions, ids):
    groups = defaultdict(list)
    for q in sorted(ids):
        groups[predictions[q]["dataset"]].append(q)
    return dict(sorted(groups.items()))


def action_counts(ids, scores, raw):
    return {"em_fixes": sum(scores[q]["em_fix"] for q in ids), "em_breaks": sum(scores[q]["em_break"] for q in ids),
            "costs": {key: sum(raw[q][key] for q in ids) for key in COST_KEYS}}


def analyze_actions(native, runs):
    allocation = read(runs / "submission/allocations.json")["10"]
    result = {}
    for key, folder in MODEL_DIRS.items():
        base = native / folder
        checkpoints = load_records(base / "checkpoints.jsonl")
        predictions = load_records(base / "predictions.jsonl")
        raw = {"reread": load_records(runs / "evidence_ablation" / folder / "no_probe.jsonl"),
               "retrieve": load_records(runs / "query_only" / folder / "question_only.jsonl")}
        chosen = sorted(allocation[key][ANSWER_QUERY]["lexical"])
        eligible = raw["reread"].keys()
        if (raw["retrieve"].keys() != eligible or len(set(chosen)) != 313 or not set(chosen) <= eligible):
            raise ValueError(f"Incomplete or incompatible review-action cache for {key}")
        state = {}
        scored = {name: score_answers(predictions, rows) for name, rows in raw.items()}
        for q in sorted(eligible):
            rec = checkpoints[q]
            depth = "searched" if rec["usage"]["retrieval_calls"] else "zero"
            match = "matched" if evidence_for(rec).grounded(rec["answer"]) else "unmatched"
            state[q] = f"{depth}_{match}"
        overall_effects = {}
        groups = {}
        for group in ("all", *STATE_GROUPS):
            picked = [q for q in chosen if group == "all" or state[q] == group]
            population = [q for q in sorted(eligible) if group == "all" or state[q] == group]
            group_rows = {"eligible": len(population), "selected": len(picked), "fixed": {}, "all_eligible": {}}
            population_effects = {action: {q: scored[action][q]["f1"] for q in population} for action in REVIEW_ACTIONS}
            population_effects["retrieve_minus_reread"] = {
                q: population_effects["retrieve"][q] - population_effects["reread"][q] for q in population}
            # Conditional effects use the datasets represented in the subgroup.
            if population:
                group_rows["all_eligible"] = paired_effects(population_effects, datasets(predictions, population))
            for action in REVIEW_ACTIONS:
                group_rows["fixed"][action] = action_counts(picked, scored[action], raw[action])
            for action, by_q in population_effects.items():
                overall_effects[group, action] = {q: by_q[q] for q in picked}
            groups[group] = group_rows
        routed = {q: "retrieve" if state[q].startswith("zero_") else "reread" for q in chosen}
        depth_gains = {q: scored[action][q]["f1"] for q, action in routed.items()}
        overall_effects["depth_rule", "gain"] = depth_gains
        overall_effects["depth_rule", "minus_retrieve"] = {q: x - scored["retrieve"][q]["f1"] for q, x in depth_gains.items()}
        bands = paired_effects(overall_effects, datasets(predictions, predictions))
        for group, row in groups.items():
            for action in REVIEW_ACTIONS:
                row["fixed"][action]["delta_macro_f1"] = bands[group, action]
            row["fixed"]["retrieve_minus_reread"] = bands[group, "retrieve_minus_reread"]
        overall = groups["all"]["fixed"]
        if any(overall[action]["costs"]["llm_calls"] != 313 or
               overall[action]["costs"]["retrieval_calls"] != expected
               for action, expected in zip(REVIEW_ACTIONS, (0, 313), strict=True)):
            raise ValueError(f"Unexpected raw action costs for {key}")
        depth_rule = {"delta_macro_f1": bands["depth_rule", "gain"],
                      "minus_retrieve": bands["depth_rule", "minus_retrieve"],
                      "em_fixes": sum(scored[action][q]["em_fix"] for q, action in routed.items()),
                      "em_breaks": sum(scored[action][q]["em_break"] for q, action in routed.items()),
                      "costs": {name: sum(raw[action][q][name] for q, action in routed.items()) for name in COST_KEYS}}
        result[key] = {"questions": len(predictions), "groups": groups, "selected_ids": chosen, "depth_rule": depth_rule}
    return result


def analyze_related(native, runs):
    output = runs / "related_history_control"
    if not all((output / f"review_{model}.jsonl").is_file() for model in MODEL_DIRS):
        return None
    plan, checkpoints, predictions = read_plan(native, runs, output)
    ids = accepted_ids(output)
    if not ids:
        raise ValueError("No history pairs passed the audit")
    related = load_records(output / "related_histories.jsonl")
    audit = load_records(output / "audit.jsonl")
    effects, reviewers = {}, {}
    for q in ids:
        original = unique_passages(checkpoints[q]["passages"])
        replacement = related[q]
        expected_slots = plan["target_slots"][q]
        changed = [i for i, (a, b) in enumerate(zip(original, replacement["passages"], strict=True)) if a["pid"] != b["pid"]]
        if changed != expected_slots or includes(passage_fields(replacement["passages"]), predictions[q]["golden_answers"]):
            raise ValueError(f"{q}: related arm violates the evidence intervention")
    expected = {f"{q}/{arm}" for q in ids for arm in ARMS}
    for model in MODEL_DIRS:
        raw = load_records(output / f"review_{model}.jsonl")
        if raw.keys() != expected:
            raise ValueError(f"Incomplete related-control reviews for {model}")
        rows = {}
        for arm in ARMS:
            parsed = {}
            for q in ids:
                row = raw[f"{q}/{arm}"]
                before = checkpoints[q]
                history = before["passages"] if arm == "original" else related[q]["passages"]
                evidence = evidence_for({**before, "passages": history})
                matched = proposal_matched(row["proposal"], evidence)
                lengths = related[q]["prompt_lengths"][model]
                if (matched != row["proposal_matched"] or row["answer"] !=
                        (row["proposal"] if matched else before["answer"]).strip()[:MAX_ANSWER_CHARS] or
                        row["prompt_tokens"] != lengths[arm] or
                        abs(lengths[arm] - lengths["original"]) > MAX_PROMPT_GAP * lengths["original"]):
                    raise ValueError(f"{q}: review does not match the frozen {arm} intervention")
                parsed[q] = row
            score = score_answers(predictions, parsed)
            effects[model, arm] = {q: score[q]["f1"] for q in ids}
            effects[model, arm, "raw"] = {q: token_f1(parsed[q]["proposal"], predictions[q]["golden_answers"]) - predictions[q]["f1"] for q in ids}
            rows[arm] = {"em_fixes": sum(score[q]["em_fix"] for q in ids),
                         "raw_em_fixes": sum(int(exact_match(parsed[q]["proposal"], predictions[q]["golden_answers"])) for q in ids),
                         "mean_prompt_tokens": fmean(parsed[q]["prompt_tokens"] for q in ids)}
        effects[model, "contrast"] = {q: effects[model, "original"][q] - effects[model, "related"][q] for q in ids}
        effects[model, "contrast", "raw"] = {q: effects[model, "original", "raw"][q] - effects[model, "related", "raw"][q] for q in ids}
        reviewers[model] = rows
    bands = paired_effects(effects, datasets(predictions, ids))
    pooled = paired_effects({key: values for key, values in effects.items() if key[-1] == "raw"}, {"all": ids})
    for model, rows in reviewers.items():
        for arm in (*ARMS, "contrast"):
            rows[arm] = {**rows.get(arm, {}), "accepted_macro_f1": bands[model, arm],
                         "raw_macro_f1": bands[model, arm, "raw"],
                         "raw_pooled_f1": pooled[model, arm, "raw"]}
    return {"population": plan["source_questions"], "alias_histories": plan["candidate_questions"],
            "constructed_pairs": len(related), "audited_pairs": len(ids), "ids": ids,
            "audit_labels": {arm: dict(sorted(Counter(row["label"] for row in audit.values() if row["arm"] == arm).items())) for arm in ARMS},
            "dataset_counts": {d: len(qs) for d, qs in datasets(predictions, ids).items()},
            "mean_replaced": fmean(len(related[q]["replacements"]) for q in ids),
            "mean_question_query_rank": fmean(s["question_query_rank"] for q in ids for s in related[q]["replacements"]),
            "reviewers": reviewers}


def run_contrast(checkpoints, predictions, reviews, question_ids):
    pre, post = POLICIES
    gains, meta = {}, {}
    for policy, rows in reviews.items():
        scored = score_answers(predictions, rows)
        gains[policy] = {q: score["f1"] for q, score in scored.items()}
        meta[policy] = {"selected": len(rows), "em_fixes": sum(s["em_fix"] for s in scored.values()),
                        "em_breaks": sum(s["em_break"] for s in scored.values())}
    if any(len(review) != 50 for review in reviews.values()):
        raise ValueError("The repeated-run bridge requires a 50-call budget per policy")
    delta = {q: gains[post].get(q, 0) - gains[pre].get(q, 0) for q in question_ids}
    zero = {q for q in question_ids if not checkpoints[q]["usage"]["retrieval_calls"]}
    same = reviews[pre].keys() & reviews[post].keys()
    bands = paired_effects({**gains, "contrast": delta,
                            "zero_depth_contribution": {q: x for q, x in delta.items() if q in zero},
                            "searched_contribution": {q: x for q, x in delta.items() if q not in zero},
                            "shared_contribution": {q: x for q, x in delta.items() if q in same}},
                           datasets(predictions, question_ids))
    for policy in POLICIES:
        meta[policy]["delta_macro_f1"] = bands[policy]
    return {"policies": meta, "selected_in_both": len(same), "zero_depth": len(zero),
            **{name: bands[name] for name in ("contrast", "zero_depth_contribution", "searched_contribution", "shared_contribution")}}


def analyze_run_bridge(runs):
    repeated = runs / "repeated_e2e_runs"
    plan = read(repeated / "protocol.json")
    ids = plan["question_ids"]
    fresh = {}
    for entry in plan["runs"]:
        run_id = entry["run_id"]
        directory = repeated / run_id
        selection = read(directory / "selections.json")
        reviews = {policy: load_records(directory / f"reviews_{policy}.jsonl") for policy in POLICIES}
        if any(set(selection[p]) != reviews[p].keys() for p in POLICIES):
            raise ValueError(f"{run_id}: reviews do not match the recorded allocation")
        fresh[run_id] = run_contrast(load_records(directory / "checkpoints.jsonl"), load_records(directory / "predictions.jsonl"), reviews, ids)
    summary = {key: fmean(run[key]["estimate"] for run in fresh.values()) for key in
               ("contrast", "zero_depth_contribution", "searched_contribution", "shared_contribution")}
    pooled_ids = set(read(runs / "reasoning_review_2048/protocol.json")["question_ids"])
    pooled_ids.update(read(runs / "fresh_cascade_eval/protocol.json")["question_ids"])
    result = {"questions": len(ids), "ids_in_frozen_pool": len(pooled_ids.intersection(ids)),
              "fresh_runs": fresh, "mean_fresh_contrasts": summary}
    output = runs / "frozen_e2e_bridge"
    if all((output / f"reviews_{policy}.jsonl").is_file() for policy in POLICIES):
        files = bridge_paths(runs)
        protocol = read(output / "protocol.json")
        if protocol["question_ids"] != ids or any(sha256_file(path) != protocol["sha256"][key] for key, path in files.items()):
            raise ValueError("Frozen bridge protocol does not match the repeated run inputs")
        frozen = {p: load_records(output / f"reviews_{p}.jsonl") for p in POLICIES}
        if any(set(protocol["selections"][p]) != frozen[p].keys() for p in POLICIES):
            raise ValueError("Bridge reviews do not match locked allocations")
        result["frozen_same_ids"] = run_contrast(load_records(files["checkpoints"]), load_records(files["predictions"]), frozen, ids)
    return result


def analyze(native, runs):
    return {"three_actions": analyze_actions(native, runs), "related_history": analyze_related(native, runs),
            "run_bridge": analyze_run_bridge(runs)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    write_json(args.output / "analysis.json", analyze(args.native, args.runs))
    print(args.output / "analysis.json", flush=True)


if __name__ == "__main__":
    main()
