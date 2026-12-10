"""Evaluate Keep, Reread and Retrieve on independent trained Search-R1 states."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean

from analyze_par_action_factorial import REREAD_LEX, RETRIEVE_LEX, RETRIEVE_OLD, score_arms
from analyze_par_budget_interventions import paired_effects, read
from analyze_par_cascade_replay import check_disjoint
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import load_questions
from par_budget_study import load_records
from run_par_action_validation import PRIMARY, allocations, input_groups
from run_par_search_r1_validation import MODEL, N_INDEPENDENT, REVISION, SHORT_ANSWER_EXAMPLE

ARMS = {"reread": REREAD_LEX, "retrieve": RETRIEVE_LEX}
DEPTHS = ("zero", "one", "multiple")


def row_stats(predictions, scores, rows, active, population):
    active = sorted(active)
    strata = datasets(predictions, population)
    keep = {q: predictions[q]["f1"] for q in population}
    vectors = {arm: {q: scores[key][q]["f1"] for q in active} for arm, key in ARMS.items()}
    vectors["retrieve_minus_reread"] = {q: vectors["retrieve"][q] - vectors["reread"][q] for q in active}
    paired = paired_effects(vectors, strata)
    keep_f1 = fmean(fmean(keep[q] for q in qs) for qs in strata.values())
    report = {
        "n": len(population), "reviewed": len(active), "dataset_counts": {d: len(qs) for d, qs in strata.items()},
        "keep": {"f1": keep_f1, "fixes": 0, "breaks": 0},
        "retrieve_minus_reread": paired["retrieve_minus_reread"],
    }
    for arm, key in ARMS.items():
        report[arm] = {
            "f1": keep_f1 + paired[arm]["estimate"],
            "minus_keep": paired[arm],
            "fixes": sum(scores[key][q]["em_fix"] for q in active),
            "breaks": sum(scores[key][q]["em_break"] for q in active),
            "incremental_retrievals": sum(rows[arm][q]["retrieval_calls"] for q in active),
            "incremental_prompt_tokens": sum(rows[arm][q]["prompt_tokens"] for q in active),
            "incremental_generated_tokens": sum(rows[arm][q]["generated_tokens"] for q in active),
        }
    return report


def analyze(source, split, previous):
    distinct = check_disjoint(previous, split)
    plan = read(source / "protocol.json")
    if (plan["split_manifest_sha256"] != distinct["manifest_sha256"] or plan["questions"] != N_INDEPENDENT
            or not plan["all_eligible"] or plan["search_instruction"] != SHORT_ANSWER_EXAMPLE
            or plan["generating_checkpoint"] != MODEL or plan["revision"] != REVISION):
        raise ValueError("The independent Search-R1 protocol changed")
    checkpoint = load_records(source / "checkpoints.jsonl")
    predictions = load_records(source / "predictions.jsonl")
    expected = {q["qid"]: q for q in load_questions(split)}
    if sorted(expected) != plan["ids"] or checkpoint.keys() != expected.keys() or predictions.keys() != expected.keys():
        raise ValueError("The frozen question, checkpoint and prediction manifests differ")
    if any(any(predictions[q][key] != row[key] for key in ("question", "dataset", "golden_answers"))
           for q, row in expected.items()):
        raise ValueError("Recorded questions or answer keys differ from the split")
    raw = {arm: load_records(source / f"{arm}.jsonl") for arm in ARMS}
    chosen = allocations(checkpoint, predictions, all_eligible=True)
    eligible = input_groups(checkpoint)
    if read(source / "allocations.json") != chosen or any(rows.keys() != eligible.keys() for rows in raw.values()):
        raise ValueError("Both review actions must cover every eligible state")
    scores, added, shared = score_arms(checkpoint, predictions, raw["reread"], raw["retrieve"])
    session = read(source / "review_session.json")
    if len(eligible) * 2 != session["action_rows"] or len(eligible) * 2 - shared != session["distinct_prompts"]:
        raise ValueError("Review session counts disagree with the prompt reuse record")
    blocks = {label: set() for label in ("all", *DEPTHS, "prior_unmatched", "prior_matched")}
    blocks["all"] = set(eligible)
    for q, label in eligible.items():
        calls = checkpoint[q]["usage"]["retrieval_calls"]
        depth = "zero" if not calls else "one" if calls == 1 else "multiple"
        blocks[depth].add(q)
        if calls:
            blocks["prior_unmatched" if label == PRIMARY else "prior_matched"].add(q)
    selected = set(chosen["lexical"])
    report = {name: row_stats(predictions, scores, raw, block, block) for name, block in blocks.items() if block}
    if primary := blocks["prior_unmatched"]:
        components = {
            "same_history_guard": {q: scores[RETRIEVE_OLD][q]["f1"] - scores[REREAD_LEX][q]["f1"] for q in primary},
            "expanded_guard": {q: scores[RETRIEVE_LEX][q]["f1"] - scores[RETRIEVE_OLD][q]["f1"] for q in primary},
        }
        report["prior_unmatched"]["acceptance_replay"] = paired_effects(components, datasets(predictions, primary))
    fixed = row_stats(predictions, scores, raw, selected, set(predictions))
    fixed["by_depth_contribution"] = {
        name: {"n": len(selected & blocks[name]),
               "delta": row_stats(predictions, scores, raw, selected & blocks[name],
                                  set(predictions))["retrieve_minus_reread"]}
        for name in DEPTHS
    }
    if abs(sum(row["delta"]["estimate"] for row in fixed["by_depth_contribution"].values())
           - fixed["retrieve_minus_reread"]["estimate"]) > 1e-10:
        raise ValueError("Fixed-allocation effects must decompose by depth")
    return {"questions": len(predictions), "eligible": len(eligible), "disjoint": distinct,
            "depths_before_filter": dict(sorted(Counter(str(s["usage"]["retrieval_calls"]) for s in checkpoint.values()).items())),
            "groups": report, "fixed": fixed, "identical_review_prompts": shared,
            "new_passage_counts": added}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("split", type=Path)
    parser.add_argument("--previous", action="append", nargs=2, required=True, metavar=("NAME", "PATH"))
    args = parser.parse_args()
    result = analyze(args.source, args.split, {name: Path(path) for name, path in args.previous})
    path = args.source / "analysis.json"
    write_json(path, result)
    print(path, flush=True)


if __name__ == "__main__":
    main()
