"""Replay candidate and returned answers for both short-review actions."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import median

from analyze_par_budget_interventions import paired_effects, read, score_answers
from analyze_par_matched_budgets import MODEL_DIRS
from analyze_par_native_study import COST_KEYS
from analyze_par_revision_controls import STATE_GROUPS, datasets
from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY
from evaluate import load_questions
from par_budget_study import evidence_for, load_records, normalize, proposal_matched
from prepare_par_confirmation import fingerprint
from rag_env import Passage
from rag_env.scoring import exact_match, normalize_answer, token_f1
from run_par_action_validation import PRIMARY, allocations, input_groups
from run_par_alias_history_audit import qualified
from run_par_native_study import MAX_ANSWER_CHARS
from run_par_related_history_control import ARMS, MAX_PROMPT_GAP, alias_signature, read_plan, unique_passages

REREAD_ANY = "reread_any"
REREAD_LEX = "reread_lexical"
RETRIEVE_ANY = "retrieve_any"
RETRIEVE_LEX = "retrieve_lexical"
RETRIEVE_OLD = "retrieve_history_only_acceptance"
CONTRASTS = {
    "candidate": {RETRIEVE_ANY: 1, REREAD_ANY: -1},
    "returned": {RETRIEVE_LEX: 1, REREAD_LEX: -1},
    "interaction": {RETRIEVE_LEX: 1, REREAD_LEX: -1, RETRIEVE_ANY: -1, REREAD_ANY: 1},
    "expanded_guard": {RETRIEVE_LEX: 1, RETRIEVE_OLD: -1},
    "same_history_guard": {RETRIEVE_OLD: 1, REREAD_LEX: -1},
}


def score_arms(checkpoints, predictions, reread, retrieve):
    if reread.keys() != retrieve.keys() or not reread.keys() <= checkpoints.keys():
        raise ValueError("The two actions must share all evaluated question IDs")
    for arm, rows in (("reread", reread), ("retrieve", retrieve)):
        for q, row in rows.items():
            if (not isinstance(row["proposal"], str) or row["llm_calls"] != 1 or
                    row["retrieval_calls"] != int(arm == "retrieve") or not 0 <= row["generated_tokens"] <= 32):
                raise ValueError(f"{q}: invalid short-review record in {arm}")
    older_guard = {}
    sizes = Counter()
    identical_inputs = 0
    for q, previous in reread.items():
        state, updated = checkpoints[q], retrieve[q]
        old = evidence_for(state)
        new = evidence_for(state, [Passage(p["pid"], p["title"], p["text"], p.get("score", 0.0))
                                   for p in updated["passages"]])
        for evidence, row in ((old, previous), (new, updated)):
            accepted = proposal_matched(row["proposal"], evidence)
            answer = (row["proposal"] if accepted else state["answer"]).strip()[:MAX_ANSWER_CHARS]
            if accepted != row["proposal_matched"] or answer != row["answer"]:
                raise ValueError(f"{q}: lexical replay disagrees with the archived return")
        accept_old = proposal_matched(updated["proposal"], old)
        older_guard[q] = {**updated, "proposal_matched": accept_old,
                          "answer": (updated["proposal"] if accept_old else state["answer"]).strip()[:MAX_ANSWER_CHARS]}
        added = len(new.passages) - len(old.passages)
        if updated.get("new_passages", added) != added:
            raise ValueError(f"{q}: incorrect number of distinct passages added")
        sizes[added] += 1
        if "prompt_key" in previous and previous["prompt_key"] == updated["prompt_key"]:
            fields = ("proposal", "prompt_tokens", "generated_tokens", "finish_reason")
            if any(previous[k] != updated[k] for k in fields):
                raise ValueError(f"{q}: an identical prompt has different decoded outputs")
            identical_inputs += 1
    return {REREAD_ANY: score_answers(predictions, reread, use_lexical=False),
            REREAD_LEX: score_answers(predictions, reread),
            RETRIEVE_ANY: score_answers(predictions, retrieve, use_lexical=False),
            RETRIEVE_LEX: score_answers(predictions, retrieve),
            RETRIEVE_OLD: score_answers(predictions, older_guard)}, {str(k): n for k, n in sorted(sizes.items())}, identical_inputs


def effect_vectors(scores, ids, outcome):
    values = {arm: {q: by_q[q][outcome] for q in ids} for arm, by_q in scores.items()}
    for name, contrast in CONTRASTS.items():
        values[name] = {q: sum(x * values[arm][q] for arm, x in contrast.items()) for q in ids}
    return values


def rate_intervals(predictions, scores, ids, first_correct):
    """Pool by question within initial EM status while retaining dataset resampling."""
    eligible = [q for q in ids if bool(predictions[q]["em"]) == first_correct]
    if not eligible:
        return {}
    strata = datasets(predictions, eligible)
    scale = {q: len(group) * len(strata) / len(eligible) for group in strata.values() for q in group}
    outcome = "em_break" if first_correct else "em_fix"
    effects = effect_vectors(scores, eligible, outcome)
    return paired_effects({k: {q: score * scale[q] for q, score in row.items()}
                           for k, row in effects.items()}, strata)


def arm_stats(predictions, scores, raw, ids, scale_ids):
    return {
        "n": len(ids),
        "correct_first": sum(bool(predictions[q]["em"]) for q in ids),
        "wrong_first": sum(not predictions[q]["em"] for q in ids),
        "f1": paired_effects(effect_vectors(scores, ids, "f1"), datasets(predictions, scale_ids)),
        "fix": rate_intervals(predictions, scores, ids, False),
        "break": rate_intervals(predictions, scores, ids, True),
        "counts": {arm: {key: sum(values[q][key] for q in ids)
                         for key in ("em_fix", "em_break", "accepted")}
                   for arm, values in scores.items()},
        "costs": {arm: {key: sum(records[q][key] for q in ids) for key in COST_KEYS}
                  for arm, records in raw.items()},
        "empty_or_unknown": {arm: sum(normalize(records[q]["proposal"]) in {"", "unknown"} for q in ids)
                             for arm, records in raw.items()},
    }


def analyze_cohort(checkpoints, predictions, reread, retrieve, chosen, *, complete):
    if checkpoints.keys() != predictions.keys():
        raise ValueError("Checkpoint and prediction cohorts differ")
    groups = input_groups(checkpoints)
    if complete:
        expected = groups.keys()
    else:
        expected = set(chosen) | {q for q, group in groups.items() if group in (PRIMARY, "zero_unmatched")}
    if reread.keys() != expected or retrieve.keys() != expected:
        raise ValueError("Missing short-review outcomes in the locked cohorts")
    raw = {"reread": reread, "retrieve": retrieve}
    scores, new_passages, shared = score_arms(checkpoints, predictions, reread, retrieve)
    definitions = ("all", *STATE_GROUPS)
    subgroup, fixed = {}, {}
    for name in definitions:
        group_selected = [q for q in sorted(chosen) if name == "all" or groups[q] == name]
        group_all = sorted(q for q in groups if groups[q] == name)
        if name != "all" and group_all and set(group_all) <= expected:
            subgroup[name] = arm_stats(predictions, scores, raw, group_all, group_all)
        if group_selected:
            all_ids = predictions.keys()
            fixed[name] = arm_stats(predictions, scores, raw, group_selected, all_ids)
    report = {"questions": len(predictions), "eligible": len(groups), "reviewed": len(expected),
              "selected": len(chosen), "subgroups": subgroup, "fixed": fixed,
              "post_dedup_counts": new_passages, "identical_prompts_reused": shared}
    if complete:
        common = sorted(q for q, group in groups.items() if group == PRIMARY and predictions[q]["dataset"] != "bamboogle")
        effects = effect_vectors(scores, common, "f1")
        report["searched_unmatched_on_six"] = {"n": len(common), "f1": paired_effects(effects, datasets(predictions, common))}
    return report


def analyze_alias_preservation(native, runs):
    source = runs / "alias_preserved_history"
    if not (source / "review_protocol.json").is_file():
        return None
    selected = qualified(source)
    audit = read(source / "audit_protocol.json")
    review_plan = read(source / "review_protocol.json")
    if review_plan["ids"] != selected:
        raise ValueError("Alias-preserving review sample differs from the audit")
    plan, checkpoints, predictions = read_plan(native, runs, source)
    controls = load_records(source / "related_histories.jsonl")
    for q, control in controls.items():
        gold = predictions[q]["golden_answers"]
        first = checkpoints[q]
        original = unique_passages(first["passages"])
        alternate = control["passages"]
        changes = [i for i, (a, b) in enumerate(zip(original, alternate, strict=True)) if a["pid"] != b["pid"]]
        lengths = control["prompt_lengths"].values()
        if changes != plan["target_slots"][q] or any(
            alias_signature(a, gold) != alias_signature(b, gold) for a, b in zip(original, alternate, strict=True)
        ) or any(abs(x["related"] - x["original"]) > MAX_PROMPT_GAP * x["original"] for x in lengths):
            raise ValueError(f"{q}: alias or prompt-length preservation failed")
        if evidence_for(first).grounded(first["answer"]) != evidence_for(
            {**first, "passages": alternate}
        ).grounded(first["answer"]):
            raise ValueError(f"{q}: history replacement changes the draft match")
    result = {"constructed": len(controls), "audited": audit["audited_pairs"], "qualified": len(selected), "ids": selected}
    if not selected:
        return result
    if not (source / "reviews.jsonl").is_file():
        return None
    rows = load_records(source / "reviews.jsonl")
    if rows.keys() != {f"{q}/{arm}" for q in selected for arm in ARMS}:
        return None
    deltas, outcome_counts = {}, {}
    for arm in ARMS:
        deltas[arm] = {q: token_f1(rows[f"{q}/{arm}"]["proposal"], predictions[q]["golden_answers"]) for q in selected}
        outcome_counts[arm] = {
            key: sum(exact_match(rows[f"{q}/{arm}"][key], predictions[q]["golden_answers"]) for q in selected)
            for key in ("proposal", "answer")}
        if any(rows[f"{q}/{arm}"]["prompt_tokens"] != controls[q]["prompt_lengths"]["qwen"][arm] for q in selected):
            raise ValueError("Alias-preserving review used unexpected context")
    deltas["original_minus_replacement"] = {q: deltas["original"][q] - deltas["related"][q] for q in selected}
    bands = paired_effects(deltas, {"all": selected})
    return {**result, "pooled_proposal_f1": bands, "exact_matches": outcome_counts}


def evaluate_new_source(path, *, split=None, parent=None):
    if not all((path / name).is_file() for name in ("review_session.json", "reread.jsonl", "retrieve.jsonl")):
        return None
    states = load_records(path / "checkpoints.jsonl")
    preds = load_records(path / "predictions.jsonl")
    protocol = read(path / "protocol.json")
    if split:
        declared = {q["qid"]: q for q in load_questions(split)}
        fields = ("question", "dataset", "golden_answers")
        if declared.keys() != preds.keys() or any(declared[q][k] != preds[q][k] for q in preds for k in fields):
            raise ValueError("Predictions do not match the locked sample")
        if "split_manifest_sha256" in protocol:
            if protocol["split_manifest_sha256"] != fingerprint(split / "manifest.json") or len(declared) != protocol["queries"]:
                raise ValueError("The manifest for action validation changed")
        elif (sorted(declared) != protocol["ids"] or parent is None or
              protocol["subset_of_manifest"] != fingerprint(parent / "manifest.json") or
              not declared.keys() <= {q["qid"] for q in load_questions(parent)}):
            raise ValueError("The Search-R1 sample differs from the locked holdout subset")
    planned = read(path / "allocations.json")
    if allocations(states, preds) != planned:
        raise ValueError("The new allocations differ from the frozen rule")
    report = analyze_cohort(states, preds, load_records(path / "reread.jsonl"),
                            load_records(path / "retrieve.jsonl"), planned["lexical"], complete=False)
    report["observed_depth_groups"] = planned["groups"]
    first = {outcome: paired_effects({outcome: {q: pred[outcome] for q, pred in preds.items()}},
                                     datasets(preds, preds))[outcome]["estimate"] for outcome in ("f1", "em")}
    report["first_scores"] = first
    if "generating_checkpoint" in protocol:
        norm = {q: normalize_answer(pred["answer"]) for q, pred in preds.items()}
        report["draft_format"] = {
            "median_normalized_words": median(len(v.split()) for v in norm.values()),
            "nonexact_with_reference_alias": sum(
                not row["em"] and any(phrase and f" {phrase} " in f" {norm[q]} "
                                      for phrase in map(normalize_answer, row["golden_answers"]))
                for q, row in preds.items()
            ),
        }
    return report


def compare_stopping_states(runs):
    qwen = load_records(runs / "action_validation/checkpoints.jsonl")
    r1 = load_records(runs / "search_r1_validation/checkpoints.jsonl")
    if not r1.keys() <= qwen.keys():
        raise ValueError("Both agents must use the same 500 questions")
    groups = {name: input_groups(rows) for name, rows in
              (("qwen", {qid: qwen[qid] for qid in r1}), ("r1", r1))}
    counts = {name: dict(sorted(Counter(values.values()).items())) for name, values in groups.items()}
    intersection = sum(groups["qwen"].get(q) == groups["r1"].get(q) == PRIMARY for q in r1)
    return {"questions": len(r1), "states": counts, "mutual_searched_unmatched": intersection}


def analyze(native, runs, *, disjoint=None, search_r1=None):
    allocation = read(runs / "submission/allocations.json")["10"]
    original = {}
    for model, folder in MODEL_DIRS.items():
        states = load_records(native / folder / "checkpoints.jsonl")
        preds = load_records(native / folder / "predictions.jsonl")
        chosen = allocation[model][ANSWER_QUERY]["lexical"]
        original[model] = analyze_cohort(
            states, preds, load_records(runs / "evidence_ablation" / folder / "no_probe.jsonl"),
            load_records(runs / "query_only" / folder / "question_only.jsonl"), chosen, complete=True)
    result = {"original": original}
    for field, name, split in (("disjoint", "action_validation", disjoint),
                               ("search_r1", "search_r1_validation", search_r1),
                               ("search_r1_short", "search_r1_brief_prompt", search_r1)):
        if new := evaluate_new_source(runs / name, split=split, parent=disjoint):
            result[field] = new
    if history := analyze_alias_preservation(native, runs):
        result["alias_preservation"] = history
    if "disjoint" in result and "search_r1" in result:
        result["matched_agent_subset"] = compare_stopping_states(runs)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--disjoint", type=Path)
    parser.add_argument("--search-r1", type=Path)
    args = parser.parse_args()
    target = args.output / "analysis.json"
    write_json(target, analyze(args.native, args.runs, disjoint=args.disjoint, search_r1=args.search_r1))
    print(target, flush=True)


if __name__ == "__main__":
    main()
