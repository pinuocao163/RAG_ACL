"""Dissect repair opportunities, probe acceptance, and single-review PAR components."""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import fmean, median

from analyze_par_heldout_extensions import paired
from analyze_par_matched_budgets import MODEL_DIRS, PRIMARY_PERCENTAGE, compare, read_study
from analyze_par_question_only import includes, passage_fields
from analyze_par_routing import write_json
from make_revision_tables import macro
from par_budget_study import Passage, evidence_for, load_records, proposal_matched
from rag_env.scoring import exact_match, normalize_answer, token_f1
from run_par_budget_study import read_outcomes
from run_par_native_study import MAX_ANSWER_CHARS

SINGLE = {"nq", "triviaqa", "popqa"}
ARMS = ("question_only", "question_and_answer")


def describe(rows: list[dict]) -> dict:
    return {"n": len(rows), "by_dataset": dict(Counter(r["dataset"] for r in rows)),
            "multi_hop_benchmark": sum(r["multi_hop_benchmark"] for r in rows),
            "forced": sum(r["forced"] for r in rows), "unmatched": sum(r["unmatched"] for r in rows),
            "gold_in_history": sum(r["gold_in_history"] for r in rows),
            "gold_in_unseen_probe": sum(r["gold_in_unseen_probe"] for r in rows),
            "gold_visible": sum(r["gold_visible"] for r in rows),
            "correct_proposal": sum(r["correct_proposal"] for r in rows),
            "correct_proposal_rejected": sum(r["correct_proposal"] and not r["accepted"] for r in rows),
            "wrong_draft_accepted_repeat": sum(r["wrong_draft_accepted_repeat"] for r in rows),
            "median_logprob": median(r["mean_logprob"] for r in rows),
            "mean_history_documents": fmean(r["history_docs"] for r in rows),
            "mean_question_words": fmean(r["question_words"] for r in rows)}


def oracle_diagnostics(study: dict, chosen: list[str], level_gains: list[float]) -> tuple[dict, list[dict]]:
    checkpoints, predictions = (study[key] for key in ("checkpoints", "predictions"))
    oracle = set(chosen)
    cases = []
    for qid, row in sorted(study["reviews"].items()):
        pred, checkpoint = predictions[qid], checkpoints[qid]
        gold = pred["golden_answers"]
        initial = checkpoint["passages"]
        pids = {p["pid"] for p in initial}
        new = [p for p in row["passages"] if p["pid"] not in pids]
        hist_gold = includes(passage_fields(initial), gold)
        new_gold = includes(passage_fields(new), gold)
        proposal, first = normalize_answer(row["proposal"]), normalize_answer(pred["answer"])
        cases.append({"qid": qid, "dataset": pred["dataset"], "forced": checkpoint["forced"],
                      "multi_hop_benchmark": pred["dataset"] not in SINGLE,
                      "first_em": int(pred["em"]), "em_fix": study["fixes"][qid], "em_break": study["breaks"][qid],
                      "f1_gain": study["gains"][qid], "picked_at_5percent": qid in oracle,
                      "unmatched": not evidence_for(checkpoint).grounded(pred["answer"]),
                      "gold_in_history": hist_gold, "gold_in_unseen_probe": new_gold,
                      "gold_visible": bool(hist_gold or new_gold), "history_docs": len(pids),
                      "question_words": len(pred["question"].split()), "mean_logprob": checkpoint["mean_logprob"],
                      "correct_proposal": bool(exact_match(row["proposal"], gold)), "accepted": row["proposal_matched"],
                      "wrong_draft_accepted_repeat": bool(not pred["em"] and first and first == proposal and row["proposal_matched"])})
    wrong = [r for r in cases if not r["first_em"]]
    selected = [r for r in cases if r["picked_at_5percent"]]
    groups = {"oracle_em_repairs": [r for r in selected if r["em_fix"]],
              "all_em_repairs": [r for r in wrong if r["em_fix"]],
              "unrepaired_em_errors": [r for r in wrong if not r["em_fix"]],
              "oracle_positive_f1": [r for r in selected if r["f1_gain"] > 0]}
    return {"eligible": len(cases), "initially_wrong": len(wrong), "oracle_selected": len(selected),
            "oracle_gain_5percent": level_gains[0], "oracle_gain_15percent": level_gains[-1],
            "positive_f1_cases": sum(r["f1_gain"] > 0 for r in cases),
            "negative_f1_cases": sum(r["f1_gain"] < 0 for r in cases),
            "all_em_breaks": sum(r["em_break"] for r in cases),
            "oracle_cut_counts": dict(Counter("positive" if r["f1_gain"] > 0 else "negative" if r["f1_gain"] < 0
                                              else "unchanged" for r in selected)),
            "groups": {name: describe(rows) for name, rows in groups.items() if rows}}, cases


def acceptance_replay(checkpoints: dict, predictions: dict, arms: dict, datasets: dict) -> dict:
    scores, results = {}, {}
    eligible = sorted(arms[ARMS[0]])
    wrong_first = sum(not predictions[qid]["em"] for qid in eligible)
    for proposal_arm in ARMS:
        for check_arm in ARMS:
            scores[proposal_arm, check_arm] = {qid: row["f1"] for qid, row in predictions.items()}
            count = Counter()
            for qid in eligible:
                record = checkpoints[qid]
                prediction = predictions[qid]
                proposal = arms[proposal_arm][qid]["proposal"]
                check = evidence_for(record, [Passage(**p) for p in arms[check_arm][qid]["passages"]])
                accepted = proposal_matched(proposal, check)
                final = (proposal if accepted else record["answer"]).strip()[:MAX_ANSWER_CHARS]
                if proposal_arm == check_arm and (final != arms[proposal_arm][qid]["answer"] or
                                                  accepted != arms[proposal_arm][qid]["proposal_matched"]):
                    raise ValueError(f"{qid}: on-policy replay differs from the recorded review")
                scores[proposal_arm, check_arm][qid] = token_f1(final, prediction["golden_answers"])
                final_em = exact_match(final, prediction["golden_answers"])
                count["accepted"] += accepted
                count["fixes"] += final_em > prediction["em"]
                count["breaks"] += final_em < prediction["em"]
                if not prediction["em"]:
                    draft = normalize_answer(record["answer"])
                    repeats = bool(draft) and normalize_answer(proposal) == draft
                    count["proposed_wrong_repeat"] += repeats
                    count["accepted_wrong_repeat"] += repeats and accepted
                    count["fallback_wrong_repeat"] += bool(draft) and not accepted
                    count["final_wrong_repeat"] += bool(draft) and normalize_answer(final) == draft
            results[f"proposal_{proposal_arm}__check_{check_arm}"] = {
                "macro_f1": macro(scores[proposal_arm, check_arm], datasets), **dict(count),
            }
    q, a = ARMS
    qq, qa, aq, aa = (scores[p] for p in ((q, q), (q, a), (a, q), (a, a)))
    effects = {"observed_query_change": compare([(1, aa), (-1, qq)], datasets),
               "proposal_change": compare([(.5, aq), (-.5, qq), (.5, aa), (-.5, qa)], datasets),
               "acceptance_evidence_change": compare([(.5, qa), (-.5, qq), (.5, aa), (-.5, aq)], datasets)}
    if abs(sum(effects[k]["estimate"] for k in ("proposal_change", "acceptance_evidence_change"))
           - effects["observed_query_change"]["estimate"]) > 1e-12:
        raise ValueError("Replay components must sum to the observed diagonal contrast")
    return {"eligible": len(eligible), "wrong_first": wrong_first, "arms": results, "effects": effects}


def repair_stages(checkpoints: dict, predictions: dict, arms: dict) -> dict:
    """Count model proposal and matcher outcomes separately on each visible arm."""
    result = {}
    for arm, reviews in arms.items():
        counts = Counter()
        repaired, broken = [], []
        for qid, review in sorted(reviews.items()):
            first = predictions[qid]
            proposal = review["proposal"].strip()[:MAX_ANSWER_CHARS]
            accepted = review["proposal_matched"]
            correct_proposal = bool(exact_match(proposal, first["golden_answers"]))
            if first["em"]:
                counts["first_correct"] += 1
                counts["wrong_proposal_first_correct"] += not correct_proposal
                if not correct_proposal and accepted:
                    counts["break"] += 1
                    broken.append(qid)
            else:
                counts["first_wrong"] += 1
                counts["correct_proposal_first_wrong"] += correct_proposal
                if correct_proposal and accepted:
                    counts["fix"] += 1
                    repaired.append(qid)
                elif correct_proposal:
                    counts["fix_proposal_rejected"] += 1
                else:
                    evidence = [*checkpoints[qid]["passages"], *review["passages"]]
                    alias_present = includes(passage_fields(evidence), first["golden_answers"])
                    counts["wrong_proposal_alias_present"] += alias_present
                    counts["wrong_proposal_alias_absent"] += not alias_present
        wrong_stages = ("fix", "fix_proposal_rejected", "wrong_proposal_alias_present", "wrong_proposal_alias_absent")
        if (sum(counts[key] for key in wrong_stages) != counts["first_wrong"]
                or counts["first_wrong"] + counts["first_correct"] != len(reviews)):
            raise ValueError(f"{arm}: review stages do not partition the eligible records")
        result[arm] = {**dict(counts), **{key: counts[key] for key in (*wrong_stages, "break")},
                       "repair_ids": repaired, "break_ids": broken}
    return result


def paired_repairs(data: dict, studies: dict) -> dict:
    common = set.intersection(*(set(study["gains"]) for study in studies.values()))
    wrong = {q for q in common if all(not study["predictions"][q]["em"] for study in studies.values())}
    correct = sorted(q for q in common if all(study["predictions"][q]["em"] for study in studies.values()))
    result = {}
    for arm in ARMS:
        qwen, llama = (data[model]["repair_stages"][arm] for model in MODEL_DIRS)
        a, b = (set(stages["repair_ids"]) & wrong for stages in (qwen, llama))
        qwen_break, llama_break = (set(stages["break_ids"]).intersection(correct) for stages in (qwen, llama))
        break_difference = paired([(1, {q: q in llama_break for q in correct}),
                                   (-1, {q: q in qwen_break for q in correct})], {"pooled": correct})
        result[arm] = {"jointly_wrong": len(wrong), "qwen_only": len(a - b), "llama_only": len(b - a), "both": len(a & b),
                       "jointly_correct": len(correct), "qwen_breaks": len(qwen_break), "llama_breaks": len(llama_break),
                       "llama_minus_qwen_break_rate": break_difference}
    return result


def eligibility_ablation(replay: Path, baseline_predictions: Path) -> dict:
    states = load_records(replay / "checkpoints.jsonl")
    predictions = load_records(baseline_predictions)
    order = json.loads((replay / "selection.json").read_text())
    rows = read_outcomes(replay / "outcomes.jsonl")
    old = sorted(order["gates"]["lexical"])
    datasets = defaultdict(list)
    values = {}
    for qid, p in sorted(predictions.items()):
        datasets[p["dataset"]].append(qid)
        if states[qid]["answer"] != p["answer"]:
            raise ValueError(f"{qid}: the component ablation requires the same first answer")
    if any((q, mode) not in rows for q in old for mode in ("no_probe", "probe")):
        raise ValueError("Both evidence conditions must cover every lexically selected replay state")
    first = {q: p["f1"] for q, p in predictions.items()}
    reports = {}
    for allow_forced in (False, True):
        kept = [q for q in old if allow_forced or not states[q]["forced"]]
        for use_evidence in (False, True):
            mode = "probe" if use_evidence else "no_probe"
            gain = dict.fromkeys(predictions, 0.0)
            fixes = breaks = 0
            for q in kept:
                row, p = rows[q, mode], predictions[q]
                if (row["llm_calls"], row["retrieval_calls"]) != (1, int(use_evidence)):
                    raise ValueError(f"{q}: review call count differs from the component protocol")
                refs = p["golden_answers"]
                gain[q] = token_f1(row["answer"], refs) - first[q]
                em = exact_match(row["answer"], refs)
                fixes += em > p["em"]
                breaks += em < p["em"]
            values[allow_forced, use_evidence] = gain
            name = f"{'both' if allow_forced else 'emitted'}_{mode}"
            reports[name] = {"reviewed": len(kept), "coverage": len(kept)/len(predictions), "em_fixes": fixes,
                             "em_breaks": breaks, "macro_f1_gain": compare([(1, gain)], datasets),
                             "review_llm_calls": len(kept), "review_retrieval_calls": len(kept) * int(use_evidence)}
    e0, e1, b0, b1 = (values[z] for z in ((False, False), (False, True), (True, False), (True, True)))
    comparison = {"include_forced_without_evidence": [(1, b0), (-1, e0)],
                  "include_forced_with_evidence": [(1, b1), (-1, e1)],
                  "add_evidence_emitted_only": [(1, e1), (-1, e0)],
                  "add_evidence_all_eligible_types": [(1, b1), (-1, b0)],
                  "interaction": [(1, b1), (-1, b0), (-1, e1), (1, e0)]}
    return {"questions": len(predictions), "arms": reports,
            "paired_effects": {name: compare(terms, datasets) for name, terms in comparison.items()}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("eval_root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    root = args.eval_root
    output = args.output
    experiments = root / "par_acl2027"
    budget = experiments / "matched_budgets"
    allocations = json.loads((budget / "allocations.json").read_text())
    primary = str(PRIMARY_PERCENTAGE)
    question_only_allocations = json.loads((experiments / "question_only_routing/allocations.json").read_text())[primary]
    levels = json.loads((budget / "analysis.json").read_text())["levels"]
    data, studies = {}, {}
    for model, folder in MODEL_DIRS.items():
        study = read_study(root / "par_native_controls" / folder)
        studies[model] = study
        oracle, cases = oracle_diagnostics(study, allocations["5"][model]["oracle"], [
            row["models"][model]["policies"]["oracle"]["delta_macro_f1"]["estimate"] for row in levels])
        arms = {"question_only": load_records(experiments / "query_only" / folder / "question_only.jsonl"),
                "question_and_answer": study["reviews"]}
        outcomes = arms["question_only"]
        predictions = study["predictions"]
        q_oracle = set(question_only_allocations[model]["oracle"])
        qa_oracle = set(allocations[primary][model]["oracle"])
        if outcomes.keys() != study["gains"].keys() or len(q_oracle) != len(qa_oracle):
            raise ValueError(f"{model}: query-specific upper bounds require matched eligibility and quotas")
        q_gain = dict.fromkeys(predictions, 0.0)
        qa_gain = dict.fromkeys(predictions, 0.0)
        for qid in q_oracle:
            p = predictions[qid]
            q_gain[qid] = token_f1(outcomes[qid]["answer"], p["golden_answers"]) - p["f1"]
        for qid in qa_oracle:
            qa_gain[qid] = study["gains"][qid]
        oracle["question_only_minus_question_and_answer_at_10"] = compare([(1, q_gain), (-1, qa_gain)], study["datasets"])
        endpoint_replay = acceptance_replay(study["checkpoints"], predictions, arms, study["datasets"])
        prior = "heldout" if model == "qwen" else "heldout_llama"
        components = eligibility_ablation(root / "par_budget_controls" / prior,
                                          root / prior / "seed/predictions.jsonl")
        data[model] = {"oracle": oracle, "acceptance_replay": endpoint_replay, "par_components": components,
                       "repair_stages": repair_stages(study["checkpoints"], study["predictions"], arms)}
        for arm, stages in data[model]["repair_stages"].items():
            recorded = endpoint_replay["arms"][f"proposal_{arm}__check_{arm}"]
            if (stages["fix"], stages["break"]) != (recorded["fixes"], recorded["breaks"]):
                raise ValueError(f"{model}/{arm}: review stages disagree with recorded EM changes")
        write_json(output / f"{model}_cases.json", cases)
    data["paired_repairs"] = paired_repairs(data, studies)
    write_json(output / "analysis.json", data)
    print(output / "analysis.json", flush=True)


if __name__ == "__main__":
    main()
