"""Check coverage, replay outcomes and compute paired PAR contrasts."""

from __future__ import annotations

import argparse
import json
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
    normalize,
    proposal_matched,
)
from evaluate import load_questions
from rag_env.scoring import exact_match, normalize_answer, token_f1
from run_par_heldout_extensions import COSTS, REPLICATE_SEEDS
from run_par_native_study import MAX_ANSWER_CHARS

ARMS = ("question_hidden", "question_visible", "answer_hidden", "answer_visible")
COMPARISONS = {
    "append_first_answer_to_query": (-0.5, -0.5, 0.5, 0.5),
    "show_first_answer_in_prompt": (-0.5, 0.5, -0.5, 0.5),
    "interaction": (1.0, -1.0, -1.0, 1.0),
    "append_answer_when_hidden": (-1.0, 0.0, 1.0, 0.0),
    "append_answer_when_visible": (0.0, -1.0, 0.0, 1.0),
    "expose_with_question_only": (-1.0, 1.0, 0.0, 0.0),
    "expose_with_question_and_answer": (0.0, 0.0, -1.0, 1.0),
}


def paired(terms, strata):
    return contrast(terms, strata, np.random.RandomState(0))


def checked_records(records, questions):
    if records.keys() != questions.keys() or any(
        question["question"] != records[qid]["question"] or records[qid].get("error")
        for qid, question in questions.items()
    ):
        raise ValueError("Stored trajectories must cover the entire question split without infrastructure errors")


def answer_scores(answers, questions, score):
    return {qid: score(answers[qid], row["golden_answers"]) for qid, row in questions.items()}


def factorial(run, native, questions, strata):
    checkpoints = load_records(native / "checkpoints.jsonl")
    records = load_records(run / "factorial.jsonl")
    checked_records(checkpoints, questions)
    eligible = {qid for qid, row in checkpoints.items() if budget_eligible(row)}
    if records.keys() != eligible:
        raise ValueError(f"Factorial records cover {len(records)} questions. Eligibility requires {len(eligible)}.")

    first = {qid: row["answer"] for qid, row in checkpoints.items()}
    first_f1 = answer_scores(first, questions, token_f1)
    first_em = answer_scores(first, questions, exact_match)
    arms = {arm: first.copy() for arm in ARMS}
    diagnostics = {arm: {} for arm in ARMS}
    reach = {route: {} for route in ("question", "answer")}
    first_match = {route: {} for route in reach}
    for qid in sorted(eligible):
        record = records[qid]
        checkpoint = checkpoints[qid]
        if record["reviews"].keys() != set(ARMS) or record["probes"].keys() != reach.keys():
            raise ValueError(f"{qid}: the four reviews must share two retrieval results")
        gold = questions[qid]["golden_answers"]
        aliases = {normalize_answer(alias) for alias in gold} - {""}
        for route, probe in record["probes"].items():
            if len(probe) != PROBE_K or len({x["pid"] for x in probe}) != PROBE_K:
                raise ValueError(f"{qid}: each retrieval must have three distinct passages")
            evidence = evidence_for(checkpoint, [Passage(**p) for p in probe])
            pieces = [f" {normalize_answer(' '.join((p['title'], p['text'])))} " for p in probe]
            reach[route][qid] = any(f" {alias} " in piece for alias in aliases for piece in pieces)
            first_match[route][qid] = evidence.grounded(first[qid])
            for exposure in ("hidden", "visible"):
                arm = f"{route}_{exposure}"
                row = record["reviews"][arm]
                if (row["llm_calls"] != 1 or row["retrieval_calls"] != 1 or row["prompt_tokens"] <= 0
                        or not 0 <= row["generated_tokens"] <= MAX_ANSWER_TOKENS):
                    raise ValueError(f"{qid}/{arm}: review exceeds the shared call or token cap")
                proposal = row["proposal"]
                accepted = proposal_matched(proposal, evidence)
                answer = (proposal if accepted else first[qid]).strip()[:MAX_ANSWER_CHARS]
                if row["proposal_matched"] != accepted or row["answer"] != answer:
                    raise ValueError(f"{qid}/{arm}: stored selection differs from the shared rule")
                repetition = bool(normalize_answer(proposal)) and normalize_answer(proposal) == normalize_answer(first[qid])
                wrong = not first_em[qid]
                normal = normalize(proposal)
                fallback = None if accepted else ("empty" if not normal else "unknown" if normal == "unknown" else "unmatched")
                arms[arm][qid] = answer
                diagnostics[arm][qid] = {"repeat": repetition, "wrong_repeat": wrong and repetition,
                                          "accepted_wrong_repeat": wrong and accepted and repetition,
                                          "fallback": fallback}

    wrong_ids = sorted(qid for qid in eligible if not first_em[qid])
    correct_ids = sorted(eligible.difference(wrong_ids))
    methods = {}
    f1 = {arm: answer_scores(answers, questions, token_f1) for arm, answers in arms.items()}
    em = {arm: answer_scores(answers, questions, exact_match) for arm, answers in arms.items()}
    for arm, diagnostic in diagnostics.items():
        costs = {key: sum(records[qid]["reviews"][arm][key] for qid in eligible) / len(questions)
                 for key in COSTS}
        result = {"macro_f1": macro(f1[arm], strata), "macro_em": macro(em[arm], strata),
                  "f1_change": paired([(1, f1[arm]), (-1, first_f1)], strata),
                  "em_fixes": sum(em[arm][qid] for qid in wrong_ids),
                  "em_breaks": sum(1 - em[arm][qid] for qid in correct_ids),
                  "repeats": sum(row["repeat"] for row in diagnostic.values()),
                  "wrong_repeats": sum(row["wrong_repeat"] for row in diagnostic.values()),
                  "accepted_wrong_repeats": sum(row["accepted_wrong_repeat"] for row in diagnostic.values()),
                  "fallback_reasons": dict(Counter(row["fallback"] for row in diagnostic.values() if row["fallback"])),
                  "review_cost_per_question": costs}
        result["by_first_type"] = {}
        for forced in (False, True):
            group = sorted(qid for qid in eligible if checkpoints[qid]["forced"] == forced)
            result["by_first_type"]["forced" if forced else "emitted"] = {
                "n": len(group),
                "em_fixes": sum(em[arm][qid] > first_em[qid] for qid in group),
                "em_breaks": sum(em[arm][qid] < first_em[qid] for qid in group),
                "accepted_wrong_repeats": sum(diagnostic[qid]["accepted_wrong_repeat"] for qid in group),
                "fallbacks": sum(bool(diagnostic[qid]["fallback"]) for qid in group),
            }
        methods[arm] = result

    effects = {name: {metric: paired(list(zip(weights, (scores[a] for a in ARMS), strict=True)), strata)
                      for metric, scores in (("macro_f1", f1), ("macro_em", em))}
               for name, weights in COMPARISONS.items()}
    for route in reach:
        if wrong_ids:
            counts = [{qid: diagnostics[f"{route}_{arm}"][qid]["accepted_wrong_repeat"] for qid in wrong_ids}
                      for arm in ("hidden", "visible")]
            effects[f"expose_with_{'question_only' if route == 'question' else 'question_and_answer'}"][
                "accepted_wrong_repeat_rate"] = paired([(1, counts[1]), (-1, counts[0])], {"pooled": wrong_ids})
    result = {
        "num_questions": len(questions), "eligible": len(eligible), "wrong_first": len(wrong_ids),
        "correct_first": len(correct_ids), "bootstrap_draws": N_BOOT,
        "first_macro_f1": macro(first_f1, strata), "first_macro_em": macro(first_em, strata),
        "arms": methods, "effects": effects,
        "probe_gold_string_match": {route: sum(values.values()) for route, values in reach.items()},
        "wrong_first_answer_match": {route: sum(values[qid] for qid in wrong_ids)
                                     for route, values in first_match.items()},
    }
    origins = {row.get("source") for row in records.values()}
    if origins == {"original_factorial", "cached_visible_new_hidden"}:
        groups = {}
        for name in sorted(origins):
            ids = {qid for qid, row in records.items() if row["source"] == name}
            subset = {d: [qid for qid in values if qid in ids] for d, values in strata.items()}
            subset = {d: values for d, values in subset.items() if values}
            groups[name] = {"eligible": len(ids), "effects": {
                key: paired(list(zip(COMPARISONS[key], (f1[arm] for arm in ARMS), strict=True)), subset)
                for key in ("expose_with_question_only", "expose_with_question_and_answer", "show_first_answer_in_prompt")
            }}
        result["by_collection"] = groups
    return result


def replicates(run, questions, strata):
    blocks = []
    for seed in REPLICATE_SEEDS:
        par, baseline = [load_records(run / f"{name}_{seed}.jsonl") for name in ("par", "seed")]
        for records in (par, baseline):
            checked_records(records, questions)
        f1 = {name: answer_scores({qid: row[field] for qid, row in records.items()}, questions, token_f1)
              for name, records, field in (("par_final", par, "answer"), ("par_first", par, "first"),
                                           ("seed", baseline, "answer"))}
        first_em, final_em = [answer_scores({qid: row[field] for qid, row in par.items()}, questions, exact_match)
                              for field in ("first", "answer")]
        blocks.append({
            "seed": seed, "num_questions": len(questions),
            "macro_f1": {name: macro(values, strata) for name, values in f1.items()},
            "within_trajectory": paired([(1, f1["par_final"]), (-1, f1["par_first"])], strata),
            "against_separate_seed": paired([(1, f1["par_final"]), (-1, f1["seed"])], strata),
            "reviewed": sum(row["review_rounds"] > 0 for row in par.values()),
            "em_fixes": sum(final_em[qid] > first_em[qid] for qid in questions),
            "em_breaks": sum(final_em[qid] < first_em[qid] for qid in questions),
            "cost_per_question": {name: {key: mean(row["usage"][key] for row in rows.values()) for key in COSTS}
                                  for name, rows in (("par", par), ("seed", baseline))},
        })
    return {"blocks": blocks, "bootstrap_draws_per_block": N_BOOT,
            "run_level_range": {name: [min(row[name]["estimate"] for row in blocks),
                                       max(row[name]["estimate"] for row in blocks)]
                                for name in ("within_trajectory", "against_separate_seed")}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("factorial", "replicates"))
    parser.add_argument("run", type=Path)
    parser.add_argument("question_split", type=Path)
    parser.add_argument("--native", type=Path)
    args = parser.parse_args()
    if args.mode == "factorial" and args.native is None:
        parser.error("factorial requires --native")
    questions = {q["qid"]: q for q in load_questions(args.question_split)}
    strata = defaultdict(list)
    for qid, row in sorted(questions.items()):
        strata[row["dataset"]].append(qid)
    report = (factorial(args.run, args.native, questions, strata) if args.mode == "factorial"
              else replicates(args.run, questions, strata))
    with tempfile.NamedTemporaryFile(mode="w", dir=args.run, prefix=".analysis.", encoding="utf-8", delete=False) as stream:
        json.dump(report, stream, allow_nan=False, indent=2)
        stream.write("\n")
    Path(stream.name).replace(args.run / "analysis.json")
    print(args.mode, 'analysis complete:', args.run / "analysis.json", flush=True)


if __name__ == "__main__":
    main()
