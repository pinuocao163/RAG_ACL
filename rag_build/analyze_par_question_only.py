"""Evaluate the effect of appending the first answer to a fixed-cost review query."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import Counter
from pathlib import Path

from analyze_par_heldout_extensions import paired
from analyze_par_native_study import COST_KEYS, validate
from make_revision_tables import N_BOOT, macro
from par_budget_study import PROBE_K, load_records, normalize
from rag_env.scoring import exact_match, normalize_answer, token_f1


def passage_fields(passages):
    return [f" {normalize_answer(passage[field])} " for passage in passages for field in ("title", "text")]


def includes(fields, answers):
    phrases = {f" {normalized} " for answer in answers if (normalized := normalize_answer(answer))}
    return int(any(phrase in field for phrase in phrases for field in fields))


def validate_factorial_reuse(path, question_only, answer_conditioned):
    overlap = Counter()
    seen = set()
    if path is not None and path.is_file():
        with path.open(encoding="utf-8") as inputs:
            for line in inputs:
                if not line.endswith("\n"):
                    break
                record = json.loads(line)
                qid = record["qid"]
                if qid in seen or qid not in question_only:
                    raise ValueError(f"{path}: unexpected question {qid}")
                seen.add(qid)
                question = question_only[qid]
                if question["source"] == "factorial_question_visible" and (
                    question["passages"] != record["probes"]["question"] or any(
                        question[key] != value for key, value in record["reviews"]["question_visible"].items()
                    )
                ):
                    raise ValueError(f"{qid}: imported question-only review changed")
                answer = answer_conditioned[qid]
                keys = ("pid", "title", "text")
                passage_content = lambda docs: [tuple(p[key] for key in keys) for p in docs]
                overlap["observations"] += 1
                overlap["identical_ordered_passages"] += (
                    passage_content(answer["passages"]) == passage_content(record["probes"]["answer"])
                )
                for key in ("prompt_tokens", "generated_tokens", "proposal", "proposal_matched", "answer"):
                    overlap[f"identical_{key}"] += answer[key] == record["reviews"]["answer_visible"][key]
    counts = Counter(row["source"] for row in question_only.values())
    if (counts.keys() - {"factorial_question_visible", "question_only"}
            or any(qid not in seen for qid, row in question_only.items()
                   if row["source"] == "factorial_question_visible")):
        raise ValueError("Question-only outcomes have missing or invalid source records")
    return dict(counts), dict(overlap)


def analyze(checkpoints, predictions, question_only, answer_conditioned, factorial):
    datasets, _, _ = validate(checkpoints, predictions, answer_conditioned)
    validate(checkpoints, predictions, question_only)
    if any(len({p["pid"] for p in row["passages"]}) != PROBE_K
           for arm in (question_only, answer_conditioned) for row in arm.values()):
        raise ValueError("Each review retrieval must return three distinct passage IDs")

    question_sources, agreement = validate_factorial_reuse(factorial, question_only, answer_conditioned)
    eligible = sorted(question_only)
    wrong = [qid for qid in eligible if not predictions[qid]["em"]]
    previously_seen = {qid: {p["pid"] for p in checkpoints[qid]["passages"]} for qid in eligible}
    first_f1 = {qid: row["f1"] for qid, row in predictions.items()}
    first_em = {qid: row["em"] for qid, row in predictions.items()}
    f1, em, diagnostics = {}, {}, {}
    arms = {}
    for name, records in (("question_only", question_only), ("question_and_answer", answer_conditioned)):
        f1[name], em[name] = first_f1.copy(), first_em.copy()
        metrics = {}
        for qid in eligible:
            row, pred = records[qid], predictions[qid]
            first, gold = pred["answer"], pred["golden_answers"]
            f1[name][qid], em[name][qid] = token_f1(row["answer"], gold), exact_match(row["answer"], gold)
            passages = row["passages"]
            new_passages = [p for p in passages if p["pid"] not in previously_seen[qid]]
            fields, new_fields = passage_fields(passages), passage_fields(new_passages)
            proposal = normalize_answer(row["proposal"])
            repeated = int(bool(proposal) and proposal == normalize_answer(first))
            fallback = None
            if not row["proposal_matched"]:
                normal = normalize(row["proposal"])
                fallback = "empty" if not normal else "unknown" if normal == "unknown" else "unmatched"
            metrics[qid] = {
                "first_answer_in_unseen_passages": includes(new_fields, [first]),
                "first_answer_in_top3": includes(fields, [first]),
                "gold_alias_in_unseen_passages": includes(new_fields, gold),
                "gold_alias_in_top3": includes(fields, gold),
                "number_unseen_passages": len(new_passages),
                "proposal_repeats_first": repeated,
                "accepted_repeat": repeated * int(row["proposal_matched"]),
                "fallback": fallback,
                "em_fix": int(em[name][qid] > first_em[qid]),
                "em_break": int(em[name][qid] < first_em[qid]),
            }
        diagnostics[name] = metrics
        counts = {key: sum(metrics[qid][key] for qid in wrong) for key in (
            "first_answer_in_unseen_passages", "first_answer_in_top3", "gold_alias_in_unseen_passages",
            "gold_alias_in_top3", "proposal_repeats_first", "accepted_repeat",
        )}
        arms[name] = {
            "macro_f1": macro(f1[name], datasets), "macro_em": macro(em[name], datasets),
            "f1_change": paired([(1, f1[name]), (-1, first_f1)], datasets),
            "em_change": paired([(1, em[name]), (-1, first_em)], datasets),
            "em_fixes": sum(row["em_fix"] for row in metrics.values()),
            "em_breaks": sum(row["em_break"] for row in metrics.values()),
            "wrong_first_counts": counts,
            "wrong_first_rates": {key: count / len(wrong) for key, count in counts.items()},
            "all_eligible_gold_alias_counts": {key: sum(row[key] for row in metrics.values())
                                               for key in ("gold_alias_in_unseen_passages", "gold_alias_in_top3")},
            "total_unseen_passages": sum(row["number_unseen_passages"] for row in metrics.values()),
            "fallbacks": dict(Counter(row["fallback"] for row in metrics.values() if row["fallback"])),
            "review_cost_per_question": {key: sum(row[key] for row in records.values()) / len(predictions)
                                         for key in COST_KEYS},
        }
    left, right = "question_and_answer", "question_only"
    effects = {metric: paired([(1, scores[left]), (-1, scores[right])], datasets)
               for metric, scores in (("macro_f1", f1), ("macro_em", em))}
    effects["wrong_first_rates"] = {
        key: paired([(1, {qid: diagnostics[left][qid][key] for qid in wrong}),
                     (-1, {qid: diagnostics[right][qid][key] for qid in wrong})], {"pooled": wrong})
        for key in arms[left]["wrong_first_rates"]
    }
    effects["em_gains_over_question_only"] = sum(em[left][q] > em[right][q] for q in eligible)
    effects["em_losses_against_question_only"] = sum(em[left][q] < em[right][q] for q in eligible)
    return {"questions": len(predictions), "eligible": len(eligible), "wrong_first": len(wrong),
            "bootstrap_draws": N_BOOT, "first_macro_f1": macro(first_f1, datasets),
            "first_macro_em": macro(first_em, datasets), "question_only_sources": question_sources,
            "cached_answer_rerun_agreement": agreement, "arms": arms, "answer_minus_question": effects}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("question_only_run", type=Path)
    parser.add_argument("--factorial", type=Path, help="Original four-arm file, if reused")
    args = parser.parse_args()
    report = analyze(load_records(args.native / "checkpoints.jsonl"),
                     load_records(args.native / "predictions.jsonl"),
                     load_records(args.question_only_run / "question_only.jsonl"),
                     load_records(args.native / "outcomes.jsonl"), args.factorial)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.question_only_run, prefix=".analysis-",
                                     encoding="utf-8", delete=False) as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")
    destination = args.question_only_run / "analysis.json"
    Path(stream.name).replace(destination)
    print(destination, report["answer_minus_question"], flush=True)


if __name__ == "__main__":
    main()
