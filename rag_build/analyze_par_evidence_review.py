"""Score paired review arms and bootstrap their differences within datasets."""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from make_revision_tables import DATASETS, contrast
from within_run_effects import _scoring

HERE = Path(__file__).resolve().parent
ARMS = ("question_hidden", "question_visible", "answer_hidden", "answer_visible")
USAGE = ("llm_calls", "retrieval_calls", "generated_tokens", "prompt_tokens")


def read_jsonl(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        return {row["qid"]: row for row in map(json.loads, stream)}


def review_trace(row: dict) -> tuple[dict, dict[str, dict]]:
    prefix = "par_audit_case: "
    cases = [json.loads(line.removeprefix(prefix)) for line in row["trace"] if line.startswith(prefix)]
    prefix = "par_audit_arm: "
    arms = [json.loads(line.removeprefix(prefix)) for line in row["trace"] if line.startswith(prefix)]
    if len(cases) != 1:
        raise ValueError(f"{row['qid']}: expected exactly one first-answer record")
    case = cases[0]
    expected = set(ARMS) if case["eligible"] else set()
    by_arm = {arm["arm"]: arm for arm in arms}
    if len(arms) != len(expected) or by_arm.keys() != expected:
        raise ValueError(f"{row['qid']}: expected review arms {sorted(expected)}, got {sorted(by_arm)}")
    if case["eligible"]:
        for route in ("question", "answer"):
            hidden = by_arm[f"{route}_hidden"]
            visible = by_arm[f"{route}_visible"]
            if not hidden["probe_pids"] or hidden["probe_pids"] != visible["probe_pids"]:
                raise ValueError(f"{row['qid']}: both prompt conditions must share the probe evidence")
        for arm in arms:
            for key in ("llm_calls", "retrieval_calls"):
                if arm["usage"][key] != case["first_usage"][key] + 1:
                    raise ValueError(f"{row['qid']}: {arm['arm']} must spend one extra {key}")
    return case, by_arm


def gold_in_probe(corpus, pids: list[int], gold: list[str]) -> bool:
    aliases = [_scoring.normalize_answer(alias) for alias in gold]
    for pid in pids:
        title, text = corpus.get(pid)
        passage = f" {_scoring.normalize_answer(f'{title} {text}')} "
        if any(alias and f" {alias} " in passage for alias in aliases):
            return True
    return False


def analyze(run: Path, corpus=None) -> dict:
    predictions = read_jsonl(run / "predictions.jsonl")
    traces = read_jsonl(run / "traces.jsonl")
    if not predictions or predictions.keys() != traces.keys():
        raise ValueError(f"{run}: the audit requires a trace for every question")

    recorded = {qid: review_trace(row) for qid, row in traces.items()}
    references = {case.get("reference", "par") for case, _ in recorded.values()}
    if references not in ({"par"}, {"first"}):
        raise ValueError(f"{run}: all traces must use the same reference policy")
    run_reference = "par" in references
    methods = ("first", "par", *ARMS) if run_reference else ("first", *ARMS)
    by_dataset = defaultdict(list)
    eligible = []
    forced_eligible = 0
    f1 = {method: {} for method in methods}
    em = {method: {} for method in methods}
    usage = {method: defaultdict(list) for method in methods}
    repeats = defaultdict(dict)
    probe_recall = defaultdict(dict)
    for qid, row in sorted(predictions.items()):
        if row["error"]:
            raise ValueError(f"{qid}: the audit did not complete: {row['error']}")
        case, arms = recorded[qid]
        gold = row["golden_answers"]
        by_dataset[row["dataset"]].append(qid)
        if case["eligible"]:
            eligible.append(qid)
            forced_eligible += case["forced"]
            for method, record in arms.items():
                proposal = _scoring.normalize_answer(record["proposal"])
                repeats[method][qid] = bool(proposal) and proposal == _scoring.normalize_answer(case["first"])
            if corpus is not None:
                for route in ("question", "answer"):
                    probe_recall[route][qid] = gold_in_probe(corpus, arms[f"{route}_hidden"]["probe_pids"], gold)
        first = {"answer": case["first"], "usage": case["first_usage"]}
        outputs = {"first": first, **{method: arms.get(method, first) for method in ARMS}}
        if run_reference:
            outputs["par"] = row
        for method, output in outputs.items():
            f1[method][qid] = _scoring.token_f1(output["answer"], gold)
            em[method][qid] = _scoring.exact_match(output["answer"], gold)
            for key in USAGE:
                usage[method][key].append(output["usage"][key])

    by_dataset = {dataset: by_dataset[dataset] for dataset in DATASETS if dataset in by_dataset}
    report = {
        "n": len(predictions),
        "eligible": len(eligible),
        "forced_eligible": forced_eligible,
        "reference": "par" if run_reference else "first",
        "methods": {},
    }
    rng = np.random.RandomState(0)
    for method in methods:
        report["methods"][method] = {
            "macro_f1": mean(mean(f1[method][qid] for qid in qids) for qids in by_dataset.values()),
            "macro_em": mean(mean(em[method][qid] for qid in qids) for qids in by_dataset.values()),
            "mean_usage": {key: mean(samples) for key, samples in usage[method].items()},
            "fix": sum(em[method][qid] > em["first"][qid] for qid in eligible),
            "break": sum(em[method][qid] < em["first"][qid] for qid in eligible),
        }
        if method != "first":
            report["methods"][method]["vs_first"] = contrast(
                [(1, f1[method]), (-1, f1["first"])], by_dataset, rng,
            )
        if repeats[method]:
            report["methods"][method]["proposal_repeats_first"] = mean(repeats[method].values())

    qh, qv, ah, av = (f1[arm] for arm in ARMS)
    comparisons = {
        "append_first_answer_to_query": [(-0.5, qh), (-0.5, qv), (0.5, ah), (0.5, av)],
        "show_first_answer_in_prompt": [(-0.5, qh), (0.5, qv), (-0.5, ah), (0.5, av)],
        "interaction": [(1, qh), (-1, qv), (-1, ah), (1, av)],
    }
    if run_reference:
        comparisons["answer_hidden_minus_par"] = [(1, ah), (-1, f1["par"])]
    report["contrasts"] = {
        name: contrast(terms, by_dataset, rng) for name, terms in comparisons.items()
    }
    if eligible:
        report["repetition_effect_on_reviewed"] = {
            route: contrast(
                [(1, repeats[f"{route}_visible"]), (-1, repeats[f"{route}_hidden"])],
                {"all": eligible}, rng,
            )
            for route in ("question", "answer")
        }
    if probe_recall:
        report["probe_gold_string_recall"] = {
            route: mean(values.values()) for route, values in probe_recall.items()
        }
        report["probe_gold_string_recall_effect"] = contrast(
            [(1, probe_recall["answer"]), (-1, probe_recall["question"])], {"all": eligible}, rng,
        )
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--assets", type=Path, help="Also check gold-answer string recall in recorded probe passages")
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    corpus = None
    if args.assets:
        sys.path.insert(0, str(HERE / "heldout_task"))
        from rag_env.retriever import Corpus

        corpus = Corpus(args.assets)
    reports = {f"{run.parent.name}/{run.name}": analyze(run, corpus) for run in args.runs}
    output = json.dumps(reports, indent=2, sort_keys=True) + "\n"
    if args.out:
        args.out.write_text(output, encoding="utf-8")
    else:
        print(output, end="")


if __name__ == "__main__":
    main()
