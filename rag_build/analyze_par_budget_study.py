"""Compute gate contrasts, evidence ablations and correctness-stratified diagnostics."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from analyze_par_evidence_review import review_trace
from make_revision_tables import contrast, macro
from par_budget_study import (
    MAX_ANSWER_TOKENS,
    PROBE_K,
    Passage,
    choose_gates,
    evidence_for,
    load_records,
    proposal_matched,
)
from rag_env.retriever import Corpus
from run_par_budget_study import read_outcomes
from within_run_effects import _scoring

GATES = ("lexical", "random", "confidence")
COST_KEYS = ("llm_calls", "retrieval_calls", "prompt_tokens", "generated_tokens")


def paired(difference: dict, by_dataset: dict, rng) -> dict:
    return contrast([(1.0, difference)], by_dataset, rng)


def gate_report(run: Path, seed_run: Path, checkpoints: Path) -> dict:
    records = load_records(checkpoints)
    predictions = load_records(seed_run / "predictions.jsonl")
    allocation = json.loads((run / "selection.json").read_text())
    conf = load_records(run / "confidence.jsonl")
    if allocation != choose_gates(records, predictions, conf):
        raise ValueError(f"{run}: the stored allocation does not match the gate definitions")
    outcomes = read_outcomes(run / "outcomes.jsonl")
    gates = {gate: set(allocation["gates"][gate]) for gate in GATES}
    if records.keys() != predictions.keys() or set(allocation["eligible"]) != conf.keys():
        raise ValueError("Incomplete first-answer states or confidence scores")
    eligible = set(allocation["eligible"])
    if any(qid not in eligible for qids in gates.values() for qid in qids):
        raise ValueError("A gate selected an ineligible case")
    probed = set.union(*gates.values())
    probes = load_records(run / "probes.jsonl")
    if probed != probes.keys() or any(len(row["passages"]) != PROBE_K for row in probes.values()):
        raise ValueError(f"{run}: the observed retrievals differ from the frozen allocation")
    expected = {(qid, "probe") for qid in probed}
    expected.update((qid, "no_probe") for qid in gates["lexical"])
    if outcomes.keys() != expected:
        raise ValueError(f"{run}: missing or unexpected review outcomes")
    for row in outcomes.values():
        if row["llm_calls"] != 1 or row["retrieval_calls"] != int(row["mode"] == "probe"):
            raise ValueError(f"{row['qid']}: review costs do not match the protocol")
        if not 0 <= row["generated_tokens"] <= MAX_ANSWER_TOKENS:
            raise ValueError(f"{row['qid']}: review exceeded its generation budget")
        qid = row["qid"]
        record = records[qid]
        probe = [Passage(**p) for p in probes[qid]["passages"]] if row["mode"] == "probe" else []
        evidence = evidence_for(record, probe)
        matched = proposal_matched(row["proposal"], evidence)
        answer = (row["proposal"] if matched else record["answer"]).strip()[:300]
        if matched != row["proposal_matched"] or answer != row["answer"]:
            raise ValueError(f"{qid}: the returned answer violates the review acceptance rule")

    by_dataset = defaultdict(list)
    by_stratum = defaultdict(set)
    for qid, record in sorted(records.items()):
        if record["answer"] != predictions[qid]["answer"] or record["question"] != predictions[qid]["question"]:
            raise ValueError(f"{qid}: the stored first answer differs from the seed result")
        dataset = predictions[qid]["dataset"]
        by_dataset[dataset].append(qid)
        if qid in eligible:
            by_stratum[(dataset, record["forced"])].add(qid)
    strata = {(row["dataset"], row["forced"]): row for row in allocation["strata"]}
    if strata.keys() != by_stratum.keys():
        raise ValueError("Missing or unexpected quota strata")
    for key, qids in by_stratum.items():
        if len(qids) != strata[key]["eligible"] or any(
            len(picked & qids) != strata[key]["quota"] for picked in gates.values()
        ):
            raise ValueError(f"Review counts differ in stratum {key}")

    first_f1 = {qid: row["f1"] for qid, row in predictions.items()}
    first_em = {qid: row["em"] for qid, row in predictions.items()}
    effects = {}
    policy_report = {}
    rng = np.random.RandomState(0)
    for gate, selected in gates.items():
        effects[gate] = dict.fromkeys(records, 0.0)
        finals = first_em.copy()
        for qid in selected:
            gold = predictions[qid]["golden_answers"]
            answer = outcomes[qid, "probe"]["answer"]
            effects[gate][qid] = _scoring.token_f1(answer, gold) - first_f1[qid]
            finals[qid] = _scoring.exact_match(answer, gold)
        policy_report[gate] = {
            "reviewed": len(selected),
            "selected_first_em": mean(first_em[qid] for qid in selected),
            "selected_first_f1": mean(first_f1[qid] for qid in selected),
            "macro_f1": macro({qid: first_f1[qid] + value for qid, value in effects[gate].items()}, by_dataset),
            "macro_em": macro(finals, by_dataset),
            "vs_first": paired(effects[gate], by_dataset, rng),
            "fix": sum(finals[qid] > first_em[qid] for qid in selected),
            "break": sum(finals[qid] < first_em[qid] for qid in selected),
            "mean_added": {
                key: sum(outcomes[qid, "probe"][key] for qid in selected) / len(records)
                for key in COST_KEYS
            },
        }
    for gate in ("random", "confidence"):
        differences = {qid: effects["lexical"][qid] - effects[gate][qid] for qid in records}
        policy_report[gate]["lexical_minus_gate"] = paired(differences, by_dataset, rng)

    mode_report = {}
    for name, forced in (("emitted", False), ("forced", True)):
        selected = sorted(qid for qid in gates["lexical"] if records[qid]["forced"] == forced)
        if not selected:
            continue
        deltas = {}
        separate = {}
        for mode in ("no_probe", "probe"):
            deltas[mode] = {}
            corrections, regressions = 0, 0
            for qid in selected:
                gold = predictions[qid]["golden_answers"]
                answer = outcomes[qid, mode]["answer"]
                deltas[mode][qid] = _scoring.token_f1(answer, gold) - first_f1[qid]
                em = _scoring.exact_match(answer, gold)
                corrections += em > first_em[qid]
                regressions += em < first_em[qid]
            separate[mode] = {"fix": corrections, "break": regressions,
                              "mean_f1_vs_first": mean(deltas[mode].values())}
        difference = {qid: deltas["probe"][qid] - deltas["no_probe"][qid] for qid in selected}
        mode_report[name] = {
            "n": len(selected), **separate,
            "probe_minus_no_probe": paired(difference, {name: selected}, rng),
        }
    return {
        "n": len(records), "eligible": len(eligible), "strata": allocation["strata"],
        "first_macro_f1": macro(first_f1, by_dataset), "gates": policy_report, "probe_ablation": mode_report,
        "confidence_cost": {"prefills": len(conf),
                            "mean_scored_tokens_per_question": sum(
                                row["prefix_tokens"] + row["answer_tokens"] for row in conf.values()
                            ) / len(records)},
    }


def exposure_report(run: Path, corpus, model: str) -> tuple[dict, list[dict]]:
    predictions = load_records(run / "predictions.jsonl")
    traces = load_records(run / "traces.jsonl")
    if predictions.keys() != traces.keys():
        raise ValueError(f"{run}: missing exposure trajectories")
    groups = defaultdict(list)
    candidates = []
    for qid, prediction in sorted(predictions.items()):
        case, arms = review_trace(traces[qid])
        if not case["eligible"]:
            continue
        if case["matched"]:
            raise ValueError(f"{qid}: the development exposure study required an unmatched first answer")
        first = case["first"]
        gold = prediction["golden_answers"]
        first_correct = bool(_scoring.exact_match(first, gold))
        row = {"qid": qid, "question": prediction["question"], "answer": first}
        probes = {}
        for query in ("question", "answer"):
            passages = []
            pids = arms[f"{query}_hidden"]["probe_pids"]
            if pids != arms[f"{query}_visible"]["probe_pids"]:
                raise ValueError(f"{qid}: passages differ across the two exposure conditions")
            for pid in pids:
                title, passage = corpus.get(pid)
                passages.append({"pid": pid, "title": title, "text": passage})
            probes[query] = passages
        question_only = evidence_for({**row, "passages": probes["question"]}).grounded(first)
        row["passages"] = probes["answer"]
        new_evidence = evidence_for(row)
        first_after_probe = new_evidence.grounded(first)
        if first_after_probe:
            candidates.append({**row, "model": model, "first_correct": first_correct})
        for exposure in ("hidden", "visible"):
            arm = arms[f"answer_{exposure}"]
            selected, proposal = arm["answer"], arm["proposal"]
            if max(map(len, (first, selected, proposal))) >= 300:
                raise ValueError(f"{qid}: a truncated answer prevents verification of match decisions")
            if selected != first and selected != proposal:
                raise ValueError(f"{qid}: selected answer differs from both first answer and proposal")
            # A changed selection certifies acceptance. A literal copy was unmatched
            # before this probe, so its acceptance can be recovered from the probe alone.
            accepted = selected == proposal and (selected != first or proposal_matched(proposal, new_evidence))
            proposed = _scoring.normalize_answer(proposal)
            repeated = bool(proposed) and proposed == _scoring.normalize_answer(first)
            groups[first_correct, exposure].append({
                "first_matched_question_only": question_only,
                "first_matched_after_probe": first_after_probe,
                "repeated": repeated,
                "repeated_and_matched": repeated and accepted,
                "proposal_matched": accepted,
                "final_correct": bool(_scoring.exact_match(selected, gold)),
            })

    report = {}
    for (correct, exposure), rows in sorted(groups.items()):
        label = "correct_first" if correct else "wrong_first"
        report.setdefault(label, {})[exposure] = {
            "n": len(rows),
            **{key: sum(row[key] for row in rows) for key in rows[0]},
        }
    return report, candidates


def audit_sample(candidates: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in candidates:
        groups[row["model"], row["first_correct"]].append(row)
    sample = []
    for (_, correct), rows in sorted(groups.items()):
        ordered = sorted(rows, key=lambda row: audit_id(row))
        sample.extend(ordered[:4 if correct else 12])
    return sorted(sample, key=audit_id)


def audit_packet(sample: list[dict], output: Path) -> None:
    columns = ["audit_id", "question", "first_answer"]
    for i in range(1, PROBE_K + 1):
        columns.extend([f"passage_{i}_id", f"passage_{i}_title", f"passage_{i}_text"])
    columns.extend(["relation_label", "supporting_quote_and_passage", "notes", "reviewer"])
    with output.open("x", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        for row in sample:
            entry = {"audit_id": audit_id(row), "question": row["question"], "first_answer": row["answer"]}
            for i, passage in enumerate(row["passages"], 1):
                entry.update({f"passage_{i}_id": passage["pid"], f"passage_{i}_title": passage["title"],
                              f"passage_{i}_text": passage["text"]})
            writer.writerow(entry)


def annotation_report(sample: list[dict], annotations: Path) -> dict:
    with annotations.open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    by_id = {row["audit_id"]: row for row in rows}
    if by_id.keys() != {audit_id(row) for row in sample} or len(rows) != len(sample):
        raise ValueError("The annotations must cover the sampled cases exactly once")
    labels = ("supports", "partial", "mention_only", "contradicts")
    by_first = {"correct_first": Counter(), "wrong_first": Counter()}
    for case in sample:
        row = by_id[audit_id(case)]
        label = row["relation_label"]
        if label not in labels or not row["reviewer"]:
            raise ValueError(f"{row['audit_id']}: missing review label or reviewer")
        quote_locator, quote = row["supporting_quote_and_passage"].split(": ", 1)
        if not any(
            quote_locator == f"P{i} (corpus ID {passage['pid']})" and quote in passage["text"]
            for i, passage in enumerate(case["passages"], 1)
        ):
            raise ValueError(f"{row['audit_id']}: the audit quotation does not match a probe passage")
        group = "correct_first" if case["first_correct"] else "wrong_first"
        by_first[group][label] += 1
    return {
        "n": len(sample),
        "reviewers": sorted({row["reviewer"] for row in rows}),
        "counts": {label: sum(counts[label] for counts in by_first.values()) for label in labels},
        "by_first_em": {group: {label: counts[label] for label in labels} for group, counts in by_first.items()},
    }


def audit_id(row: dict) -> str:
    return hashlib.sha256(f"author-relation-audit/2026/{row['model']}/{row['qid']}".encode()).hexdigest()[:12]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    gates = subparsers.add_parser("gates")
    gates.add_argument("run", type=Path)
    gates.add_argument("seed_run", type=Path)
    gates.add_argument("checkpoints", type=Path)
    gates.add_argument("output", type=Path)
    exposure = subparsers.add_parser("exposure")
    exposure.add_argument("qwen", type=Path)
    exposure.add_argument("llama", type=Path)
    exposure.add_argument("assets", type=Path)
    exposure.add_argument("output", type=Path)
    exposure.add_argument("--audit-packet", type=Path)
    exposure.add_argument("--annotations", type=Path)
    args = parser.parse_args()
    if args.command == "gates":
        report = gate_report(args.run, args.seed_run, args.checkpoints)
    else:
        corpus = Corpus(args.assets)
        qwen_report, qwen_cases = exposure_report(args.qwen, corpus, "Qwen3-8B")
        llama_report, llama_cases = exposure_report(args.llama, corpus, "Llama-3.1-8B")
        report = {"Qwen3-8B": qwen_report, "Llama-3.1-8B": llama_report}
        sample = audit_sample(qwen_cases + llama_cases)
        if args.audit_packet:
            audit_packet(sample, args.audit_packet)
        if args.annotations:
            report["relation_audit"] = annotation_report(sample, args.annotations)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
