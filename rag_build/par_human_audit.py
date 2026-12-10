"""Prepare independent relation and answer-reference audits for the fixed 32 cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from analyze_par_budget_study import audit_id, audit_sample, exposure_report
from analyze_par_evidence_review import read_jsonl
from rag_env.retriever import Corpus

HERE = Path(__file__).resolve().parent
RELATIONS = ("supports", "partial", "mention_only", "contradicts", "insufficient")
ANSWERS = ("equivalent", "different", "valid_alternative", "uncertain")
VOLUNTEERS = ("a", "b")
INSTRUCTIONS = """PAR evidence and answer audit

The 32 examples form a fixed {cohort} sample. The question, first answer
and three evidence passages are shown without the model or its score. Annotators work separately. Each uses the files assigned to them.

Phase 1. Relation in the retrieved evidence

Read the question, the first answer, and the three passages. Judge the
relation asked in the question together with the entities and qualifiers.
Use only the provided passages. Record one of the following labels.

supports          The passages establish the complete answer to the question.
partial           They establish part of the requested fact or a necessary link.
mention_only      They mention the answer or topic but give no supporting link.
contradicts       They provide evidence for an incompatible answer or relation.
insufficient      There is too little relevant material to assess the relation.

For supports, partial, mention_only and contradicts, give a corpus passage ID
and quote text verbatim. If a decision requires several passages, cite the
other IDs in the rationale. Explain every judgment in the rationale column.
Return or lock the relation labels before opening the next set of files.

Phase 2. Reference answers and aliases

Compare the same first answer with the reference strings under the question.
Use equivalent for the same answer with spelling, alias, date or formatting
variation. Use different for a wrong answer. Use valid_alternative for a
correct distinct answer omitted by the references and document its basis.
Use uncertain when the question, evidence or references leave doubt. Give a
rationale for each decision. Preserve phase 1 labels even when a reference
changes your view of answer correctness. Annotators submit separate files.

A third reviewer can resolve disagreements after both passes. The scoring
script reports the original agreement and label marginals. It preserves the
individual decisions and uses anonymous annotator codes.
"""


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, fields: list[str], rows: list[dict]) -> None:
    with path.open("x", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def fixed_sample() -> tuple[dict, dict]:
    corpus = Corpus(HERE / "assets")
    candidates = []
    predictions = {}
    for model, run in (("Qwen3-8B", "dev_qwen"), ("Llama-3.1-8B", "dev_llama")):
        root = HERE / "eval_runs" / run / "par_evidence_audit"
        _, cases = exposure_report(root, corpus, model)
        candidates.extend(cases)
        predictions[model] = read_jsonl(root / "predictions.jsonl")
    sample = {audit_id(row): row for row in audit_sample(candidates)}
    existing = read_csv(HERE / "eval_runs/par_budget_controls/author_relation_audit.csv")
    if len(sample) != 32 or set(sample) != {row["audit_id"] for row in existing}:
        raise ValueError("The new annotator files must preserve the original anonymous sample")
    gold = {case: predictions[row["model"]][row["qid"]]["golden_answers"] for case, row in sample.items()}
    return sample, gold


def prepare(output: Path, sample, gold, *, cohort: str = "development-set") -> None:
    output.mkdir(parents=True, exist_ok=True)
    (output / "phase_1_relation").mkdir()
    (output / "phase_2_alias").mkdir()
    (output / "instructions.txt").write_text(INSTRUCTIONS.format(cohort=cohort), encoding="utf-8")
    fields = ["audit_id", "question", "first_answer"]
    passage_fields = [f"passage_{i}_{key}" for i in range(1, 4) for key in ("id", "title", "text")]
    for annotator in VOLUNTEERS:
        order = sorted(sample, key=lambda case: hashlib.sha256(f"{annotator}/{case}".encode()).digest())
        relations, answers = [], []
        for case in order:
            row = sample[case]
            shared = {"audit_id": case, "question": row["question"], "first_answer": row["answer"]}
            evidence = {f"passage_{i}_{key}": p["pid" if key == "id" else key]
                        for i, p in enumerate(row["passages"], 1) for key in ("id", "title", "text")}
            relations.append({**shared, **evidence})
            answers.append({**shared, "gold_answers_json": json.dumps(gold[case], ensure_ascii=False), **evidence})
        write_csv(output / "phase_1_relation" / f"annotator_{annotator}.csv",
                  fields + passage_fields + ["relation_label", "evidence_passage_id", "verbatim_excerpt", "rationale"],
                  relations)
        write_csv(output / "phase_2_alias" / f"annotator_{annotator}.csv",
                  fields + ["gold_answers_json"] + passage_fields + ["answer_label", "rationale"], answers)


def agreement(labels_a, labels_b, labels):
    overlap = labels_a.keys() & labels_b.keys()
    counts = {code: Counter(values.values()) for code, values in zip(VOLUNTEERS, (labels_a, labels_b), strict=True)}
    result = {"completed": {k: sum(v.values()) for k, v in counts.items()}, "jointly_labeled": len(overlap)}
    if len(overlap) != 32:
        return result
    n = len(overlap)
    observed = sum(labels_a[case] == labels_b[case] for case in overlap) / n
    expected = sum(counts["a"][k] * counts["b"][k] for k in labels) / n**2
    return {**result, "counts": {code: dict(c) for code, c in counts.items()}, "agreement": observed,
            "cohens_kappa": None if expected == 1 else (observed - expected) / (1 - expected),
            "disagreements": sorted(case for case in overlap if labels_a[case] != labels_b[case])}


def report(output, sample, gold):
    result = {}
    for phase, options in (("phase_1_relation", RELATIONS), ("phase_2_alias", ANSWERS)):
        relation = phase == "phase_1_relation"
        code = "relation_label" if relation else "answer_label"
        labels = {}
        for annotator in VOLUNTEERS:
            rows = read_csv(output / phase / f"annotator_{annotator}.csv")
            if len(rows) != len(sample) or {r["audit_id"] for r in rows} != set(sample):
                raise ValueError(f"{phase}/{annotator}: the fixed sample has changed")
            accepted = {}
            for row in rows:
                case = row["audit_id"]
                source = sample[case]
                if row["question"] != source["question"] or row["first_answer"] != source["answer"]:
                    raise ValueError(f"{case}: the question or first answer changed")
                if not relation and json.loads(row["gold_answers_json"]) != gold[case]:
                    raise ValueError(f"{case}: the reference answer strings changed")
                label = row[code].strip()
                if not label:
                    continue
                if label not in options or not row["rationale"].strip():
                    raise ValueError(f"{case}: add a valid label and rationale")
                if relation and label != "insufficient":
                    quote = row["verbatim_excerpt"].strip()
                    pid = row["evidence_passage_id"].strip()
                    if not quote or not any(pid == str(p["pid"]) and (quote in p["text"] or quote in p["title"])
                                            for p in source["passages"]):
                        raise ValueError(f"{case}: the cited ID and quote must occur in the provided passage")
                accepted[case] = label
            labels[annotator] = accepted
        result[phase] = agreement(labels["a"], labels["b"], options)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("prepare", "report"))
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    sample, gold = fixed_sample()
    if args.command == "prepare":
        prepare(args.output, sample, gold)
    else:
        print(json.dumps(report(args.output, sample, gold), indent=2))


if __name__ == "__main__":
    main()
