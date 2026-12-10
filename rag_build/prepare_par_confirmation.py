"""Freeze question IDs for a second, disjoint PAR allocation evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import unicodedata
from pathlib import Path

from make_splits import HELDOUT_SOURCES

HERE = Path(__file__).resolve().parent
SEED = 27112026
N_CONFIRM = 3125


def question_key(question: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", question).casefold() if ch.isalnum())


def records(path: Path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)


def fingerprint(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--questions", type=int, default=N_CONFIRM)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--exclude", action="append", type=Path, default=[], help="An additional earlier split directory")
    parser.add_argument("--exclude-training-index", type=Path, help="Also exclude normalized text from the pinned Search-R1 training index")
    args = parser.parse_args()
    output = args.output
    if output.exists():
        raise FileExistsError(output)
    if args.questions < 6 or any(not p.is_dir() for p in args.exclude):
        parser.error("Choose at least six questions and existing exclusion directories")
    raw = HERE / "raw/qa"
    resources = HERE.parent / "tasks/agentic_rag/resources"
    old_directories = (resources / "search", resources / "demos", HERE / "heldout/test500",
                       HERE / "heldout/smoke21", HERE / "test_small", *(path.resolve() for path in args.exclude))
    excluded_ids, excluded_text = set(), set()
    for directory in old_directories:
        for path in directory.glob("*.jsonl"):
            for row in records(path):
                excluded_ids.add((path.stem, str(row["id"])))
                excluded_text.add(question_key(row["question"]))
    training_keys = set()
    if args.exclude_training_index:
        from check_par_search_r1_training import digest_question, read_index

        training, sources = read_index(args.exclude_training_index)
        training_keys = set().union(*sources.values())

    reports = {}
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".confirmation-") as scratch:
        build = Path(scratch) / "split"
        build.mkdir()
        datasets = sorted(set(HELDOUT_SOURCES) - {"bamboogle"})
        per_dataset, residue = divmod(args.questions, len(datasets))
        for i, dataset in enumerate(datasets):
            source = raw / (HELDOUT_SOURCES[dataset] + ".jsonl")
            size = per_dataset + int(i < residue)
            ordered = sorted(records(source), key=lambda r: (
                hashlib.sha256(f"{args.seed}/{dataset}/{r['id']}".encode()).digest(), str(r["id"]), r["question"],
            ))
            chosen = []
            for row in ordered:
                key = question_key(row["question"])
                identity = (dataset, str(row["id"]))
                if not key or not row.get("golden_answers") or key in excluded_text or identity in excluded_ids:
                    continue
                if training_keys and digest_question(key) in training_keys:
                    continue
                chosen.append({"id": identity[1], "question": row["question"].strip(),
                               "golden_answers": row["golden_answers"]})
                excluded_text.add(key)
                excluded_ids.add(identity)
                if len(chosen) == size:
                    break
            if len(chosen) != size:
                raise ValueError(f"{dataset}: only {len(chosen)}/{size} disjoint questions")
            path = build / f"{dataset}.jsonl"
            with path.open("w", encoding="utf-8") as target:
                for row in chosen:
                    target.write(json.dumps(row, ensure_ascii=False) + "\n")
            reports[dataset] = {"questions": size, "source": str(source.relative_to(HERE)),
                                "source_sha256": fingerprint(source), "sample_sha256": fingerprint(path)}
        manifest = {"questions": args.questions, "selection_seed": args.seed, "datasets": reports,
                    "excluded_split_paths": [str(p.relative_to(HERE.parent)) if p.is_relative_to(HERE.parent) else p.name
                                             for p in old_directories],
                    "deduplication": "Dataset/source ID and NFKC casefolded alphanumeric question text, including across datasets."}
        if args.exclude_training_index:
            manifest["training_exclusion"] = {"source_sha256": training["parquet_sha256"],
                                              "index_manifest_sha256": fingerprint(args.exclude_training_index / "index.json")}
        (build / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        build.rename(output)
    print(output, {name: report["questions"] for name, report in reports.items()}, flush=True)


if __name__ == "__main__":
    main()
