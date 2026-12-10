"""Check FlashRAG questions against the released Search-R1 PPO training split."""

from __future__ import annotations

import argparse
import hashlib
from collections import Counter
from pathlib import Path

from analyze_par_budget_interventions import read
from analyze_par_routing import write_json
from evaluate import load_questions
from prepare_par_confirmation import fingerprint, question_key

REVISION = "b7d80abfee334a7a91cb377544f09180d58b34f6"
TRAIN_URL = f"https://huggingface.co/datasets/PeterJinGo/nq_hotpotqa_train/resolve/{REVISION}/train.parquet"
TRAIN_SHA256 = "c3cc21e862a8469105de666101578cbff23cdc77e91a803cef102622c89cc4f6"
TRAIN_COUNTS = {"hotpotqa": 90447, "nq": 79168}
WIDTH = 8


def digest_question(key):
    return hashlib.sha256(key.encode()).digest()[:WIDTH]


def build_index(parquet, output):
    import pyarrow.parquet as pq

    if fingerprint(parquet) != TRAIN_SHA256:
        raise ValueError("Use the pinned official Search-R1 train.parquet")
    training = pq.ParquetFile(parquet)
    keys, ids = {d: set() for d in TRAIN_COUNTS}, {d: set() for d in TRAIN_COUNTS}
    known, counts = {}, Counter()
    for batch in training.iter_batches(columns=["data_source", "id", "question", "extra_info"]):
        for row in batch.to_pylist():
            dataset = row["data_source"]
            if row["extra_info"]["split"] != "train" or dataset not in TRAIN_COUNTS:
                raise ValueError("Unexpected training row")
            counts[dataset] += 1
            ids[dataset].add(row["id"])
            key = question_key(row["question"])
            digest = digest_question(key)
            if not key or known.setdefault(digest, key) != key:
                raise ValueError("Empty question or fingerprint collision in the released training data")
            keys[dataset].add(digest)
    if dict(counts) != TRAIN_COUNTS or any(ids[d] != {f"train_{i}" for i in range(n)} for d, n in counts.items()):
        raise ValueError("Wrong row counts or incomplete dataset-local training IDs")
    output.mkdir(parents=True, exist_ok=True)
    metadata = {"source": TRAIN_URL, "parquet_sha256": TRAIN_SHA256,
                "question_key": "NFKC casefolded alphanumeric text",
                "hash": "First 8 bytes of SHA-256, checked for collisions within train",
                "training_id_pattern": "Dataset-local train_0 through train_(n-1)", "sources": {}}
    for dataset in TRAIN_COUNTS:
        path = output / f"{dataset}.bin"
        path.write_bytes(b"".join(sorted(keys[dataset])))
        metadata["sources"][dataset] = {"rows": counts[dataset], "unique_texts": len(keys[dataset]),
                                        "filename": path.name, "index_sha256": fingerprint(path)}
    write_json(output / "index.json", metadata)


def read_index(index):
    data = read(index / "index.json")
    if (data["source"] != TRAIN_URL or data["parquet_sha256"] != TRAIN_SHA256 or
            {d: row["rows"] for d, row in data["sources"].items()} != TRAIN_COUNTS):
        raise ValueError("Unexpected training index provenance")
    lookup = {}
    for dataset, row in data["sources"].items():
        path = index / row["filename"]
        payload = path.read_bytes()
        values = [payload[i:i + WIDTH] for i in range(0, len(payload), WIDTH)]
        if (len(payload) % WIDTH or len(values) != row["unique_texts"] or sorted(set(values)) != values
                or fingerprint(path) != row["index_sha256"]):
            raise ValueError(f"Incomplete fingerprint index for {dataset}")
        lookup[dataset] = set(values)
    return data, lookup


def compare(split, index):
    data, lookup = read_index(index)
    ids = {d: {f"train_{i}" for i in range(n)} for d, n in TRAIN_COUNTS.items()}
    by_dataset, matches = {}, []
    for row in load_questions(split):
        dataset = row["dataset"]
        counts = by_dataset.setdefault(dataset, {"questions": 0, "id_matches": 0, "text_matches": 0,
                                                 "text_matches_by_training_source": dict.fromkeys(TRAIN_COUNTS, 0)})
        key = digest_question(question_key(row["question"]))
        matched = [train for train, index_values in lookup.items() if key in index_values]
        id_overlap = row["source_id"] in ids.get(dataset, ())
        counts["questions"] += 1
        counts["id_matches"] += id_overlap
        counts["text_matches"] += bool(matched)
        for train in matched:
            counts["text_matches_by_training_source"][train] += 1
        if id_overlap or matched:
            matches.append(row["qid"])
    return {"source": data["source"], "training_rows": TRAIN_COUNTS, "evaluated": sum(r["questions"] for r in by_dataset.values()),
            "datasets": by_dataset, "overlapping_ids": sorted(matches)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", type=Path)
    parser.add_argument("index", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--training", type=Path, help="Rebuild the index locally from the pinned train.parquet")
    args = parser.parse_args()
    if args.training:
        build_index(args.training, args.index)
    write_json(args.output, compare(args.split, args.index))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
