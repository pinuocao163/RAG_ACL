"""Sample the search split, the few-shot demo pool and the sealed held-out test split.

search/demos come only from *train* splits and go into the task tree; the held-out split
uses the standard evaluation sets (as in Search-R1/FlashRAG) and stays outside the task
tree and the agent image.
"""

import json
import random
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW = HERE / "raw/qa"
TASK = HERE.parent / "tasks/agentic_rag/resources"
HELDOUT = HERE / "heldout"
SEED = 2026

SEARCH_SIZES = {"hotpotqa": 200, "2wikimultihopqa": 200, "musique": 200, "nq": 100, "triviaqa": 100}
DEMOS_PER_DATASET = 50
HELDOUT_SOURCES = {
    "nq": "nq/test",
    "triviaqa": "triviaqa/test",
    "popqa": "popqa/test",
    "hotpotqa": "hotpotqa/dev",
    "2wikimultihopqa": "2wikimultihopqa/dev",
    "musique": "musique/dev",
    "bamboogle": "bamboogle/test",
}
HELDOUT_PER_DATASET = 500


def read(name: str) -> list[dict]:
    with open(RAW / f"{name}.jsonl", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    return [
        {"id": str(r["id"]), "question": r["question"].strip(), "golden_answers": r["golden_answers"]}
        for r in rows
        if r.get("question") and r.get("golden_answers")
    ]


def write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    rng = random.Random(SEED)
    heldout_questions = set()
    for dataset, source in HELDOUT_SOURCES.items():
        rows = read(source)
        sample = rows if len(rows) <= HELDOUT_PER_DATASET else rng.sample(rows, HELDOUT_PER_DATASET)
        heldout_questions.update(r["question"].lower() for r in rows)
        write(HELDOUT / "test500" / f"{dataset}.jsonl", sample)
        print(f"heldout {dataset}: {len(sample)} of {len(rows)}")
    for dataset, size in SEARCH_SIZES.items():
        rows = [r for r in read(f"{dataset}/train") if r["question"].lower() not in heldout_questions]
        picked = rng.sample(rows, size + DEMOS_PER_DATASET)
        write(TASK / "search" / f"{dataset}.jsonl", picked[:size])
        write(TASK / "demos" / f"{dataset}.jsonl", picked[size:])
        print(f"search {dataset}: {size}, demos {DEMOS_PER_DATASET} (train pool {len(rows)})")


if __name__ == "__main__":
    main()
