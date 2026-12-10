"""Frozen first-answer states, prompts and quota allocation for the PAR study."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE / "heldout_programs/par_evidence_review/src"), str(HERE / "heldout_task")]

from program import REVIEW_INSTRUCTION, ShownEvidence, format_passages, review_fits
from rag_env import BudgetLimits, Passage
from rag_env.budget import Budget, BudgetUsage
from provenance import normalize

RANDOM_SEED = 2026
MAX_ANSWER_TOKENS = 32
PROBE_K = 3
ANSWER_PREFIX = "\nI must give my final answer now. <answer>"


def load_records(path: Path) -> dict[str, dict]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    records = {row["qid"]: row for row in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate question IDs in {path}")
    return records


def initial_budget(record: dict) -> Budget:
    budget = Budget(BudgetLimits())
    budget.usage = BudgetUsage(**record["usage"])
    return budget


def budget_eligible(record: dict) -> bool:
    return bool(record["answer"].strip()) and review_fits(initial_budget(record))


def evidence_for(record: dict, probe: list[Passage] = ()) -> ShownEvidence:
    evidence = ShownEvidence(record["question"].strip())
    evidence.add_passages([Passage(**row, score=0.0) for row in record["passages"]])
    evidence.add_passages(probe)
    return evidence


def prompt_for(tokenizer, record: dict, evidence: ShownEvidence, *, show_first: bool) -> str:
    documents = format_passages(evidence.passages.values())
    content = (
        f"{REVIEW_INSTRUCTION}\nQuestion: {evidence.question}\n"
        f"<information>\n{documents}\n</information>"
    )
    if show_first:
        content += f"\nEarlier answer (unverified): {record['answer']}"
    chat = tokenizer.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return chat + ANSWER_PREFIX


def proposal_matched(proposal: str, evidence: ShownEvidence) -> bool:
    key = normalize(proposal)
    return bool(key and key != "unknown" and evidence.grounded(proposal))


def choose_gates(
    checkpoints: dict[str, dict], metadata: dict[str, dict], scores: dict[str, dict],
) -> dict:
    if checkpoints.keys() != metadata.keys():
        raise ValueError("Checkpoints and dataset metadata must cover the same questions")
    groups = defaultdict(list)
    lexical = set()
    for qid, record in checkpoints.items():
        if not budget_eligible(record):
            continue
        groups[(metadata[qid]["dataset"], record["forced"])].append(qid)
        if not evidence_for(record).grounded(record["answer"]):
            lexical.add(qid)
    eligible = {qid for group in groups.values() for qid in group}
    if scores.keys() != eligible:
        raise ValueError("Confidence scores must cover exactly the budget-eligible questions")

    random_gate = set()
    confidence_gate = set()
    strata = []
    for (dataset, forced), group in sorted(groups.items()):
        quota = sum(qid in lexical for qid in group)
        random_order = sorted(
            group, key=lambda qid: hashlib.sha256(f"{RANDOM_SEED}/{qid}".encode()).digest(),
        )
        confidence_order = sorted(group, key=lambda qid: (scores[qid]["mean_logprob"], qid))
        random_gate.update(random_order[:quota])
        confidence_gate.update(confidence_order[:quota])
        strata.append({"dataset": dataset, "forced": forced, "eligible": len(group), "quota": quota})
    return {
        "eligible": sorted(eligible),
        "random_seed": RANDOM_SEED,
        "strata": strata,
        "gates": {"lexical": sorted(lexical), "random": sorted(random_gate),
                  "confidence": sorted(confidence_gate)},
    }
