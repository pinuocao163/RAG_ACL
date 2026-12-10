"""Build pre-review verifier rankings from a cache covering every eligible state."""

from __future__ import annotations

import math
from pathlib import Path

from par_budget_study import load_records


def verifier_definitions(use_self_verification: bool) -> dict:
    definitions = {"nli": ("nli_scores.jsonl", "p_entail", ("forward_pairs", "input_tokens"))}
    if use_self_verification:
        definitions["self_verify"] = ("self_verification.jsonl", "p_yes", ("forward_calls", "prompt_tokens", "generated_tokens"))
    return definitions


def add_verifier_rankings(study: dict, scores: Path, definitions: dict) -> dict:
    count = len(study["predictions"])
    scoring = {}
    for gate, (filename, key, costs) in definitions.items():
        values = load_records(scores / filename)
        if values.keys() != study["reviews"].keys():
            raise ValueError(f"{scores.name}/{gate}: scores must cover the complete eligible population")
        if any(row[key] is not None and (not math.isfinite(row[key]) or not 0 <= row[key] <= 1)
               for row in values.values()):
            raise ValueError(f"{scores.name}/{gate}: support probability outside [0, 1]")
        for stratum, group in study["strata"].items():
            study["ranked"][stratum][gate] = sorted(group, key=lambda q: (values[q][key] is None, values[q][key] or 0, q))
        total = {cost: sum(row[cost] for row in values.values()) for cost in costs}
        scoring[gate] = {"unavailable_probabilities": sum(row[key] is None for row in values.values()),
                         "total": total, "per_question": {key: value / count for key, value in total.items()}}
    return scoring
