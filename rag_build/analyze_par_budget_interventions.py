"""Replay fixed selections and re-optimize the retrospective allocation on resamples."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np

from analyze_par_diagnostics import repair_stages
from analyze_par_heldout_extensions import ARMS
from analyze_par_matched_budgets import MODEL_DIRS, PERCENTAGES, apportion, read_study
from analyze_par_native_study import BOOT_SEED, COST_KEYS
from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY, QUESTION_QUERY
from make_revision_tables import N_BOOT, resample
from par_budget_study import evidence_for, load_records, normalize
from rag_env.scoring import exact_match, normalize_answer, token_f1
from run_par_native_study import MAX_ANSWER_CHARS

GATES = ("lexical", "confidence", "hybrid")
ARM_COMPARISONS = {
    "question_minus_answer_visible": ("question_visible", "answer_visible"),
    "question_minus_answer_hidden": ("question_hidden", "answer_hidden"),
    "show_minus_hide_question": ("question_visible", "question_hidden"),
    "show_minus_hide_answer": ("answer_visible", "answer_hidden"),
}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def interval(point, draws):
    return {"estimate": float(point), "ci95": np.percentile(draws, (2.5, 97.5)).tolist()}


def paired_effects(effects, datasets):
    """Resample question IDs within dataset, sharing each draw across all contrasts."""
    rng = np.random.RandomState(BOOT_SEED)
    bootstrap = np.zeros((N_BOOT, len(effects)))
    point = np.zeros(len(effects))
    offsets = np.arange(N_BOOT)[:, None]
    for ids in datasets.values():
        values = np.array([[effect.get(qid, 0.0) for effect in effects.values()] for qid in ids])
        n = len(ids)
        indices = resample(rng, n) + offsets * n
        counts = np.bincount(indices.ravel(), minlength=N_BOOT * n).reshape(N_BOOT, n)
        bootstrap += counts @ values / n
        point += values.mean(axis=0)
    return {key: interval(point[i] / len(datasets), bootstrap[:, i] / len(datasets))
            for i, key in enumerate(effects)}


def score_answers(predictions, rows, *, use_lexical=True):
    result = {}
    for qid, row in rows.items():
        first = predictions[qid]
        proposal = row["proposal"]
        if use_lexical:
            accepted, answer = row["proposal_matched"], row["answer"]
        else:
            accepted = normalize(proposal) not in {"", "unknown"}
            answer = proposal.strip()[:MAX_ANSWER_CHARS] if accepted else first["answer"]
        em = exact_match(answer, first["golden_answers"])
        normalized = normalize_answer(proposal)
        wrong_repeat = bool(normalized) and normalized == normalize_answer(first["answer"]) and not first["em"]
        result[qid] = {
            "f1": token_f1(answer, first["golden_answers"]) - first["f1"],
            "em_fix": int(em > first["em"]), "em_break": int(em < first["em"]),
            "accepted": int(accepted), "wrong_repeat": int(accepted and wrong_repeat),
            "wrong_fallback": int(not accepted and not first["em"]),
        }
    return result


def summarize(ids, scores, raw):
    counts = {k: sum(scores[qid][k] for qid in ids)
              for k in ("em_fix", "em_break", "accepted", "wrong_repeat", "wrong_fallback")}
    costs = {key: sum(raw[qid][key] for qid in ids) for key in COST_KEYS}
    if any(costs[key] != len(ids) for key in ("llm_calls", "retrieval_calls")):
        raise ValueError("Each selected cached review must use one retrieval and one generation")
    return {**counts, "costs": costs, "tokens_per_review": {
        key: costs[key] / len(ids) for key in ("prompt_tokens", "generated_tokens")}}


def difference(left, right):
    if left.keys() != right.keys():
        raise ValueError("The paired comparison must hold question IDs fixed")
    return {qid: left[qid] - right[qid] for qid in left}


def review_replay(study, arms, selections, *, acceptance=False):
    # The routing gate always uses the archived first-answer ranking. The
    # reviewer inputs and final-answer rule can change within that selection.
    scored = {arm: score_answers(study["predictions"], rows) for arm, rows in arms.items()}
    recorded = {}
    effects = {}
    for policy, ids in selections.items():
        rows = {arm: summarize(ids, scored[arm], raw) for arm, raw in arms.items()}
        gains = {arm: {q: scores[q]["f1"] for q in ids} for arm, scores in scored.items()}
        comparisons = {name: difference(gains[left], gains[right]) for name, (left, right) in ARM_COMPARISONS.items()
                       if left in gains and right in gains}
        effects.update({(policy, arm): effect for arm, effect in {**gains, **comparisons}.items()})
        recorded[policy] = {"reviews": len(ids), "arms": rows, "paired_macro_f1": dict.fromkeys(comparisons)}
    result = {"gates": recorded}
    if acceptance:
        unrestricted = {arm: score_answers(study["predictions"], rows, use_lexical=False) for arm, rows in arms.items()}
        # Include a replay of all eligible states to expose changes the
        # 10% lexical selection might omit.
        for policy, ids in (("lexical", selections["lexical"]), ("all_eligible", sorted(study["reviews"]))):
            rules = {}
            for arm, raw in arms.items():
                scores = unrestricted[arm]
                rules[arm] = {"lexical": summarize(ids, scored[arm], raw),
                              "accept_any": summarize(ids, scores, raw)}
                effects[(policy, arm, "accept_any")] = {q: scores[q]["f1"] for q in ids}
                effects[(policy, arm, "accept_any_minus_lexical")] = {
                    q: scores[q]["f1"] - scored[arm][q]["f1"] for q in ids}
                if policy == "all_eligible":
                    effects[(policy, arm)] = {q: scored[arm][q]["f1"] for q in ids}
            result.setdefault("acceptance", {})[policy] = {"reviews": len(ids), "arms": rules}
    bands = paired_effects(effects, study["datasets"])
    for policy, table in recorded.items():
        for arm, fields in table["arms"].items():
            fields["delta_macro_f1"] = bands[policy, arm]
        table["paired_macro_f1"] = {name: bands[policy, name] for name in table["paired_macro_f1"]}
    for policy, table in result.get("acceptance", {}).items():
        for arm, fields in table["arms"].items():
            fields["lexical"]["delta_macro_f1"] = bands[policy, arm]
            fields["accept_any"]["delta_macro_f1"] = bands[policy, arm, "accept_any"]
            fields["accept_any_minus_lexical"] = bands[policy, arm, "accept_any_minus_lexical"]
    return result


def quota_split(total, eligible, forced):
    """Largest remainders for two answer types. Exact ties favor emitted."""
    if np.any(eligible < total):
        raise ValueError("An oracle resample has insufficient eligible copies for its dataset quota")
    capacity = np.maximum(eligible, 1)
    base, residue = np.divmod(total * forced, capacity)
    forced_seats = base + (2 * residue > capacity)
    return total - forced_seats, forced_seats


def reselect_oracle(studies, reported, *, pair=(QUESTION_QUERY, ANSWER_QUERY, "question_minus_answer")):
    left, right, contrast = pair
    base = studies[right]
    datasets = base["datasets"]
    sizes = {dataset: len(ids) for dataset, ids in datasets.items()}
    counts = {pct: (sum(sizes.values()) * pct + 50) // 100 for pct in PERCENTAGES}
    quotas = {pct: apportion(count, sizes) for pct, count in counts.items()}
    rng = np.random.RandomState(BOOT_SEED)
    routes = (left, right)
    values = {(pct, route): np.zeros(N_BOOT + 1) for pct in PERCENTAGES for route in routes}
    for dataset, ids in datasets.items():
        n = len(ids)
        # Row zero supplies the observed point estimate. All subsequent rows
        # preserve the total dataset size and treat repeats as distinct copies.
        draws = np.vstack((np.arange(n), resample(rng, n)))
        eligible = np.array([q in base["gains"] for q in ids])[draws]
        forced = np.array([base["checkpoints"][q]["forced"] for q in ids])[draws]
        seats = {pct: quota_split(quotas[pct][dataset], eligible.sum(axis=1), (eligible & forced).sum(axis=1))
                 for pct in PERCENTAGES}
        for route in routes:
            gains = np.array([studies[route]["gains"].get(q, 0.0) for q in ids])[draws]
            for kind in (False, True):
                max_seats = max(int(s[kind].max()) for s in seats.values())
                if not max_seats:
                    continue
                masked = np.where(eligible & (forced == kind), gains, -np.inf)
                top = np.partition(masked, n - max_seats, axis=1)[:, -max_seats:]
                prefix = np.pad(np.cumsum(np.sort(top, axis=1)[:, ::-1], axis=1), ((0, 0), (1, 0)))
                for pct in PERCENTAGES:
                    values[pct, route] += prefix[np.arange(len(draws)), seats[pct][kind]] / (n * len(datasets))

    levels = {}
    for pct in PERCENTAGES:
        bands = {r: interval(values[pct, r][0], values[pct, r][1:]) for r in routes}
        archived = next(row for row in reported if row["percent"] == pct)
        for route in routes:
            if not math.isclose(bands[route]["estimate"], archived[route], abs_tol=1e-12):
                raise ValueError("Observed oracle does not reproduce the recorded optimum")
        delta = values[pct, left] - values[pct, right]
        levels[str(pct)] = {"reviews": counts[pct], **bands, contrast: interval(delta[0], delta[1:])}
    changes = {route: values[15, route] - values[5, route] for route in routes}
    return {"levels": levels, "fifteen_minus_five": {route: interval(delta[0], delta[1:])
                                                    for route, delta in changes.items()}}


def unmatched_confidence_terciles(study):
    """Stratify eligible unmatched answers into three equal native-confidence terciles."""
    items = []
    for qid, review in sorted(study["reviews"].items()):
        ckpt = study["checkpoints"][qid]
        if evidence_for(ckpt).grounded(ckpt["answer"]):
            continue
        pred = study["predictions"][qid]
        items.append((ckpt["mean_logprob"], qid, pred["f1"], study["gains"][qid],
                      study["fixes"][qid], study["breaks"][qid]))
    items.sort(key=lambda row: (row[0], row[1]))
    k = len(items) // 3
    slices = (("lowest", items[:k]), ("middle", items[k:2 * k]), ("highest", items[2 * k:]))
    out = {}
    for label, group in slices:
        n = len(group)
        out[label] = {
            "n": n,
            "mean_logprob": float(sum(r[0] for r in group) / n) if n else 0.0,
            "mean_first_f1": float(sum(r[2] for r in group) / n) if n else 0.0,
            "sum_f1_gain": float(sum(r[3] for r in group)),
            "em_fix": int(sum(r[4] for r in group)),
            "em_break": int(sum(r[5] for r in group)),
        }
    return out


def analyze(native: Path, runs: Path):
    routing = runs / "routing_study"
    result = {"bootstrap_draws": N_BOOT, "seed": BOOT_SEED, "cohorts": {}}
    sources = (("original", native, runs / "query_only", runs / "submission"),
               ("confirmation", routing / "confirmation", routing / "confirmation_questions", routing / "confirm_queries"))
    for cohort, seeds, question, allocations in sources:
        plan = read(allocations / "allocations.json")["10"]
        reported = read(allocations / "analysis.json")["levels"]
        ten = next(row for row in reported if row["percent"] == 10)
        results = {}
        for model, folder in MODEL_DIRS.items():
            qa = read_study(seeds / folder)
            q = read_study(seeds / folder, question / folder / "question_only.jsonl")
            if q["datasets"] != qa["datasets"] or q["strata"] != qa["strata"]:
                raise ValueError("Query interventions must share checkpoints and eligibility")
            selections = {gate: plan[model][ANSWER_QUERY][gate] for gate in GATES}
            for gate, ids in selections.items():
                if (ids != plan[model][QUESTION_QUERY][gate] or len(set(ids)) != ten["review_count"]
                        or len(ids) != len(set(ids)) or not qa["reviews"].keys() >= set(ids)):
                    raise ValueError(f"{cohort}/{model}/{gate}: invalid common allocation")
            arms = {"question_visible": q["reviews"], "answer_visible": qa["reviews"]}
            practical = review_replay(qa, arms, selections, acceptance=(cohort == "confirmation"))
            for gate, rows in practical["gates"].items():
                for arm, route in (("question_visible", QUESTION_QUERY), ("answer_visible", ANSWER_QUERY)):
                    expected = ten["models"][model][route]["policies"][gate]["delta_macro_f1"]["estimate"]
                    if not math.isclose(rows["arms"][arm]["delta_macro_f1"]["estimate"], expected, abs_tol=1e-12):
                        raise ValueError(f"{cohort}/{model}/{gate}: archived allocation results changed")
            originals = [{"percent": row["percent"], **{
                route: row["models"][model][route]["policies"]["oracle"]["delta_macro_f1"]["estimate"]
                for route in (QUESTION_QUERY, ANSWER_QUERY)}} for row in reported]
            results[model] = {"questions": len(qa["predictions"]), "eligible": len(qa["reviews"]),
                              "matched_visible": practical, "oracle_reselected": reselect_oracle({
                                  QUESTION_QUERY: q, ANSWER_QUERY: qa}, originals),
                              "unmatched_confidence_terciles": unmatched_confidence_terciles(qa)}
            if cohort == "original":
                directory = runs / ("factorial" if model == "qwen" else "semantic") / folder
                factorial = load_records(directory / "factorial.jsonl")
                if factorial.keys() != qa["reviews"].keys():
                    raise ValueError("Incomplete paired factorial cache")
                factorial_arms = {arm: {qid: row["reviews"][arm] for qid, row in factorial.items()} for arm in ARMS}
                results[model]["factorial"] = review_replay(qa, factorial_arms, selections, acceptance=True)
                visible_with_passages = {
                    QUESTION_QUERY: {qid: {**row["reviews"]["question_visible"], "passages": row["probes"]["question"]}
                                     for qid, row in factorial.items()},
                    ANSWER_QUERY: {qid: {**row["reviews"]["answer_visible"], "passages": row["probes"]["answer"]}
                                   for qid, row in factorial.items()},
                }
                stages = repair_stages(qa["checkpoints"], qa["predictions"], visible_with_passages)
                results[model]["factorial_repair_stages"] = {
                    route: {k: v for k, v in counts.items() if k not in ("repair_ids", "break_ids")}
                    for route, counts in stages.items()
                }
        result["cohorts"][cohort] = results
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("experiments", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_json(args.output, analyze(args.native, args.experiments))
    print(args.output, flush=True)


if __name__ == "__main__":
    main()
