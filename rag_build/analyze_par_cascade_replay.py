"""Compare fixed cascade allocations with identical review inputs sharing a completion."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
from statistics import fmean, stdev

from analyze_par_budget_interventions import paired_effects, read
from analyze_par_matched_budgets import MODEL_DIRS
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import load_questions
from par_budget_study import evidence_for, load_records
from prepare_par_confirmation import fingerprint, question_key
from rag_env import Passage
from rag_env.scoring import exact_match, normalize_answer, token_f1
from run_par_repeated_e2e_runs import THINKING_CAP

POST = "postlex_p30_k3"
PRE = "pre_lex_k3"
PROBES = {
    PRE: ("pre_lex_k3", 3),
    "depth0_k3": ("depth0_k3", 3),
    "pre15_top9": ("pre15_top9", 9),
    "qcov_p30_k3": ("pool30_k3", 3),
    POST: ("pool30_k3", 3),
}
VARIANCE_RUN_PAIRS = (
    ("heldout/seed", "heldout/seed_rep2"),
    ("heldout/seed", "par_native_controls/Qwen3-8B"),
    ("heldout/ett", "heldout/ett_rep2"),
    ("heldout/ett_no_sanitization", "heldout/ett_no_sanitization_rep2"),
    ("heldout/search_o1", "heldout/search_o1_rep2"),
    ("heldout_llama/seed", "par_native_controls/Llama-3.1-8B-Instruct"),
)


def baseline(records, ids=None):
    strata = datasets(records, records if ids is None else ids)
    return {outcome: fmean(fmean(records[q][outcome] for q in qs) for qs in strata.values())
            for outcome in ("f1", "em")}


def new_documents(state, probe):
    return [Passage(p["pid"], p["title"], p["text"], p.get("score", 0.0)) for p in probe["passages"]
            if p["pid"] not in {doc["pid"] for doc in state["passages"]}]


def exact_review_key(q, state, probe):
    evidence = evidence_for(state, new_documents(state, probe))
    return q, tuple(p.format() for p in evidence.passages.values())


def review_capacity(state, row, k):
    used = state["usage"]
    remaining = {
        "generated_tokens": 4096 - used["generated_tokens"],
        "passage_slots": 50 - used["passages"],
        "llm_calls": 12 - used["llm_calls"],
        "retrieval_calls": 8 - used["retrieval_calls"],
    }
    if (remaining["generated_tokens"] < THINKING_CAP or remaining["passage_slots"] < k or
            min(remaining["llm_calls"], remaining["retrieval_calls"]) < 1 or row["generated_tokens"] > THINKING_CAP or
            row["prompt_tokens"] > 12288):
        raise ValueError(f"{state['qid']}: a long review exceeded the reported budget")
    return remaining


def run_replay(folder, policies, qids):
    state = load_records(folder / "checkpoints.jsonl")
    pred = load_records(folder / "predictions.jsonl")
    selections = read(folder / "selections.json")
    timings = read(folder / "timings.json")
    strata = datasets(pred, qids)
    cache, keys = {}, {}
    old_effects, shared_effects, details = {}, {}, {}
    added = {}
    n = len(qids)
    for policy in policies:
        selected = selections[policy]
        rows = load_records(folder / f"reviews_{policy}.jsonl")
        probe_policy, k = PROBES[policy]
        probes = load_records(folder / f"probes_{probe_policy}.jsonl")
        if set(selected) != rows.keys() or not rows.keys() <= probes.keys() or len(selected) != n // 10:
            raise ValueError(f"{folder.name}/{policy}: wrong recorded review allocation")
        keys[policy], old_effects[policy], shared_effects[policy] = {}, {}, {}
        transitions, capacities = Counter(), []
        for q in selected:
            review, first = rows[q], pred[q]
            signature = exact_review_key(q, state[q], probes[q])
            keys[policy][q] = signature
            raw_gold = first["golden_answers"]
            if abs(review["f1"] - token_f1(review["answer"], raw_gold)) > 1e-10:
                raise ValueError(f"Incorrect score for {q}")
            reference = cache.setdefault(signature, review)
            old_effects[policy][q] = review["f1"] - first["f1"]
            shared_effects[policy][q] = reference["f1"] - first["f1"]
            transitions["reused"] += reference is not review
            transitions["changed_return"] += review["answer"] != reference["answer"]
            transitions["fix"] += bool(exact_match(reference["answer"], raw_gold)) and not first["em"]
            transitions["break"] += not exact_match(reference["answer"], raw_gold) and bool(first["em"])
            new_count = len(evidence_for(state[q], new_documents(state[q], probes[q])).passages) - len(evidence_for(state[q]).passages)
            if review["new_passages"] != new_count:
                raise ValueError(f"Incorrect deduplicated passage count for {q}")
            added.setdefault(policy, []).append(new_count)
            capacities.append(review_capacity(state[q], review, k))
        review_sec = timings[f"ret_{probe_policy}_seconds"] + timings[f"llm_{policy}_seconds"]
        if probe_policy == "pool30_k3":
            review_sec += timings["feature_scoring_seconds"]
        details[policy] = {
            "reviews": len(rows), "calls_per_question": len(probes) / n, "slots_per_question": k * len(probes) / n,
            "dedup_docs_per_review": fmean(added[policy]),
            "review_input_tokens_per_call": fmean(row["prompt_tokens"] for row in rows.values()),
            "review_generated_tokens_per_call": fmean(row["generated_tokens"] for row in rows.values()),
            "total_input_tokens_per_question": (sum(r["usage"]["prompt_tokens"] for r in state.values()) +
                                                sum(r["prompt_tokens"] for r in rows.values())) / n,
            "total_generated_tokens_per_question": (sum(r["usage"]["generated_tokens"] for r in state.values()) +
                                                     sum(r["generated_tokens"] for r in rows.values())) / n,
            "review_ms_per_question": 1000 * review_sec / n,
            "total_ms_per_question": 1000 * (review_sec + timings["seed_seconds"]) / n,
            "min_remaining": {key: min(r[key] for r in capacities) for key in capacities[0]},
            "same_input_replay": dict(transitions),
        }
    effects = {}
    for policy in policies:
        effects["gain", policy] = shared_effects[policy]
        if policy != POST:
            effects["paired", policy] = {q: shared_effects[POST].get(q, 0) - shared_effects[policy].get(q, 0) for q in qids}
            effects["original", policy] = {q: old_effects[POST].get(q, 0) - old_effects[policy].get(q, 0) for q in qids}
    bands = paired_effects(effects, strata)
    for policy in policies:
        details[policy]["gain_shared"] = bands["gain", policy]
        if policy != POST:
            details[policy]["post_minus_shared"] = bands["paired", policy]
            details[policy]["post_minus_recorded"] = bands["original", policy]
    shared_ids = sorted(q for q in keys[POST].keys() & keys[PRE].keys() if keys[POST][q] == keys[PRE][q])
    if any(effects["paired", PRE][q] != 0 for q in shared_ids):
        raise ValueError("Equal-prompt cases did not cancel")
    difference = effects["paired", PRE]
    dataset_contributions = {d: fmean(difference[q] for q in qs) / len(strata) for d, qs in strata.items()}
    same_input_term = sum(effects["original", PRE][q] / (len(strata) * len(strata[pred[q]["dataset"]]))
                          for q in shared_ids)
    return {"policies": details, "distinct_prompts": len(cache), "shared_prompt_ids_pre_post": len(shared_ids),
            "same_input_term_recorded": same_input_term, "post_minus_pre_by_dataset": dataset_contributions}


def check_disjoint(paths, new_split):
    manifest = read(new_split / "manifest.json")
    latest = load_questions(new_split)
    ids = {q["qid"] for q in latest}
    text = {question_key(r["question"]) for r in latest}
    if len(ids) != len(latest) or len(text) != len(latest) or len(ids) != manifest["questions"]:
        raise ValueError("The new cohort contains duplicates")
    for name, row in manifest["datasets"].items():
        if fingerprint(new_split / f"{name}.jsonl") != row["sample_sha256"]:
            raise ValueError(f"{name}: fresh split fingerprint changed")
    overlap = {}
    for key, source in paths.items():
        previous = load_questions(source)
        n_id = sum(q["qid"] in ids for q in previous)
        n_text = sum(question_key(q["question"]) in text for q in previous)
        if n_id or n_text:
            raise ValueError(f"The new cohort overlaps {key}")
        overlap[key] = {"id": n_id, "text": n_text}
    return {"n": len(latest), "overlap": overlap, "manifest_sha256": fingerprint(new_split / "manifest.json")}


def replay_frozen_bridge(runs, predictions):
    root = runs / "frozen_e2e_bridge"
    plan = read(root / "protocol.json")
    pre = load_records(root / f"reviews_{PRE}.jsonl")
    post = load_records(root / f"reviews_{POST}.jsonl")
    jointly_selected = pre.keys() & post.keys()
    effect = {}
    for q in pre.keys() | post.keys():
        gold = predictions[q]["golden_answers"]
        left = post[q]["answer"] if q in post else predictions[q]["answer"]
        right = pre[q]["answer"] if q in pre else predictions[q]["answer"]
        if q in jointly_selected:
            if pre[q]["prompt_tokens"] != post[q]["prompt_tokens"]:
                raise ValueError("A common frozen review used different prompt lengths")
            left = right
        effect[q] = token_f1(left, gold) - token_f1(right, gold)
    strata = datasets(predictions, plan["question_ids"])
    return {"common_qids": len(jointly_selected), "post_minus_pre": paired_effects({"delta": effect}, strata)["delta"]}


def verify_variance(runs):
    expected = read(runs / "decoding_variance/variance_summary.json")["pairs"]
    outputs = {name: load_records(runs.parent / name / "predictions.jsonl")
               for pair in VARIANCE_RUN_PAIRS for name in pair}
    for pair, ref in zip(VARIANCE_RUN_PAIRS, expected, strict=True):
        a, b = (outputs[name] for name in pair)
        if a.keys() != b.keys():
            raise ValueError(f"The repeated-run question sets differ for {pair}")
        strata = datasets(a, a)
        delta = {d: round(100 * fmean(b[q]["f1"] - a[q]["f1"] for q in qs), 2) for d, qs in strata.items()}
        counts = (sum(normalize_answer(a[q]["answer"]) != normalize_answer(b[q]["answer"]) for q in a),
                  sum(a[q]["em"] != b[q]["em"] for q in a))
        if (len(a) != ref["n"] or counts != (ref["answer_flips"], ref["em_flips"]) or delta != ref["dataset_deltas_pts"]
                or abs(baseline(b)["f1"] - baseline(a)["f1"] - ref["delta_macro_f1"]) > 1e-10):
            raise ValueError(f"The repeated-run variance did not reproduce for {pair}")
    return len(expected)


def analyze(native, runs, splits=None):
    repeated = runs / "repeated_e2e_runs"
    protocol = read(repeated / "protocol.json")
    qids = protocol["question_ids"]
    policies = protocol["policies"]
    per_run = {r["run_id"]: run_replay(repeated / r["run_id"], policies, qids) for r in protocol["runs"]}
    metrics = ("calls_per_question", "slots_per_question", "dedup_docs_per_review", "review_generated_tokens_per_call",
               "total_input_tokens_per_question", "total_generated_tokens_per_question",
               "review_ms_per_question", "total_ms_per_question")
    aggregated = {}
    for policy in policies:
        by_run = [r["policies"][policy] for r in per_run.values()]
        aggregated[policy] = {key: fmean(r[key] for r in by_run) for key in metrics}
        for key in ("gain_shared", "post_minus_shared", "post_minus_recorded"):
            if key in by_run[0]:
                values = [r[key]["estimate"] for r in by_run]
                aggregated[policy][key] = {"mean": fmean(values), "sd": stdev(values)}
    reasoning = runs / "reasoning_review_2048"
    slice1 = set(read(reasoning / "protocol.json")["question_ids"])
    slice2 = set(read(runs / "fresh_cascade_eval/protocol.json")["question_ids"])
    base = {"original": {}, "confirmation": {}}
    for name, folder in MODEL_DIRS.items():
        base["original"][name] = baseline(load_records(native / folder / "predictions.jsonl"))
        base["confirmation"][name] = baseline(load_records(runs / "routing_study/confirmation" / folder / "predictions.jsonl"))
    qbase = runs / "routing_study/confirmation/Qwen3-8B"
    state = load_records(qbase / "checkpoints.jsonl")
    top9 = runs / "e2_cascade_completion"
    top9_plan = read(top9 / "protocol.json")
    minima = {}
    for key, dirpath, filename, k in (
        ("slice1_think", reasoning, "thinking_question_only.jsonl", 3),
        ("slice2_think", runs / "fresh_cascade_eval", "thinking_question_only.jsonl", 3),
        ("slice2_top9", top9, "s2_top9_thinking.jsonl", 9),
    ):
        rows = load_records(dirpath / filename)
        remaining = [review_capacity(state[q], row, k) for q, row in rows.items()]
        minima[key] = {field: min(r[field] for r in remaining) for field in remaining[0]}
    top9_probes = load_records(top9 / "top9_probes_e2.jsonl")
    post_selected = top9_plan["selections_slice2"]["post_lex_21_30"]
    pre_selected = top9_plan["selections_slice2"]["pre_15_oos_10"]
    qonly = load_records(runs / "routing_study/confirmation_questions/Qwen3-8B/question_only.jsonl")
    heldout_costs = {
        "postlex_dedup": fmean(len(new_documents(state[q], qonly[q])) for q in post_selected),
        "top9_dedup": fmean(len(new_documents(state[q], top9_probes[q])) for q in pre_selected),
    }
    report = {
        "baselines": base, "per_run": per_run, "aggregate": aggregated, "budget_minima": minima, "heldout_costs": heldout_costs,
        "verified_variance_pairs": verify_variance(runs),
        "frozen_bridge_shared": replay_frozen_bridge(runs, load_records(qbase / "predictions.jsonl")),
        "cohorts": {"slice1": len(slice1), "slice2": len(slice2), "overlap_slices": len(slice1 & slice2),
                    "confirmation_outside_slices": len(state.keys() - (slice1 | slice2)),
                    "rerun": len(qids), "rerun_in_slice1": len(slice1.intersection(qids)), "rerun_in_slice2": len(slice2.intersection(qids))},
    }
    if splits and "new" in splits:
        report["disjoint"] = check_disjoint({k: v for k, v in splits.items() if k != "new"}, splits["new"])
    from run_par_disjoint_cascade import analyze as disjoint_cascade

    if new_policy := disjoint_cascade(native, runs, runs / "action_validation"):
        report["disjoint_policy"] = new_policy
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--split", action="append", nargs=2, metavar=("NAME", "PATH"), default=[])
    args = parser.parse_args()
    target = args.output / "analysis.json"
    write_json(target, analyze(args.native, args.runs, {k: Path(v) for k, v in args.split}))
    print(target, flush=True)


if __name__ == "__main__":
    main()
