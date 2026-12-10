"""Evaluate locked 10% review allocations on a subset of the new Qwen states."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import numpy as np

from analyze_par_budget_interventions import paired_effects, read
from analyze_par_cascade_replay import POST, PRE, new_documents, review_capacity
from analyze_par_layer_b import post_retrieval_feature_map, predict_ridge_post, select_two_stage, tie_hash
from analyze_par_routing import write_json
from analyze_par_submission import QUESTION_QUERY
from evaluate import configure_offline_environment, load_questions
from par_budget_study import HERE, budget_eligible, evidence_for, initial_budget, load_records, prompt_for, proposal_matched
from rag_env import BudgetLimits, QuestionContext
from rag_env.scoring import exact_match, token_f1
from run_par_action_validation import locked_json, with_tensor_services
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect
from run_par_reasoning_review import SHORT_SUFFIX, parse_thinking
from run_par_repeated_e2e_runs import THINKING_CAP, fit_locked_models

TOP9 = "pre15_top9"
QCOV = "qcov_p30_k3"
HIDE = "pre_lex_hide_k3"
POLICIES = (PRE, QCOV, TOP9, POST, HIDE)


def cohort(path, plan):
    selected = set(plan["question_ids"])
    states = load_records(path / "checkpoints.jsonl")
    predictions = load_records(path / "predictions.jsonl")
    if states.keys() != predictions.keys() or not selected <= states.keys():
        raise ValueError("The first-answer cohort is incomplete")
    return tuple({q: rows[q] for q in sorted(selected)} for rows in (states, predictions))


def prepare(args):
    ids = sorted(r["qid"] for r in load_questions(args.sample))
    if len(ids) != 500 or len(set(ids)) != 500:
        raise ValueError("Use the fixed 500-question subset of the disjoint cohort")
    pre, post = fit_locked_models(args.native, args.runs)
    return {
        "question_ids": ids, "model": "Qwen3-8B", "review_cap": THINKING_CAP,
        "pre15_fit": pre, "postlex_fit": post, "pool_percent": 30, "review_percent": 10,
        "policies": list(POLICIES), "query": "Q only", "seed": BASE_SEED,
        "eligibility": "Short filter plus 2,048 generated tokens and nine slots remaining for all arms",
        "hide": "Pre-lex selection. Hide draft during review, then keep the draft if matched in all evidence.",
        "shared_inputs": "One generation per unique question and complete prompt",
        "primary": "Post-Lex minus Pre-lex in paired macro F1",
    }


def select(plan, states, predictions, pool_probes=None):
    groups = defaultdict(list)
    for q, record in predictions.items():
        groups[record["dataset"]].append(q)
    eligible = {
        q for q, state in states.items()
        if budget_eligible(state) and state["usage"]["generated_tokens"] <= 4096 - THINKING_CAP
        and state["usage"]["passages"] <= 50 - 9
    }
    forced = {q: states[q]["forced"] for q in eligible}
    lex = {q: (int(not evidence_for(states[q]).grounded(states[q]["answer"])), tie_hash("e2e_lex", q)) for q in eligible}
    no_passages = {q: {"passages": []} for q in eligible}
    no_nli = {q: {"history": [], QUESTION_QUERY: []} for q in eligible}
    historical = dict.fromkeys(eligible, 0.0)
    before = post_retrieval_feature_map(states, no_passages, no_nli, QUESTION_QUERY, historical, sorted(eligible))
    rank15 = {q: (predict_ridge_post(before[q], plan["pre15_fit"]), tie_hash("e2e_p15", q)) for q in eligible}
    pool, prelex = select_two_stage(lex, lex, groups, forced, eligible, 30, 10)
    _, top9 = select_two_stage(rank15, rank15, groups, forced, eligible, 10, 10)
    out = {"eligible": len(eligible), "k3_pool": pool, PRE: prelex, TOP9: top9, HIDE: prelex}
    if pool_probes is not None:
        features = post_retrieval_feature_map(states, pool_probes, no_nli, QUESTION_QUERY, historical, pool)
        for policy, rank, salt in (
            (QCOV, lambda q: features[q]["q_cov_gain"], "e2e_qcov"),
            (POST, lambda q: predict_ridge_post(features[q], plan["postlex_fit"]), "e2e_pl"),
        ):
            ordered = {q: (rank(q), tie_hash(salt, q)) for q in pool}
            _, out[policy] = select_two_stage(lex, ordered, groups, forced, eligible, 30, 10)
    return out


def answer_for(state, evidence, proposal, show):
    if not show and evidence.grounded(state["answer"]):
        return state["answer"]
    return proposal if proposal_matched(proposal, evidence) else state["answer"]


async def evaluate(args, llm, retrieval):
    output = args.output
    plan = read(output / "protocol.json")
    states, predictions = cohort(args.source, plan)
    selections = select(plan, states, predictions)

    def context(record):
        ctx = QuestionContext(qid=record["qid"], question=record["question"], llm=llm, retrieval=retrieval,
                              limits=BudgetLimits(), base_seed=BASE_SEED)
        ctx.budget = initial_budget(record)
        return ctx

    start = time.monotonic()
    probes = {}
    for k, ids in ((3, selections["k3_pool"]), (9, selections[TOP9])):
        async def fetch(record):
            documents = await context(record).retrieve(record["question"].strip(), k=k)
            return {"passages": [asdict(p) for p in documents]}
        probes[k] = await collect({q: states[q] for q in ids}, output / f"probes_{k}.jsonl",
                                  f"Disjoint cascade top-{k}", args.concurrent, fetch)
    ret_seconds = time.monotonic() - start
    selections = select(plan, states, predictions, probes[3])
    locked_json(output / "selections.json", selections)
    refs, tasks = {}, {}
    for policy in POLICIES:
        k, show = (9 if policy == TOP9 else 3), policy != HIDE
        refs[policy] = {}
        for q in selections[policy]:
            state = states[q]
            evidence = evidence_for(state, new_documents(state, probes[k][q]))
            short = prompt_for(llm.tokenizer, state, evidence, show_first=show)
            if not short.endswith(SHORT_SUFFIX):
                raise ValueError("Unexpected Qwen short prompt")
            prompt = short.removesuffix(SHORT_SUFFIX)
            key = hashlib.sha256(f"{q}\n{prompt}".encode()).hexdigest()
            refs[policy][q] = key
            tasks.setdefault(key, (q, prompt))
    think_end_id = llm.tokenizer.encode("</think>", add_special_tokens=False)[0]

    async def decode(item):
        q, prompt = item
        generation, = await llm.generate(llm.encode(prompt), max_tokens=THINKING_CAP, temperature=0, top_p=1,
                                         n=1, stop=None, logprobs=0, seed=BASE_SEED)
        if generation.token_ids is None:
            raise ValueError("The thinking parser requires generated token IDs")
        token_ids = list(generation.token_ids)
        proposal, thought_tokens, closed = parse_thinking(llm.tokenizer, token_ids, think_end_id)
        return {"question_id": q, "proposal": proposal[:MAX_ANSWER_CHARS], "closed": closed, "thought_tokens": thought_tokens,
                "prompt_tokens": generation.prompt_tokens, "generated_tokens": generation.generated_tokens,
                "token_ids": token_ids}

    locked_json(output / "review_inputs.json", refs)
    started = time.monotonic()
    await collect(tasks, output / "decodes.jsonl", "Disjoint cascade reviews", args.concurrent, decode)
    write_json(output / "session.json", {"layout": args._layout, "retrieval_seconds": ret_seconds,
                                          "joint_decode_seconds": time.monotonic() - started,
                                          "distinct_inputs": len(tasks), "think_end_token": think_end_id})


def analyze(native, runs, source):
    folder = runs / "disjoint_cascade"
    if not (folder / "session.json").is_file():
        return None
    plan = read(folder / "protocol.json")
    pre, post = fit_locked_models(native, runs)
    for name, fit in (("pre15_fit", pre), ("postlex_fit", post)):
        archived = plan[name]
        if fit["cols"] != archived["cols"]:
            raise ValueError("The frozen fit uses different features")
        if any(not np.allclose(fit[key], archived[key], rtol=1e-8, atol=1e-10)
               for key in ("mean", "scale", "w", "b")):
            raise ValueError("The frozen fit differs from original-cohort training")
    states, pred = cohort(source, plan)
    probes = {k: load_records(folder / f"probes_{k}.jsonl") for k in (3, 9)}
    selections = select(plan, states, pred, probes[3])
    if selections != read(folder / "selections.json") or set(selections["k3_pool"]) != probes[3].keys() or set(selections[TOP9]) != probes[9].keys():
        raise ValueError("The disjoint allocations or the retrieved pool differ from the locked protocol")
    refs, decodes = read(folder / "review_inputs.json"), load_records(folder / "decodes.jsonl")
    session = read(folder / "session.json")
    if {key for refs_for_policy in refs.values() for key in refs_for_policy.values()} != decodes.keys():
        raise ValueError("The unique decoder outputs do not match the policy prompts")
    for row in decodes.values():
        ids, end = row["token_ids"], session["think_end_token"]
        thought_tokens = ids.index(end) + 1 if end in ids else len(ids)
        if (len(ids) != row["generated_tokens"] or row["thought_tokens"] != thought_tokens or
                row["closed"] != (end in ids)):
            raise ValueError("The new reasoning outputs have inconsistent token boundaries")
    datasets = defaultdict(list)
    for q in pred:
        datasets[pred[q]["dataset"]].append(q)
    per_policy, effects, seen, by_key = {}, {}, {}, {}
    for policy in POLICIES:
        k, show = (9 if policy == TOP9 else 3), policy != HIDE
        if refs[policy].keys() != set(selections[policy]):
            raise ValueError("The review inputs used the wrong question IDs")
        em_fix, em_break = 0, 0
        prompt, generated, shown = [], [], []
        gains = {}
        for q, key in refs[policy].items():
            row, state, first = decodes[key], states[q], pred[q]
            evidence = evidence_for(state, new_documents(state, probes[k][q]))
            signature = q, show, tuple(p.format() for p in evidence.passages.values())
            if seen.setdefault(signature, key) != key or by_key.setdefault(key, signature) != signature or row["question_id"] != q:
                raise ValueError("Exact review input did not share one completion")
            review_capacity(state, row, k)
            answer = answer_for(state, evidence, row["proposal"], show)
            em = bool(exact_match(answer, first["golden_answers"]))
            em_fix += em and not first["em"]
            em_break += not em and bool(first["em"])
            gains[q] = token_f1(answer, first["golden_answers"]) - first["f1"]
            prompt.append(row["prompt_tokens"])
            generated.append(row["generated_tokens"])
            shown.append(len(evidence.passages) - len(evidence_for(state).passages))
        effects[policy] = gains
        calls = len(probes[k]) if policy in (QCOV, TOP9, POST) else len(selections[policy])
        per_policy[policy] = {"em_fix": em_fix, "em_break": em_break, "review_calls": len(generated),
                              "input_tokens_per_question": sum(prompt) / len(pred),
                              "generated_tokens_per_question": sum(generated) / len(pred),
                              "ret_calls": calls, "add_per_review": fmean(shown)}
    contrast = {policy: {q: effects[POST].get(q, 0) - effects[policy].get(q, 0) for q in pred}
                for policy in POLICIES if policy != POST}
    return {"questions": len(pred), "eligible": selections["eligible"], "policy": per_policy,
            "gains": paired_effects(effects, datasets), "contrasts": paired_effects(contrast, datasets),
            "timing_shared_batch": session}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("native", "runs", "source", "sample", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--concurrent", type=int, default=24)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    locked_json(args.output / "protocol.json", prepare(args))
    if args.model:
        with (args.output / ".run.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
                configure_offline_environment(Path(scratch))
                asyncio.run(with_tensor_services(args, evaluate, allow_single=True))


if __name__ == "__main__":
    main()
