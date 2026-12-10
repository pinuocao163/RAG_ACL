"""Locked New-validation replication of the depth-0 runtime rules (E1 arms with question-only retrieval)."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import tempfile
import time
from pathlib import Path

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import ANSWER_PREFIX, MAX_ANSWER_TOKENS, evidence_for, load_records, proposal_matched
from program import STEP_MAX_TOKENS
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_depth0_branch_control import THINKING_CAP, forced_searchr1_prompt, review_prompt_vis
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS
from run_par_reasoning_review import MODEL, THINK_END_ID, digest, parse_thinking

COHORT = "new_qwen_796"
REVIEW_ARMS = (
    ("short_q_hide", "short", False),
    ("short_q_show", "short", True),
    ("thinking_q_hide", "thinking", False),
    ("thinking_q_show", "thinking", True),
)
ARMS = ("pre_forced_searchr1",) + tuple(name for name, _, _ in REVIEW_ARMS)
POLICIES = {
    "pre_forced_searchr1": "pre_forced_searchr1",
    "post_q_show_short": "short_q_show",
    "post_q_hide_thinking": "thinking_q_hide",
    "post_q_show_thinking": "thinking_q_show",
}


def inputs(runs: Path) -> dict[str, Path]:
    return {
        "checkpoints": runs / "action_validation/checkpoints.jsonl",
        "predictions": runs / "action_validation/predictions.jsonl",
        "rankings": runs / "depth0_followup_2x2/rankings_p1_p2.jsonl",
    }


def load_p1(path: Path) -> dict[str, list[dict]]:
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream if line.strip()]
    return {row["qid"]: row["p1"] for row in rows if row["cohort"] == COHORT}


def prepare(runs: Path, output: Path) -> None:
    if (output / "protocol.json").exists():
        raise ValueError("New-validation depth-0 runtime protocol already frozen in this directory")
    paths = inputs(runs)
    cp = load_records(paths["checkpoints"])
    pr = load_records(paths["predictions"])
    p1 = load_p1(paths["rankings"])
    d0 = sorted(q for q, rec in cp.items() if rec["usage"]["retrieval_calls"] == 0)
    assert len(cp) == 2700 and cp.keys() == pr.keys()
    assert set(d0) == set(p1) and all(len(cp[q]["passages"]) == 0 and len(p1[q]) == 3 for q in d0)
    by_ds: dict[str, int] = {}
    for q in d0:
        by_ds[pr[q]["dataset"]] = by_ds.get(pr[q]["dataset"], 0) + 1
    report = {
        "model": MODEL,
        "cohort": "All depth-0 (retrieval_calls==0) states of the locked 2,700-question New validation (Qwen3-8B)",
        "questions": len(d0),
        "cohort_questions": len(cp),
        "question_ids": d0,
        "dataset_counts": dict(sorted(by_ds.items())),
        "arms": list(ARMS),
        "passages": (
            "Question-only top-3 (P1) from depth0_followup_2x2/rankings_p1_p2.jsonl, the same e5-base-v2 retriever as E1; "
            "on the 558 Confirmation states it differs from E1's question-only cache only at exactly tied scores."
        ),
        "budget_note": "Identical to E1 depth0_branch_control, restricted to question-only arms.",
        "generation_caps": {"searchr1_step": STEP_MAX_TOKENS, "short": MAX_ANSWER_TOKENS, "thinking": THINKING_CAP},
        "greedy": True,
        "seed": BASE_SEED,
        "sha256": {name: digest(path) for name, path in paths.items()},
    }
    write_json(output / "protocol.json", report)
    print(f"Prepared New-validation depth-0 runtime protocol: {len(d0)} states.", flush=True)


async def run_decode(args: argparse.Namespace, plan: dict) -> None:
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    paths = inputs(args.runs)
    for name, path in paths.items():
        if digest(path) != plan["sha256"][name]:
            raise ValueError(f"Input {name} changed since the protocol was frozen")
    q_cp = load_records(paths["checkpoints"])
    q_pred = load_records(paths["predictions"])
    p1 = load_p1(paths["rankings"])
    qids = plan["question_ids"]

    out_paths = {name: args.output / f"{name}.jsonl" for name in ARMS}
    done = {name: set(load_records(p)) if p.exists() else set() for name, p in out_paths.items()}

    review_tasks = []
    searchr1_tasks = []
    max_prompt = 0
    for qid in qids:
        rec = q_cp[qid]
        assert rec["usage"]["retrieval_calls"] == 0 and len(rec["passages"]) == 0
        q_ps = [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in p1[qid]]
        ev = evidence_for(rec, q_ps)
        if qid not in done["pre_forced_searchr1"]:
            p_sr1 = forced_searchr1_prompt(tokenizer, rec["question"], q_ps)
            tids = tokenizer.encode(p_sr1, add_special_tokens=False)
            max_prompt = max(max_prompt, len(tids))
            searchr1_tasks.append((qid, p_sr1, tids, ev))
        for name, mode, show_first in REVIEW_ARMS:
            if qid in done[name]:
                continue
            prompt = review_prompt_vis(tokenizer, rec, ev, mode, show_first=show_first)
            tids = tokenizer.encode(prompt, add_special_tokens=False)
            max_prompt = max(max_prompt, len(tids))
            review_tasks.append((name, mode, show_first, qid, tids, ev))

    total_tasks = len(searchr1_tasks) + len(review_tasks)
    if total_tasks == 0:
        print("New-validation depth-0 decode already complete.", flush=True)
        return

    max_model_len = min(8192, max(4096, max_prompt + THINKING_CAP + 64))
    max_batched = max(args.max_batched_tokens, max_model_len)
    print(f"Decoding {total_tasks} prompts ({len(searchr1_tasks)} searchr1 + {len(review_tasks)} review; max_prompt={max_prompt}).", flush=True)

    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=str(args.model),
            tokenizer=str(args.model),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            gpu_memory_utilization=args.gpu_memory_utilization,
            enable_prefix_caching=True,
            max_num_seqs=args.max_seqs,
            max_num_batched_tokens=max_batched,
            seed=BASE_SEED,
        )
    )
    params_short = SamplingParams(
        temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"],
        seed=BASE_SEED, output_kind=RequestOutputKind.FINAL_ONLY,
    )
    params_think = SamplingParams(
        temperature=0.0, max_tokens=THINKING_CAP,
        seed=BASE_SEED, output_kind=RequestOutputKind.FINAL_ONLY,
    )
    params_step = SamplingParams(
        temperature=0.0, max_tokens=STEP_MAX_TOKENS, stop=["</search>", "</answer>"],
        seed=BASE_SEED, output_kind=RequestOutputKind.FINAL_ONLY,
    )

    results: dict[str, dict[str, dict]] = {name: {} for name in ARMS}
    started = time.monotonic()
    decoded = 0

    q_sr1: asyncio.Queue = asyncio.Queue()
    for item in searchr1_tasks:
        q_sr1.put_nowait(item)

    async def worker_sr1() -> None:
        nonlocal decoded
        while not q_sr1.empty():
            try:
                qid, p_sr1, tids, ev = q_sr1.get_nowait()
            except asyncio.QueueEmpty:
                return
            final = None
            async for out in engine.generate(TokensPrompt(prompt_token_ids=tids), params_step, f"nv-sr1-{qid}"):
                final = out
            o1 = final.outputs[0]
            step_text = o1.text
            gen_toks = len(o1.token_ids)
            llm_calls = 1
            forced = False
            if o1.finish_reason == "stop" and "<answer>" in step_text:
                answer = step_text.split("<answer>")[-1].strip()[:MAX_ANSWER_CHARS]
            else:
                forced = True
                llm_calls = 2
                # Same force-answer continuation as E1 (no extra search executed)
                suffix = (step_text + "</search>\n") if "<search>" in step_text else step_text
                tids_force = tokenizer.encode(p_sr1 + suffix + ANSWER_PREFIX, add_special_tokens=False)
                final2 = None
                async for out2 in engine.generate(TokensPrompt(prompt_token_ids=tids_force), params_short, f"nv-sr1f-{qid}"):
                    final2 = out2
                o2 = final2.outputs[0]
                answer = o2.text.strip()[:MAX_ANSWER_CHARS]
                gen_toks += len(o2.token_ids)
            gold = q_pred[qid]["golden_answers"]
            results["pre_forced_searchr1"][qid] = {
                "qid": qid,
                "arm": "pre_forced_searchr1",
                "answer": answer,
                "forced": forced,
                "llm_calls": llm_calls,
                "prompt_tokens": len(tids),
                "generated_tokens": gen_toks,
                "f1": float(token_f1(answer, gold)),
                "em": int(exact_match(answer, gold)),
                "delta_f1_vs_a0": float(token_f1(answer, gold) - q_pred[qid]["f1"]),
                "em_fix_vs_a0": int(exact_match(answer, gold) > q_pred[qid]["em"]),
                "em_break_vs_a0": int(exact_match(answer, gold) < q_pred[qid]["em"]),
                "grounded": bool(proposal_matched(answer, ev)),
            }
            decoded += 1
            if decoded % 200 == 0 or decoded == total_tasks:
                print(f"Decoded {decoded}/{total_tasks} in {time.monotonic() - started:.0f}s", flush=True)

    q_rev: asyncio.Queue = asyncio.Queue()
    for item in review_tasks:
        q_rev.put_nowait(item)

    async def worker_rev() -> None:
        nonlocal decoded
        while not q_rev.empty():
            try:
                name, mode, show_first, qid, tids, ev = q_rev.get_nowait()
            except asyncio.QueueEmpty:
                return
            params = params_short if mode == "short" else params_think
            final = None
            async for out in engine.generate(TokensPrompt(prompt_token_ids=tids), params, f"nv-{name}-{qid}"):
                final = out
            o = final.outputs[0]
            if mode == "short":
                proposal = o.text.strip()[:MAX_ANSWER_CHARS]
                closed = True
                thought_tokens = 0
            else:
                proposal, thought_tokens, closed = parse_thinking(tokenizer, list(o.token_ids), THINK_END_ID)
                proposal = proposal[:MAX_ANSWER_CHARS]
            matched = bool(proposal) and proposal_matched(proposal, ev)
            ans_fallback = proposal if matched else q_cp[qid]["answer"]
            substantive = bool(proposal.strip()) and proposal.strip().lower() != "unknown"
            ans_permissive_fallback = proposal if substantive else q_cp[qid]["answer"]
            ans_no_draft = proposal if substantive else ""
            gold = q_pred[qid]["golden_answers"]
            results[name][qid] = {
                "qid": qid,
                "arm": name,
                "mode": mode,
                "route": "question_only",
                "show_first": show_first,
                "proposal": proposal,
                "proposal_matched": matched,
                "substantive": substantive,
                "answer": ans_fallback,
                "answer_permissive_fallback": ans_permissive_fallback,
                "answer_no_draft": ans_no_draft,
                "closed": closed,
                "thought_tokens": thought_tokens,
                "prompt_tokens": len(tids),
                "generated_tokens": len(o.token_ids),
                "f1": float(token_f1(ans_fallback, gold)),
                "em": int(exact_match(ans_fallback, gold)),
                "f1_permissive_fallback": float(token_f1(ans_permissive_fallback, gold)),
                "em_permissive_fallback": int(exact_match(ans_permissive_fallback, gold)),
                "f1_no_draft": float(token_f1(ans_no_draft, gold)),
                "em_no_draft": int(exact_match(ans_no_draft, gold)),
            }
            decoded += 1
            if decoded % 200 == 0 or decoded == total_tasks:
                print(f"Decoded {decoded}/{total_tasks} in {time.monotonic() - started:.0f}s", flush=True)

    try:
        if searchr1_tasks:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(args.max_seqs, len(searchr1_tasks))):
                    group.create_task(worker_sr1())
        if review_tasks:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(args.max_seqs, len(review_tasks))):
                    group.create_task(worker_rev())
    finally:
        engine.shutdown_background_loop()

    for name in ARMS:
        if results[name]:
            with out_paths[name].open("a", encoding="utf-8") as stream:
                for qid in qids:
                    if qid in results[name]:
                        stream.write(json.dumps(results[name][qid], ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()


def analyze(runs: Path, output: Path) -> dict:
    """Runtime rules over all 2,700 questions; searched trajectories keep their first answer (as in E1's 2,000-ID table)."""
    plan = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    paths = inputs(runs)
    cp = load_records(paths["checkpoints"])
    pr = load_records(paths["predictions"])
    all_ids = sorted(pr)
    d0_ids = set(plan["question_ids"])
    arms = {name: load_records(output / f"{name}.jsonl") for name in ARMS}
    assert all(set(rows) == d0_ids for rows in arms.values()), "Decode incomplete"

    def delta(arm: str) -> dict[str, float]:
        return {q: float(arms[arm][q]["f1"]) - float(pr[q]["f1"]) if q in d0_ids else 0.0 for q in all_ids}

    deltas = {key: delta(arm) for key, arm in POLICIES.items()}
    forced = deltas["pre_forced_searchr1"]
    for key in ("post_q_show_short", "post_q_hide_thinking", "post_q_show_thinking"):
        deltas[f"{key}_minus_sr1"] = {q: deltas[key][q] - forced[q] for q in all_ids}
    effects = paired_effects(deltas, datasets(pr, all_ids))
    effects_d0 = paired_effects({k: {q: v[q] for q in d0_ids} for k, v in deltas.items()}, datasets(pr, sorted(d0_ids)))

    d0_correct = sum(int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in d0_ids)
    base_calls = sum(cp[q]["usage"]["llm_calls"] for q in all_ids)
    base_gen = sum(cp[q]["usage"]["generated_tokens"] for q in all_ids)
    n = len(all_ids)
    policies = {"keep": {"e2e_calls_per_q": base_calls / n, "e2e_gen_tok_per_q": base_gen / n}}
    for key, arm in POLICIES.items():
        fix = brk = calls = gen = 0
        for q in d0_ids:
            e0 = int(exact_match(pr[q]["answer"], pr[q]["golden_answers"]))
            e1 = int(exact_match(arms[arm][q]["answer"], pr[q]["golden_answers"]))
            fix += int(e0 == 0 and e1 == 1)
            brk += int(e0 == 1 and e1 == 0)
            calls += int(arms[arm][q].get("llm_calls", 1))
            gen += int(arms[arm][q]["generated_tokens"])
        policies[key] = {
            "delta_macro_f1": effects[key],
            "delta_macro_f1_depth0": effects_d0[key],
            "em_fix": fix, "em_break": brk, "net_em": fix - brk,
            "brk_per_1k": 1000.0 * brk / n,
            "break_rate_reviewed": brk / d0_correct if d0_correct else 0.0,
            "e2e_calls_per_q": (base_calls + calls) / n,
            "e2e_gen_tok_per_q": (base_gen + gen) / n,
        }
    return {
        "questions": n,
        "depth0_count": len(d0_ids),
        "depth_ge1_count": n - len(d0_ids),
        "depth0_init_correct": d0_correct,
        "policies": policies,
        "contrasts": {k: effects[k] for k in deltas if k.endswith("_minus_sr1")},
        "contrasts_depth0": {k: effects_d0[k] for k in deltas if k.endswith("_minus_sr1")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027 directory")
    parser.add_argument("output", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_dec = sub.add_parser("decode")
    p_dec.add_argument("model", type=Path)
    p_dec.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    p_dec.add_argument("--max-seqs", type=int, default=64)
    p_dec.add_argument("--max-batched-tokens", type=int, default=12288)
    sub.add_parser("analyze")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prepare":
        prepare(args.runs, args.output)
        return
    if args.cmd == "analyze":
        report = analyze(args.runs, args.output)
        write_json(args.output / "analysis.json", report)
        for key, row in report["policies"].items():
            if key == "keep":
                print(f"keep: {row['e2e_gen_tok_per_q']:.0f} gen tok/q", flush=True)
                continue
            est = row["delta_macro_f1"]
            print(f"{key}: dF1={100 * est['estimate']:+.2f} [{100 * est['ci95'][0]:+.2f}, {100 * est['ci95'][1]:+.2f}] "
                  f"F/B={row['em_fix']}/{row['em_break']} brk/1k={row['brk_per_1k']:.1f} gen/q={row['e2e_gen_tok_per_q']:.0f}", flush=True)
        for key, est in report["contrasts"].items():
            print(f"{key}: {100 * est['estimate']:+.2f} [{100 * est['ci95'][0]:+.2f}, {100 * est['ci95'][1]:+.2f}]", flush=True)
        return
    plan = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    with (args.output / ".lock-decode").open("a") as lock, tempfile.TemporaryDirectory(prefix="par-nv-") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configure_offline_environment(Path(scratch))
        asyncio.run(run_decode(args, plan))


if __name__ == "__main__":
    main()
