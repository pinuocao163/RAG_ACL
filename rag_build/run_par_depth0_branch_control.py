"""Experiment E1: Pre-answer forced 1st retrieval vs. post-answer review at exact depth-0 stopping points."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import tempfile
import time
from pathlib import Path

from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY, QUESTION_QUERY
from evaluate import configure_offline_environment
from par_budget_study import (
    ANSWER_PREFIX,
    MAX_ANSWER_TOKENS,
    evidence_for,
    load_records,
    prompt_for,
    proposal_matched,
)
from program import INSTRUCTION as SEARCH_R1_INSTRUCTION, STEP_MAX_TOKENS, format_passages
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS
from run_par_reasoning_review import (
    MODEL,
    SHORT_SUFFIX,
    THINK_END_ID,
    digest,
    frozen_paths,
    parse_thinking,
)

THINKING_CAP = 2048


def review_prompt_vis(tokenizer, checkpoint: dict, evidence, mode: str, show_first: bool) -> str:
    short = prompt_for(tokenizer, checkpoint, evidence, show_first=show_first)
    if not short.endswith(SHORT_SUFFIX):
        raise ValueError("Unexpected Qwen3 thinking-off template")
    return short if mode == "short" else short.removesuffix(SHORT_SUFFIX)


def forced_searchr1_prompt(tokenizer, question: str, passages: list[Passage]) -> str:
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": SEARCH_R1_INSTRUCTION.format(question=question.strip())}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return base + f"<search>{question.strip()}</search>\n<information>\n{format_passages(passages)}\n</information>\n"


def prepare(runs_dir: Path, output: Path) -> None:
    if (output / "protocol.json").exists():
        raise ValueError("E1 depth-0 branch protocol already frozen in this directory")
    s1_plan = json.loads((runs_dir / "reasoning_review_2048/protocol.json").read_text(encoding="utf-8"))
    s2_plan = json.loads((runs_dir / "fresh_cascade_eval/protocol.json").read_text(encoding="utf-8"))
    paths = frozen_paths(runs_dir)
    q_cp = load_records(paths["checkpoints"])
    q_pred = load_records(paths["predictions"])

    s1_d0 = [q for q in s1_plan["question_ids"] if q_cp[q]["usage"]["retrieval_calls"] == 0]
    s2_d0 = [q for q in s2_plan["question_ids"] if q_cp[q]["usage"]["retrieval_calls"] == 0]
    all_d0 = s1_d0 + s2_d0
    assert len(all_d0) == len(set(all_d0)), "Duplicate depth-0 IDs across Slice #1 and Slice #2!"

    by_ds: dict[str, int] = {}
    for q in all_d0:
        ds = q_pred[q]["dataset"]
        by_ds[ds] = by_ds.get(ds, 0) + 1

    report = {
        "model": MODEL,
        "cohort": "All depth-0 (prior_retrievals==0) states from Confirmation Slice #1 + Slice #2",
        "questions": len(all_d0),
        "slice1_depth0_count": len(s1_d0),
        "slice2_depth0_count": len(s2_d0),
        "slice1_question_ids": s1_d0,
        "slice2_question_ids": s2_d0,
        "question_ids": all_d0,
        "dataset_counts": dict(sorted(by_ds.items())),
        "arms": [
            "pre_forced_searchr1",
            "short_q_hide",
            "short_q_show",
            "short_qa_show",
            "thinking_q_hide",
            "thinking_q_show",
            "thinking_qa_show",
        ],
        "budget_note": (
            "All arms share identical frozen top-3 retrieval passages at depth-0. "
            "Pre-answer forced arms omit the closed-book draft and lexical fallback to a_0; "
            "post-answer review arms evaluate both Show and Hide with/without lexical fallback to a_0."
        ),
        "generation_caps": {"searchr1_step": STEP_MAX_TOKENS, "short": MAX_ANSWER_TOKENS, "thinking": THINKING_CAP},
        "greedy": True,
        "seed": BASE_SEED,
        "sha256": {
            "slice1_protocol": digest(runs_dir / "reasoning_review_2048/protocol.json"),
            "slice2_protocol": digest(runs_dir / "fresh_cascade_eval/protocol.json"),
            "checkpoints": digest(paths["checkpoints"]),
            "predictions": digest(paths["predictions"]),
            "question_only": digest(paths[QUESTION_QUERY]),
            "question_and_answer": digest(paths[ANSWER_QUERY]),
        },
    }
    write_json(output / "protocol.json", report)
    print(f"Prepared E1 depth-0 branch protocol: {len(all_d0)} states ({len(s1_d0)} S1 + {len(s2_d0)} S2).", flush=True)


async def run_decode(args: argparse.Namespace, plan: dict) -> None:
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    paths = frozen_paths(args.runs)
    q_cp = load_records(paths["checkpoints"])
    q_pred = load_records(paths["predictions"])
    q_q = load_records(paths[QUESTION_QUERY])
    q_qa = load_records(paths[ANSWER_QUERY])
    qids = plan["question_ids"]

    review_arms = (
        ("short_q_hide", "short", QUESTION_QUERY, False),
        ("short_q_show", "short", QUESTION_QUERY, True),
        ("short_qa_show", "short", ANSWER_QUERY, True),
        ("thinking_q_hide", "thinking", QUESTION_QUERY, False),
        ("thinking_q_show", "thinking", QUESTION_QUERY, True),
        ("thinking_qa_show", "thinking", ANSWER_QUERY, True),
    )
    all_arm_names = ("pre_forced_searchr1",) + tuple(a[0] for a in review_arms)
    out_paths = {name: args.output / f"{name}.jsonl" for name in all_arm_names}
    done = {name: set(load_records(p)) if p.exists() else set() for name, p in out_paths.items()}

    review_tasks = []
    searchr1_tasks = []
    max_prompt = 0
    for qid in qids:
        rec = q_cp[qid]
        assert rec["usage"]["retrieval_calls"] == 0 and len(rec["passages"]) == 0
        q_ps = [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in q_q[qid]["passages"]]
        qa_ps = [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in q_qa[qid]["passages"]]
        ev_map = {QUESTION_QUERY: evidence_for(rec, q_ps), ANSWER_QUERY: evidence_for(rec, qa_ps)}

        if qid not in done["pre_forced_searchr1"]:
            p_sr1 = forced_searchr1_prompt(tokenizer, rec["question"], q_ps)
            tids = tokenizer.encode(p_sr1, add_special_tokens=False)
            max_prompt = max(max_prompt, len(tids))
            searchr1_tasks.append((qid, p_sr1, tids, ev_map[QUESTION_QUERY]))

        for name, mode, route, show_first in review_arms:
            if qid in done[name]:
                continue
            ev = ev_map[route]
            prompt = review_prompt_vis(tokenizer, rec, ev, mode, show_first=show_first)
            tids = tokenizer.encode(prompt, add_special_tokens=False)
            max_prompt = max(max_prompt, len(tids))
            review_tasks.append((name, mode, route, show_first, qid, tids, ev))

    total_tasks = len(searchr1_tasks) + len(review_tasks)
    if total_tasks == 0:
        print("E1 decode already complete.", flush=True)
        return

    max_model_len = min(8192, max(4096, max_prompt + THINKING_CAP + 64))
    max_batched = max(args.max_batched_tokens, max_model_len)
    print(f"E1 decoding {total_tasks} prompts ({len(searchr1_tasks)} searchr1 + {len(review_tasks)} review; max_prompt={max_prompt}).", flush=True)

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

    results: dict[str, dict[str, dict]] = {name: {} for name in all_arm_names}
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
            async for out in engine.generate(TokensPrompt(prompt_token_ids=tids), params_step, f"e1-sr1-{qid}"):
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
                # Match seed/src/program.py force_answer at 1-retrieval cap (no extra search executed)
                suffix = (step_text + "</search>\n") if "<search>" in step_text else step_text
                p_force = p_sr1 + suffix + ANSWER_PREFIX
                tids_force = tokenizer.encode(p_force, add_special_tokens=False)
                final2 = None
                async for out2 in engine.generate(TokensPrompt(prompt_token_ids=tids_force), params_short, f"e1-sr1f-{qid}"):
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
                print(f"E1 decoded {decoded}/{total_tasks} in {time.monotonic() - started:.0f}s", flush=True)

    q_rev: asyncio.Queue = asyncio.Queue()
    for item in review_tasks:
        q_rev.put_nowait(item)

    async def worker_rev() -> None:
        nonlocal decoded
        while not q_rev.empty():
            try:
                name, mode, route, show_first, qid, tids, ev = q_rev.get_nowait()
            except asyncio.QueueEmpty:
                return
            params = params_short if mode == "short" else params_think
            final = None
            async for out in engine.generate(TokensPrompt(prompt_token_ids=tids), params, f"e1-{name}-{qid}"):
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
            # With lexical fallback to closed-book a_0 (post-answer review)
            ans_fallback = proposal if matched else q_cp[qid]["answer"]
            # Permissive post-answer (accept any non-UNKNOWN proposal; fallback to a_0 only if UNKNOWN/empty)
            substantive = bool(proposal.strip()) and proposal.strip().lower() != "unknown"
            ans_permissive_fallback = proposal if substantive else q_cp[qid]["answer"]
            # Pre-answer direct (NO closed-book a_0 exists: UNKNOWN/empty -> empty string!)
            ans_no_draft = proposal if substantive else ""
            gold = q_pred[qid]["golden_answers"]
            results[name][qid] = {
                "qid": qid,
                "arm": name,
                "mode": mode,
                "route": route,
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
                print(f"E1 decoded {decoded}/{total_tasks} in {time.monotonic() - started:.0f}s", flush=True)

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

    for name in all_arm_names:
        if results[name]:
            with out_paths[name].open("a", encoding="utf-8") as stream:
                for qid in qids:
                    if qid in results[name]:
                        stream.write(json.dumps(results[name][qid], ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_dec = sub.add_parser("decode")
    p_dec.add_argument("model", type=Path)
    p_dec.add_argument("--gpu-memory-utilization", type=float, default=0.70)
    p_dec.add_argument("--max-seqs", type=int, default=64)
    p_dec.add_argument("--max-batched-tokens", type=int, default=12288)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prepare":
        prepare(args.runs, args.output)
        return
    plan = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
    with (args.output / ".lock-decode").open("a") as lock, tempfile.TemporaryDirectory(prefix="par-e1-") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configure_offline_environment(Path(scratch))
        asyncio.run(run_decode(args, plan))


if __name__ == "__main__":
    main()
