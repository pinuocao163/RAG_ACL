"""Compare short answers and native reasoning on frozen Qwen review states."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

from analyze_par_matched_budgets import apportion
from analyze_par_routing import write_json
from analyze_par_submission import ANSWER_QUERY, QUESTION_QUERY
from par_budget_study import (
    ANSWER_PREFIX, MAX_ANSWER_TOKENS, PROBE_K, budget_eligible, evidence_for,
    initial_budget, load_records, prompt_for, proposal_matched,
)
from evaluate import configure_offline_environment
from rag_env import Passage
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS

MODEL = "Qwen3-8B"
ROUTES = (QUESTION_QUERY, ANSWER_QUERY)
CAPS = {"short": MAX_ANSWER_TOKENS, "thinking": 384}
ARMS = [(mode, route) for mode in CAPS for route in ROUTES]
SAMPLE_SALT = "par-review-generation-confirmation-v1"
THINK_END = "</think>"
THINK_END_ID = 151668
SHORT_SUFFIX = "<think>\n\n</think>\n\n" + ANSWER_PREFIX


def frozen_paths(runs):
    study = runs / "routing_study"
    seed = study / "confirmation" / MODEL
    return {"checkpoints": seed / "checkpoints.jsonl", "predictions": seed / "predictions.jsonl",
            ANSWER_QUERY: seed / "outcomes.jsonl",
            QUESTION_QUERY: study / "confirmation_questions" / MODEL / "question_only.jsonl"}


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sample(checkpoints, predictions, count):
    if checkpoints.keys() != predictions.keys():
        raise ValueError("Checkpoints and predictions must cover the same cohort")
    groups = defaultdict(list)
    for qid, row in checkpoints.items():
        if budget_eligible(row):
            groups[predictions[qid]["dataset"], row["forced"]].append(qid)
    dataset_counts = defaultdict(int)
    for (dataset, _), ids in groups.items():
        dataset_counts[dataset] += len(ids)
    quotas = apportion(count, dataset_counts)

    def by_hash(qid):
        return hashlib.sha256(f"{SAMPLE_SALT}/{qid}".encode()).digest(), qid

    selected, strata = [], []
    for dataset, quota in sorted(quotas.items()):
        counts = {flag: len(groups[dataset, flag]) for flag in (False, True)}
        for flag, seats in apportion(quota, counts).items():
            selected.extend(sorted(groups[dataset, flag], key=by_hash)[:seats])
            strata.append({"dataset": dataset, "forced": flag, "eligible": counts[flag], "sampled": seats})
    return sorted(selected, key=by_hash), strata


def prepare(runs, output, count, thinking_cap=CAPS["thinking"], prefix_caps=()):
    if (output / "protocol.json").exists() or any(output.glob("*.jsonl")):
        raise ValueError("Review generation is already frozen in this directory")
    caps = {"short": MAX_ANSWER_TOKENS, "thinking": int(thinking_cap)}
    prefixes = sorted({int(c) for c in prefix_caps if 0 < int(c) < caps["thinking"]})
    paths = frozen_paths(runs)
    qids, strata = sample(*(load_records(paths[k]) for k in ("checkpoints", "predictions")), count)
    report = {
        "model": MODEL, "cohort": "disjoint confirmation", "questions": count, "question_ids": qids,
        "sampling": "Proportional dataset and answer-type quotas; SHA-256 order within each stratum",
        "sample_salt": SAMPLE_SALT, "strata": strata,
        "retrieval": "Replay the archived top three passages for each query, with identical history across modes",
        "show_draft": True, "greedy": True, "seed": BASE_SEED, "generation_caps": caps,
        "max_final_answer_tokens": MAX_ANSWER_TOKENS,
        "thinking_parsing": "Use only text after the native closing think token; fall back if missing or empty",
        "primary": "Compare thinking vs short for question-plus-answer, including positive F1 counts, paired net F1 and the 5%/15% oracle gap",
        "secondary": "Question-only, query contrasts, EM fixes/breaks and cost; reroute both modes with the existing gates",
        "sha256": {key: digest(path) for key, path in paths.items()},
    }
    if prefixes:
        report["prefix_caps"] = prefixes
    write_json(output / "protocol.json", report)
    print(f"Frozen {count} questions for both queries and generation modes (thinking cap {caps['thinking']}).", flush=True)


def load_protocol(runs, output):
    plan = json.loads((output / "protocol.json").read_text(encoding="utf-8"))
    paths = frozen_paths(runs)
    caps = plan.get("generation_caps", {})
    if (plan["model"] != MODEL or caps.get("short") != MAX_ANSWER_TOKENS
            or not isinstance(caps.get("thinking"), int) or caps["thinking"] <= 0
            or plan["sha256"] != {key: digest(path) for key, path in paths.items()}):
        raise ValueError("Frozen review generation or input caches have changed")
    checkpoints, predictions = (load_records(paths[k]) for k in ("checkpoints", "predictions"))
    qids, strata = sample(checkpoints, predictions, plan["questions"])
    if qids != plan["question_ids"] or strata != plan["strata"]:
        raise ValueError("Frozen question sampling differs from the archived protocol")
    return plan, {q: checkpoints[q] for q in qids}, {q: predictions[q] for q in qids}, {
        route: load_records(paths[route]) for route in ROUTES}


def output_path(output, mode, route):
    return output / f"{mode}_{route}.jsonl"


def review_prompt(tokenizer, checkpoint, evidence, mode):
    short = prompt_for(tokenizer, checkpoint, evidence, show_first=True)
    if not short.endswith(SHORT_SUFFIX):
        raise ValueError("Unexpected Qwen3 thinking-off template")
    return short if mode == "short" else short.removesuffix(SHORT_SUFFIX)


def parse_thinking(tokenizer, token_ids, end_token):
    if end_token not in token_ids:
        return "", len(token_ids), False
    boundary = token_ids.index(end_token) + 1
    final = tokenizer.decode(token_ids[boundary:], skip_special_tokens=True).strip()
    final = final.removeprefix("<answer>").split("</answer>", 1)[0].strip()
    answer_ids = tokenizer.encode(final, add_special_tokens=False)
    if len(answer_ids) > MAX_ANSWER_TOKENS:
        final = tokenizer.decode(answer_ids[:MAX_ANSWER_TOKENS], skip_special_tokens=True).strip()
    return final, boundary, True


def run(runs, output, args):
    plan, checkpoints, _, cached = load_protocol(runs, output)
    with (output / ".run.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="par-reasoning-") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configure_offline_environment(Path(scratch))
        asyncio.run(generate(output, plan, checkpoints, cached, args))


async def generate(output, plan, checkpoints, cached, args):
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tokenizer.encode(THINK_END, add_special_tokens=False) != [THINK_END_ID]:
        raise ValueError("Unexpected Qwen3 thinking delimiter token")
    sample_user = [{"role": "user", "content": "Test"}]
    sample_prompts = [tokenizer.apply_chat_template(sample_user, tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=flag) for flag in (False, True)]
    if (sample_prompts[0] + ANSWER_PREFIX).removesuffix(SHORT_SUFFIX) != sample_prompts[1]:
        raise ValueError("Removing the empty thought must recover the Qwen3 native thinking template")

    paths = {arm: output_path(output, *arm) for arm in ARMS}
    complete = {arm: set(load_records(path)) if path.exists() else set() for arm, path in paths.items()}
    if any(ids - checkpoints.keys() for ids in complete.values()):
        raise ValueError("An output contains questions outside the frozen sample")
    caps = plan["generation_caps"]
    prefix_caps = [int(c) for c in plan.get("prefix_caps", [])]
    params = {mode: SamplingParams(temperature=0.0, max_tokens=cap, stop=["</answer>"], seed=BASE_SEED,
                                   output_kind=RequestOutputKind.FINAL_ONLY)
              for mode, cap in caps.items()}
    tasks = []
    for qid in plan["question_ids"]:
        checkpoint = checkpoints[qid]
        for mode, route in ARMS:
            if qid in complete[mode, route]:
                continue
            retrieved = [Passage(**row) for row in cached[route][qid]["passages"]]
            if len(retrieved) != PROBE_K:
                raise ValueError(f"{qid} does not have the expected three cached passages")
            evidence = evidence_for(checkpoint, retrieved)
            prompt = review_prompt(tokenizer, checkpoint, evidence, mode)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            budget = initial_budget(checkpoint)
            budget.charge_retrieval(1, PROBE_K)
            if budget.charge_llm(len(prompt_ids), caps[mode], 1) != caps[mode]:
                raise ValueError(f"{qid} does not have enough tokens for the requested review cap")
            tasks.append((qid, mode, route, evidence, prompt_ids))
    if not tasks:
        return
    context = max(len(tokens) + caps[mode] for _, mode, _, _, tokens in tasks)
    print(f"Decoding {len(tasks)} reviews, longest prompt and output budget {context} tokens.", flush=True)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(args.model), dtype="bfloat16", seed=BASE_SEED, enforce_eager=args.eager,
        gpu_memory_utilization=args.gpu_memory_utilization, tensor_parallel_size=args.tensor_parallel_size,
        pipeline_parallel_size=args.pipeline_parallel_size, max_model_len=context, max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.max_batched_tokens, enable_chunked_prefill=True, enable_prefix_caching=True,
        disable_log_stats=True,
    ))
    started = time.monotonic()
    pending = iter(enumerate(tasks))

    decoded = 0
    with ExitStack() as files:
        streams = {arm: files.enter_context(path.open("a", encoding="utf-8")) for arm, path in paths.items()}
        async def collect():
            nonlocal decoded
            for index, (qid, mode, route, evidence, tokens) in pending:
                response = None
                async for response in engine.generate(TokensPrompt(prompt_token_ids=tokens), params[mode], str(index)):
                    pass
                if response is None or not response.finished:
                    raise RuntimeError(f"Engine did not finish {qid}/{mode}/{route}")
                completion, = response.outputs
                ids = list(completion.token_ids)
                proposal, reasoning, closed = (completion.text.strip(), 0, None) if mode == "short" else (
                    parse_thinking(tokenizer, ids, THINK_END_ID))
                matched = proposal_matched(proposal, evidence)
                answer = (proposal if matched else checkpoints[qid]["answer"]).strip()[:MAX_ANSWER_CHARS]
                row = {
                    "qid": qid, "proposal": proposal, "proposal_matched": matched, "answer": answer,
                    "llm_calls": 1, "retrieval_calls": 1, "prompt_tokens": len(tokens), "generated_tokens": len(ids),
                    "generated_token_ids": ids, "reasoning_tokens": reasoning, "thought_closed": closed,
                    "finish_reason": completion.finish_reason, "raw_text": completion.text,
                    "eager": args.eager, "pipeline_stages": args.pipeline_parallel_size,
                }
                if mode == "thinking" and prefix_caps:
                    prefixes = {}
                    for pcap in prefix_caps:
                        sub = ids[:pcap]
                        p_prop, p_reas, p_closed = parse_thinking(tokenizer, sub, THINK_END_ID)
                        p_match = proposal_matched(p_prop, evidence)
                        p_ans = (p_prop if p_match else checkpoints[qid]["answer"]).strip()[:MAX_ANSWER_CHARS]
                        prefixes[str(pcap)] = {
                            "proposal": p_prop, "proposal_matched": p_match, "answer": p_ans,
                            "generated_tokens": len(sub), "reasoning_tokens": p_reas, "thought_closed": p_closed,
                            "finish_reason": "length" if len(ids) > pcap else completion.finish_reason,
                        }
                    row["prefix_evaluations"] = prefixes
                stream = streams[mode, route]
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                stream.flush()
                decoded += 1
                if decoded % 96 == 0 or decoded == len(tasks):
                    print(f"Decoded {decoded}/{len(tasks)} reviews in {time.monotonic() - started:.0f}s", flush=True)
        try:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(args.queue_size, len(tasks))):
                    group.create_task(collect())
        finally:
            engine.shutdown_background_loop()
    if decoded != len(tasks):
        raise RuntimeError(f"Engine returned only {decoded}/{len(tasks)} final reviews")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    lock = commands.add_parser("prepare")
    lock.add_argument("--questions", type=int, default=1000)
    lock.add_argument("--thinking-cap", type=int, default=CAPS["thinking"])
    lock.add_argument("--prefix-caps", type=int, nargs="*", default=[])
    execute = commands.add_parser("run")
    execute.add_argument("model", type=Path)
    execute.add_argument("--gpu-memory-utilization", type=float, required=True)
    execute.add_argument("--tensor-parallel-size", type=int, default=1)
    execute.add_argument("--pipeline-parallel-size", type=int, default=1)
    execute.add_argument("--max-seqs", type=int, default=48)
    execute.add_argument("--max-batched-tokens", type=int, default=2048)
    execute.add_argument("--queue-size", type=int, default=256)
    execute.add_argument("--eager", action="store_true")
    args = parser.parse_args()
    if args.command == "prepare":
        if args.questions <= 0 or args.thinking_cap <= 0:
            parser.error("--questions and --thinking-cap must be positive")
        args.output.mkdir(parents=True, exist_ok=True)
        prepare(args.runs, args.output, args.questions, args.thinking_cap, args.prefix_caps)
    else:
        if min(args.tensor_parallel_size, args.pipeline_parallel_size, args.max_seqs,
               args.max_batched_tokens, args.queue_size) <= 0:
            parser.error("parallelism, sequence count, batch tokens and queue size must be positive")
        run(args.runs, args.output, args)


if __name__ == "__main__":
    main()
