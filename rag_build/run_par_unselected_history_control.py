"""Unselected equal-length history control: 100% of deep-history wrong Llama states under h0 vs. length-matched irrelevant donor history vs. real history."""

from __future__ import annotations

import argparse
import asyncio
import bisect
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from analyze_par_diagnostics import includes, passage_fields
from analyze_par_matched_budgets import MODEL_DIRS
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import (
    MAX_ANSWER_TOKENS,
    budget_eligible,
    evidence_for,
    load_records,
    prompt_for,
    proposal_matched,
)
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_evidence_ablation import unique_passages
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS

HIST_ARMS = ("h0", "hdonor", "hreal")
PROBE_MODES = ("no_probe", "qa_probe")


def select_donor_fast(
    qid: str,
    target: dict,
    gold: list[str],
    first_answer: str,
    forbidden_pids: set[int],
    donors_by_len: list[tuple[int, dict]],
    donor_lens: list[int],
) -> dict:
    """Fast deterministic length-matched irrelevant donor containing neither gold nor first answer."""
    target_len = len(target["text"])
    n = len(donors_by_len)
    seed_int = int.from_bytes(hashlib.sha256(f"eqlen-donor-v1/{qid}/{target['pid']}".encode()).digest()[:8], "big")
    for window in (4, 16, 64, 256, 10000):
        lo = bisect.bisect_left(donor_lens, target_len - window)
        hi = bisect.bisect_right(donor_lens, target_len + window)
        span = hi - lo
        if span <= 0:
            continue
        start = seed_int % span
        # Deterministic coprime-like scan across at most 64 candidates in this tight length window
        step = 1 if span <= 1 else ((seed_int // span) % (span - 1)) + 1
        while span > 1 and (step % span == 0):
            step = 1
        checked = set()
        for k in range(min(span, 128)):
            idx = lo + (start + k * step) % span
            if idx in checked:
                idx = lo + (start + k) % span
            checked.add(idx)
            cand = donors_by_len[idx][1]
            if cand["pid"] in forbidden_pids:
                continue
            fields = passage_fields([cand])
            if includes(fields, gold):
                continue
            if first_answer.strip() and includes(fields, [first_answer]):
                continue
            return cand
    raise RuntimeError(f"Could not find donor for {qid} pid={target['pid']}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_passages(raw_list: list[dict]) -> list[Passage]:
    return [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=p.get("score", 0.0)) for p in raw_list]


def build_donor_pool(checkpoints: dict[str, dict], outcomes: dict[str, dict]):
    pool: dict[int, dict] = {}
    for row in checkpoints.values():
        for p in row["passages"]:
            pool.setdefault(p["pid"], {"pid": p["pid"], "title": p["title"], "text": p["text"]})
    for row in outcomes.values():
        for p in row["passages"]:
            pool.setdefault(p["pid"], {"pid": p["pid"], "title": p["title"], "text": p["text"]})
    donors_by_len = sorted(((len(p["text"]), p) for p in pool.values()), key=lambda item: (item[0], item[1]["pid"]))
    donor_lens = [item[0] for item in donors_by_len]
    return donors_by_len, donor_lens


def build_protocol(native_dir: Path, output: Path) -> dict:
    folder = MODEL_DIRS["llama"]
    base = native_dir / folder
    cp = load_records(base / "checkpoints.jsonl")
    pred = load_records(base / "predictions.jsonl")
    out = load_records(base / "outcomes.jsonl")

    # Full unselected population: ALL eligible initially EM-wrong deep-history Llama states
    # (prior_retrievals >= 2, history passages >= 4). Zero outcome conditioning.
    deep_wrong = sorted(
        q for q, r in cp.items()
        if budget_eligible(r) and r["usage"]["retrieval_calls"] >= 2 and len(r["passages"]) >= 4 and not pred[q]["em"]
    )
    by_ds: dict[str, int] = defaultdict(int)
    for q in deep_wrong:
        by_ds[pred[q]["dataset"]] += 1

    donors_by_len, donor_lens = build_donor_pool(cp, out)
    donor_pids_by_q: dict[str, list[int]] = {}
    char_diffs = []
    for q in deep_wrong:
        rec = cp[q]
        gold = pred[q]["golden_answers"]
        hist = unique_passages(rec["passages"])
        hist_pids = {p["pid"] for p in hist}
        probe = [p for p in unique_passages(out[q]["passages"]) if p["pid"] not in hist_pids]
        forbidden = hist_pids | {p["pid"] for p in probe}
        donors = []
        for p in hist:
            d = select_donor_fast(q, p, gold, rec["answer"], forbidden, donors_by_len, donor_lens)
            forbidden.add(d["pid"])
            donors.append(d)
            char_diffs.append(abs(len(d["text"]) - len(p["text"])))
        donor_pids_by_q[q] = [d["pid"] for d in donors]

    # Store frozen donor map in separate compact jsonl so protocol.json stays lightweight
    donor_map_path = output / "donor_history_pids.jsonl"
    with donor_map_path.open("w", encoding="utf-8") as stream:
        for q in deep_wrong:
            stream.write(json.dumps({"qid": q, "donor_pids": donor_pids_by_q[q]}) + "\n")

    return {
        "cohort": "Full unselected population of eligible deep-history initially-wrong Llama-3.1-8B states (Original-3,125)",
        "source_model": "llama",
        "outcome_enriched": False,
        "min_prior_retrievals": 2,
        "min_history_passages": 4,
        "total_questions": len(deep_wrong),
        "dataset_counts": dict(sorted(by_ds.items())),
        "question_ids": deep_wrong,
        "history_arms": list(HIST_ARMS),
        "probe_modes": list(PROBE_MODES),
        "mean_abs_passage_char_diff": float(sum(char_diffs) / max(1, len(char_diffs))),
        "show_draft": True,
        "greedy": True,
        "seed": BASE_SEED,
        "max_answer_tokens": MAX_ANSWER_TOKENS,
        "sha256": {
            "checkpoints": sha256_file(base / "checkpoints.jsonl"),
            "predictions": sha256_file(base / "predictions.jsonl"),
            "outcomes": sha256_file(base / "outcomes.jsonl"),
            "donor_history_pids": sha256_file(donor_map_path),
        },
    }


async def run_reviewer(args: argparse.Namespace, plan: dict, native_dir: Path) -> None:
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    params = SamplingParams(
        temperature=0.0,
        max_tokens=MAX_ANSWER_TOKENS,
        stop=["</answer>"],
        seed=BASE_SEED,
        output_kind=RequestOutputKind.FINAL_ONLY,
    )

    folder = MODEL_DIRS["llama"]
    base = native_dir / folder
    cp = load_records(base / "checkpoints.jsonl")
    pred = load_records(base / "predictions.jsonl")
    out = load_records(base / "outcomes.jsonl")

    # Rebuild pid -> passage lookup from checkpoints + outcomes
    pool: dict[int, dict] = {}
    for row in cp.values():
        for p in row["passages"]:
            pool.setdefault(p["pid"], {"pid": p["pid"], "title": p["title"], "text": p["text"]})
    for row in out.values():
        for p in row["passages"]:
            pool.setdefault(p["pid"], {"pid": p["pid"], "title": p["title"], "text": p["text"]})
    donor_map = load_records(args.output / "donor_history_pids.jsonl")

    out_path = args.output / f"reviewer_{args.reviewer_key}.jsonl"
    done = set(load_records(out_path)) if out_path.exists() else set()
    qids = [q for q in plan["question_ids"] if q not in done]
    if not qids:
        print(f"eqlen_{args.reviewer_key}: all {len(plan['question_ids'])} questions complete.", flush=True)
        return

    tasks = []
    max_prompt_len = 0
    for qid in qids:
        rec = cp[qid]
        full_hist = unique_passages(rec["passages"])
        seen_full = {p["pid"] for p in full_hist}
        new_ps_raw = [p for p in unique_passages(out[qid]["passages"]) if p["pid"] not in seen_full]
        new_ps = to_passages(new_ps_raw)
        donor_hist = [pool[pid] for pid in donor_map[qid]["donor_pids"]]

        hist_map = {
            "h0": [],
            "hdonor": donor_hist,
            "hreal": full_hist,
        }
        for h_arm in HIST_ARMS:
            h_list = hist_map[h_arm]
            mod_rec = {**rec, "passages": h_list}
            h_chars = sum(len(p["text"]) for p in h_list)
            for p_mode in PROBE_MODES:
                added = new_ps if p_mode == "qa_probe" else ()
                ev = evidence_for(mod_rec, added)
                prompt = prompt_for(tokenizer, mod_rec, ev, show_first=True)
                token_ids = tokenizer.encode(prompt, add_special_tokens=False)
                if len(token_ids) > max_prompt_len:
                    max_prompt_len = len(token_ids)
                tasks.append((qid, f"{h_arm}__{p_mode}", token_ids, ev, len(h_list), h_chars, len(added)))

    max_model_len = min(12288, max(2048, max_prompt_len + MAX_ANSWER_TOKENS + 64))
    print(f"eqlen_{args.reviewer_key}: decoding {len(tasks)} prompts (max_model_len={max_model_len}).", flush=True)

    engine = AsyncLLMEngine.from_engine_args(
        AsyncEngineArgs(
            model=str(args.model),
            tokenizer=str(args.model),
            dtype="bfloat16",
            tensor_parallel_size=1,
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_num_seqs=args.max_seqs,
            max_num_batched_tokens=args.max_batched_tokens,
            max_model_len=max_model_len,
            enable_prefix_caching=True,
            enforce_eager=False,
            seed=BASE_SEED,
        )
    )

    results_by_q: dict[str, dict] = defaultdict(dict)
    pending = iter(range(len(tasks)))
    decoded = 0
    started = time.monotonic()

    async def worker() -> None:
        nonlocal decoded
        while True:
            try:
                idx = next(pending)
            except StopIteration:
                return
            qid, arm_key, token_ids, ev, n_hist, h_chars, n_new = tasks[idx]
            req_id = f"eqlen-{args.reviewer_key}-{qid}-{arm_key}"
            final = None
            async for chunk in engine.generate(TokensPrompt(prompt_token_ids=token_ids), params, request_id=req_id):
                final = chunk
            out_obj = final.outputs[0]
            raw_text = out_obj.text.strip()
            proposal = raw_text.removeprefix("<answer>").split("</answer>", 1)[0].strip()
            matched = proposal_matched(proposal, ev)
            first_ans = cp[qid]["answer"]
            returned = (proposal if matched else first_ans).strip()[:MAX_ANSWER_CHARS]
            gold = pred[qid]["golden_answers"]
            results_by_q[qid][arm_key] = {
                "proposal": proposal,
                "proposal_matched": matched,
                "answer": returned,
                "raw_proposal_em": int(exact_match(proposal, gold)),
                "returned_em": int(exact_match(returned, gold)),
                "raw_delta_f1": float(token_f1(proposal, gold) - pred[qid]["f1"]),
                "delta_f1": float(token_f1(returned, gold) - pred[qid]["f1"]),
                "prompt_tokens": len(token_ids),
                "generated_tokens": len(out_obj.token_ids),
                "history_passages": n_hist,
                "history_chars": h_chars,
                "new_passages": n_new,
            }
            decoded += 1
            if decoded % 512 == 0 or decoded == len(tasks):
                print(f"eqlen_{args.reviewer_key}: decoded {decoded}/{len(tasks)} in {time.monotonic() - started:.0f}s", flush=True)

    try:
        async with asyncio.TaskGroup() as group:
            for _ in range(min(256, len(tasks))):
                group.create_task(worker())
    finally:
        engine.shutdown_background_loop()

    with out_path.open("a", encoding="utf-8") as stream:
        for qid in qids:
            row = {"qid": qid, "reviewer": args.reviewer_key, "arms": results_by_q[qid]}
            stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        stream.flush()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("output", type=Path)
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare")
    p_run = sub.add_parser("run")
    p_run.add_argument("reviewer_key", choices=("llama", "qwen"))
    p_run.add_argument("model", type=Path)
    p_run.add_argument("--gpu-memory-utilization", type=float, default=0.65)
    p_run.add_argument("--max-seqs", type=int, default=128)
    p_run.add_argument("--max-batched-tokens", type=int, default=8192)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    if args.cmd == "prepare":
        plan = build_protocol(args.native, args.output)
        write_json(args.output / "protocol.json", plan)
        print(
            f"Prepared unselected equal-length history protocol: {plan['total_questions']} states "
            f"(mean_abs_passage_char_diff={plan['mean_abs_passage_char_diff']:.2f}).",
            flush=True,
        )
    else:
        with tempfile.TemporaryDirectory(prefix="par-f1-") as scratch:
            configure_offline_environment(Path(scratch))
            plan = json.loads((args.output / "protocol.json").read_text(encoding="utf-8"))
            asyncio.run(run_reviewer(args, plan, args.native))


if __name__ == "__main__":
    main()
