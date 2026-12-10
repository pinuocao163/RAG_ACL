"""Run matched frozen-state evidence ablations (no-probe & passage-replacement counterfactuals)."""

from __future__ import annotations

import argparse
import asyncio
import bisect
import fcntl
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from analyze_par_question_only import includes, passage_fields
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import (
    MAX_ANSWER_TOKENS,
    ShownEvidence,
    budget_eligible,
    evidence_for,
    load_records,
    prompt_for,
    proposal_matched,
)
from rag_env import Passage
from rag_env.scoring import exact_match, token_f1
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS

COUNTERFACTUAL_ARMS = (
    "probe_qa_control",
    "replace_new_gold",
    "replace_history_gold",
    "replace_all_gold",
)


def sha256_file(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def unique_passages(rows: list[dict]) -> list[dict]:
    seen: set[int] = set()
    ordered = []
    for p in rows:
        pid = p["pid"]
        if pid not in seen:
            seen.add(pid)
            ordered.append(p)
    return ordered


def evidence_from_dicts(question: str, rows: list[dict]) -> ShownEvidence:
    evidence = ShownEvidence(question.strip())
    evidence.add_passages([Passage(pid=p["pid"], title=p["title"], text=p["text"], score=0.0) for p in rows])
    return evidence


def select_donor(
    qid: str,
    target: dict,
    gold: list[str],
    first_answer: str,
    forbidden_pids: set[int],
    donors_by_len: list[tuple[int, dict]],
    donor_lens: list[int],
) -> dict:
    """Pick a deterministic length-matched donor passage containing neither gold nor first answer."""
    target_len = len(target["text"])
    idx = bisect.bisect_left(donor_lens, target_len)
    n = len(donors_by_len)
    for window in (10, 40, 120, 400, 10000):
        lo = bisect.bisect_left(donor_lens, target_len - window)
        hi = bisect.bisect_right(donor_lens, target_len + window)
        # Rank candidates in this length window by (length diff, deterministic hash) BEFORE text checking.
        ranked = sorted(
            (
                (abs(donors_by_len[i][0] - target_len),
                 hashlib.sha256(f"donor-v1/{qid}/{target['pid']}/{donors_by_len[i][1]['pid']}".encode()).digest(),
                 donors_by_len[i][1])
                for i in range(max(0, lo), min(n, hi))
                if donors_by_len[i][1]["pid"] not in forbidden_pids
            ),
            key=lambda item: (item[0], item[1]),
        )
        for _, _, cand in ranked:
            fields = passage_fields([cand])
            if includes(fields, gold):
                continue
            if first_answer.strip() and includes(fields, [first_answer]):
                continue
            return cand
    raise RuntimeError(f"Could not find length-matched non-gold donor for {qid} pid={target['pid']}")


def build_counterfactual_specs(
    checkpoints: dict[str, dict],
    predictions: dict[str, dict],
    outcomes: dict[str, dict],
    factorial: dict[str, dict],
    oracle_5pct: set[str],
) -> tuple[list[dict], dict[str, list[dict]]]:
    """Identify all Q+A EM-fixed states (covering 100% of Table 4's 5% fixes) and build donor swaps."""
    # Build global unique passage pool from checkpoints + outcomes for deterministic donor matching.
    pool: dict[int, dict] = {}
    for row in checkpoints.values():
        for p in row["passages"]:
            pool.setdefault(p["pid"], {"pid": p["pid"], "title": p["title"], "text": p["text"]})
    for row in outcomes.values():
        for p in row["passages"]:
            pool.setdefault(p["pid"], {"pid": p["pid"], "title": p["title"], "text": p["text"]})
    donors_by_len = sorted(((len(p["text"]), p) for p in pool.values()), key=lambda item: (item[0], item[1]["pid"]))
    donor_lens = [item[0] for item in donors_by_len]

    repair_qids = []
    for qid in sorted(outcomes):
        pred = predictions[qid]
        if pred["em"]:
            continue
        out_fix = exact_match(outcomes[qid]["answer"], pred["golden_answers"]) > 0
        fac_fix = (
            qid in factorial
            and exact_match(factorial[qid]["reviews"]["answer_visible"]["answer"], pred["golden_answers"]) > 0
        )
        if out_fix or fac_fix:
            repair_qids.append(qid)

    specs = []
    arm_passages: dict[str, list[dict]] = {}
    for qid in repair_qids:
        rec = checkpoints[qid]
        pred = predictions[qid]
        gold = pred["golden_answers"]
        hist = unique_passages(rec["passages"])
        hist_pids = {p["pid"] for p in hist}
        probe = [p for p in unique_passages(outcomes[qid]["passages"]) if p["pid"] not in hist_pids]

        hist_gold_pids = [p["pid"] for p in hist if includes(passage_fields([p]), gold)]
        new_gold_pids = [p["pid"] for p in probe if includes(passage_fields([p]), gold)]

        forbidden = {p["pid"] for p in hist} | {p["pid"] for p in probe}
        donor_map: dict[int, dict] = {}
        for p in [*hist, *probe]:
            if p["pid"] in hist_gold_pids or p["pid"] in new_gold_pids:
                donor = select_donor(qid, p, gold, rec["answer"], forbidden, donors_by_len, donor_lens)
                forbidden.add(donor["pid"])
                donor_map[p["pid"]] = donor

        def swap(rows: list[dict], replace_set: set[int]) -> list[dict]:
            return [donor_map[p["pid"]] if p["pid"] in replace_set else p for p in rows]

        hist_gold_set, new_gold_set = set(hist_gold_pids), set(new_gold_pids)
        arm_passages[qid] = {
            "probe_qa_control": hist + probe,
            "replace_new_gold": hist + swap(probe, new_gold_set),
            "replace_history_gold": swap(hist, hist_gold_set) + probe,
            "replace_all_gold": swap(hist, hist_gold_set) + swap(probe, new_gold_set),
        }
        specs.append({
            "qid": qid,
            "dataset": pred["dataset"],
            "in_oracle_5pct": qid in oracle_5pct,
            "outcomes_em_fix": bool(exact_match(outcomes[qid]["answer"], gold)),
            "factorial_em_fix": bool(
                qid in factorial
                and exact_match(factorial[qid]["reviews"]["answer_visible"]["answer"], gold)
            ),
            "hist_gold_pids": hist_gold_pids,
            "new_gold_pids": new_gold_pids,
            "donor_map": {str(k): v["pid"] for k, v in donor_map.items()},
            "length_diffs": {
                str(k): len(donor_map[k]["text"]) - len(pool[k]["text"])
                for k in donor_map
            },
        })
    return specs, arm_passages


async def run_decoding(
    args: argparse.Namespace,
    checkpoints: dict[str, dict],
    predictions: dict[str, dict],
    specs: list[dict],
    arm_passages: dict[str, dict[str, list[dict]]],
) -> None:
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

    no_probe_path = args.output / "no_probe.jsonl"
    cf_path = args.output / "counterfactual_repairs.jsonl"
    done_no_probe = set(load_records(no_probe_path)) if no_probe_path.exists() else set()
    done_cf = set(load_records(cf_path)) if cf_path.exists() else set()

    eligible_qids = sorted(q for q, r in checkpoints.items() if budget_eligible(r))
    tasks = []
    for qid in eligible_qids:
        if qid in done_no_probe:
            continue
        rec = checkpoints[qid]
        ev = evidence_for(rec, [])
        prompt = prompt_for(tokenizer, rec, ev, show_first=True)
        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        tasks.append(("no_probe", qid, None, ev, prompt_ids))

    cf_specs_by_qid = {s["qid"]: s for s in specs}
    for spec in specs:
        qid = spec["qid"]
        if qid in done_cf:
            continue
        rec = checkpoints[qid]
        for arm in COUNTERFACTUAL_ARMS:
            ev = evidence_from_dicts(rec["question"], arm_passages[qid][arm])
            prompt = prompt_for(tokenizer, rec, ev, show_first=True)
            prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
            tasks.append(("cf", qid, arm, ev, prompt_ids))

    if not tasks:
        print(f"{args.model.name}: all no-probe and counterfactual decodes already complete.", flush=True)
        return

    max_len = max(len(t[4]) + MAX_ANSWER_TOKENS for t in tasks)
    print(f"{args.model.name}: decoding {len(tasks)} prompts (max_model_len={max_len}).", flush=True)
    engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(args.model),
        dtype="bfloat16",
        seed=BASE_SEED,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=max_len,
        max_num_seqs=args.max_seqs,
        max_num_batched_tokens=args.max_batched_tokens,
        enable_chunked_prefill=True,
        enable_prefix_caching=True,
        disable_log_stats=True,
    ))

    started = time.monotonic()
    pending = iter(enumerate(tasks))
    cf_results: dict[str, dict[str, dict]] = defaultdict(dict)
    decoded = 0

    with no_probe_path.open("a", encoding="utf-8") as np_stream, cf_path.open("a", encoding="utf-8") as cf_stream:
        async def worker():
            nonlocal decoded
            for idx, (kind, qid, arm, ev, prompt_ids) in pending:
                resp = None
                async for resp in engine.generate(TokensPrompt(prompt_token_ids=prompt_ids), params, str(idx)):
                    pass
                if resp is None or not resp.finished:
                    raise RuntimeError(f"Engine did not finish {kind}/{qid}/{arm}")
                out, = resp.outputs
                proposal = out.text.strip()
                matched = proposal_matched(proposal, ev)
                rec = checkpoints[qid]
                pred = predictions[qid]
                answer = (proposal if matched else rec["answer"]).strip()[:MAX_ANSWER_CHARS]
                if kind == "no_probe":
                    row = {
                        "qid": qid,
                        "mode": "no_probe",
                        "proposal": proposal,
                        "proposal_matched": matched,
                        "answer": answer,
                        "llm_calls": 1,
                        "retrieval_calls": 0,
                        "prompt_tokens": len(prompt_ids),
                        "generated_tokens": len(out.token_ids),
                    }
                    np_stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
                    np_stream.flush()
                else:
                    gold = pred["golden_answers"]
                    cf_results[qid][arm] = {
                        "proposal": proposal,
                        "proposal_matched": matched,
                        "answer": answer,
                        "raw_proposal_em": bool(exact_match(proposal, gold)),
                        "returned_em": bool(exact_match(answer, gold)),
                        "returned_f1": float(token_f1(answer, gold)),
                        "prompt_tokens": len(prompt_ids),
                        "generated_tokens": len(out.token_ids),
                    }
                    if len(cf_results[qid]) == len(COUNTERFACTUAL_ARMS):
                        spec = cf_specs_by_qid[qid]
                        cf_row = {**spec, "arms": {a: cf_results[qid][a] for a in COUNTERFACTUAL_ARMS}}
                        cf_stream.write(json.dumps(cf_row, ensure_ascii=False, allow_nan=False) + "\n")
                        cf_stream.flush()
                decoded += 1
                if decoded % 256 == 0 or decoded == len(tasks):
                    print(f"{args.model.name}: decoded {decoded}/{len(tasks)} in {time.monotonic() - started:.0f}s", flush=True)

        try:
            async with asyncio.TaskGroup() as group:
                for _ in range(min(args.queue_size, len(tasks))):
                    group.create_task(worker())
        finally:
            engine.shutdown_background_loop()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("native_model", type=Path)
    parser.add_argument("factorial", type=Path)
    parser.add_argument("allocations", type=Path)
    parser.add_argument("model_key", choices=("qwen", "llama"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.40)
    parser.add_argument("--max-seqs", type=int, default=96)
    parser.add_argument("--max-batched-tokens", type=int, default=4096)
    parser.add_argument("--queue-size", type=int, default=256)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    checkpoints = load_records(args.native_model / "checkpoints.jsonl")
    predictions = load_records(args.native_model / "predictions.jsonl")
    outcomes = load_records(args.native_model / "outcomes.jsonl")
    factorial = load_records(args.factorial)
    allocs = json.loads(args.allocations.read_text(encoding="utf-8"))
    oracle_5pct = set(allocs["5"][args.model_key]["oracle"])

    specs, arm_passages = build_counterfactual_specs(checkpoints, predictions, outcomes, factorial, oracle_5pct)
    protocol = {
        "model": args.model.name,
        "model_key": args.model_key,
        "eligible_no_probe": sum(budget_eligible(r) for r in checkpoints.values()),
        "counterfactual_repairs": len(specs),
        "oracle_5pct_em_fixes": sum(s["in_oracle_5pct"] and s["outcomes_em_fix"] for s in specs),
        "arms": list(COUNTERFACTUAL_ARMS),
        "show_draft": True,
        "greedy": True,
        "seed": BASE_SEED,
        "max_answer_tokens": MAX_ANSWER_TOKENS,
        "sha256": {
            "checkpoints": sha256_file(args.native_model / "checkpoints.jsonl"),
            "predictions": sha256_file(args.native_model / "predictions.jsonl"),
            "outcomes": sha256_file(args.native_model / "outcomes.jsonl"),
            "factorial": sha256_file(args.factorial),
            "allocations": sha256_file(args.allocations),
        },
        "counterfactual_specs": specs,
    }
    write_json(args.output / "protocol.json", protocol)

    with (args.output / ".run.lock").open("a") as lock, tempfile.TemporaryDirectory(prefix="par-evab-") as scratch:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        configure_offline_environment(Path(scratch))
        asyncio.run(run_decoding(args, checkpoints, predictions, specs, arm_passages))


if __name__ == "__main__":
    main()
