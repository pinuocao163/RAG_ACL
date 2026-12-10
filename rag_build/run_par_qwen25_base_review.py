"""Run untuned base Qwen2.5-7B-Instruct BF16 short-review control on all 1,782 frozen PPO Search-R1 states."""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import tempfile
import time
from collections import defaultdict
from pathlib import Path

from analyze_par_routing import write_json
from analyze_par_trained_actions import analyze as analyze_trained
from analyze_par_trained_robustness import analyze as analyze_robustness
from evaluate import configure_offline_environment
from par_budget_study import (
    HERE, MAX_ANSWER_TOKENS, evidence_for, initial_budget, load_records, prompt_for, proposal_matched,
)
from prepare_par_confirmation import fingerprint
from rag_env import BudgetLimits, Passage, QuestionContext
from run_par_action_validation import locked_json, with_tensor_services
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect


def prepare_protocol(source: Path, output: Path, model: Path):
    parent_proto = json.loads((source / "protocol.json").read_text(encoding="utf-8"))
    plan = {
        **parent_proto,
        "source_checkpoints_sha256": fingerprint(source / "checkpoints.jsonl"),
        "source_probes_sha256": fingerprint(source / "probes.jsonl"),
        "reviewer": "Qwen/Qwen2.5-7B-Instruct (untuned base checkpoint, BF16 vLLM) with the fixed short-review prompt",
        "reviewer_checkpoint": "Qwen/Qwen2.5-7B-Instruct",
        "reviewer_precision": "BF16 (vLLM)",
        "control_purpose": (
            "Same-backbone untuned external reviewer control isolating RL post-training and self-anchoring "
            "from cross-generation backbone differences (Qwen2.5-7B vs. Qwen3-8B)"
        ),
    }
    locked_json(output / "protocol.json", plan)
    for name in ("checkpoints.jsonl", "predictions.jsonl", "allocations.json", "probes.jsonl"):
        dst = output / name
        src = source / name
        if not dst.exists():
            dst.write_bytes(src.read_bytes())
    return plan


async def run_base_review(args, llm, retrieval):
    del retrieval
    out = args.output
    states = load_records(out / "checkpoints.jsonl")
    probes = load_records(out / "probes.jsonl")
    allocation = json.loads((out / "allocations.json").read_text(encoding="utf-8"))
    subset = {q: states[q] for q in allocation["reviewed"]}
    if probes.keys() != subset.keys():
        raise ValueError("Frozen probes must cover all reviewed states")

    def context(record):
        ctx = QuestionContext(qid=record["qid"], question=record["question"], llm=llm, retrieval=None,
                              limits=BudgetLimits(), base_seed=BASE_SEED)
        ctx.budget = initial_budget(record)
        return ctx

    inputs, references = {}, defaultdict(dict)
    for qid, record in subset.items():
        new_docs = [Passage(**p) for p in probes[qid]["passages"]]
        for arm, docs in (("reread", []), ("retrieve", new_docs)):
            evidence = evidence_for(record, docs)
            prompt = prompt_for(llm.tokenizer, record, evidence, show_first=True)
            key = hashlib.sha256(f"{qid}\n{prompt}".encode()).hexdigest()
            inputs.setdefault(key, (record, prompt))
            references[arm][qid] = key

    async def decode(spec):
        record, prompt = spec
        generation, = await context(record).generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
        return {"proposal": generation.text.strip(), "prompt_tokens": generation.prompt_tokens,
                "generated_tokens": generation.generated_tokens, "finish_reason": generation.finish_reason}

    t0 = time.monotonic()
    decoded = await collect(inputs, out / "decodes.jsonl", "Qwen2.5-7B-Instruct base review prompts", args.concurrent, decode)
    for arm, by_qid in references.items():
        path = out / f"{arm}.jsonl"
        with tempfile.NamedTemporaryFile(mode="w", dir=out, prefix=f".{arm}-", encoding="utf-8", delete=False) as stream:
            for qid, key in by_qid.items():
                record = states[qid]
                docs = probes[qid]["passages"] if arm == "retrieve" else []
                evidence = evidence_for(record, [Passage(**p) for p in docs])
                generation = {**decoded[key]}
                generation.pop("qid", None)
                proposal = generation["proposal"]
                accepted = proposal_matched(proposal, evidence)
                outcome = {"qid": qid, **generation, "prompt_key": key, "passages": docs,
                           "proposal_matched": accepted, "answer": (proposal if accepted else record["answer"]).strip()[:MAX_ANSWER_CHARS],
                           "llm_calls": 1, "retrieval_calls": int(arm == "retrieve"),
                           "new_passages": len(evidence.passages) - len(evidence_for(record).passages)}
                stream.write(json.dumps(outcome, ensure_ascii=False, allow_nan=False) + "\n")
        Path(stream.name).replace(path)
    write_json(out / "review_session.json", {
        "layout": args._layout,
        "combined_review_seconds": time.monotonic() - t0,
        "distinct_prompts": len(inputs),
        "action_rows": 2 * len(subset),
        "reviewer": "Qwen/Qwen2.5-7B-Instruct (untuned base)",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Existing search_r1_independent directory")
    parser.add_argument("output", type=Path, help="Output directory for Qwen2.5-7B base review control")
    parser.add_argument("--splits", type=Path, default=HERE / "heldout")
    parser.add_argument("--dev-split", type=Path, default=HERE.parent / "tasks/agentic_rag/resources/search")
    parser.add_argument("--overlap", type=Path, default=HERE / "eval_runs/par_acl2027/trained_robustness/training_overlap.json")
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen2.5-7B-Instruct")
    parser.add_argument("--concurrent", type=int, default=24)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_protocol(args.source, args.output, args.model)
        if not args.analyze_only:
            with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
                configure_offline_environment(Path(scratch))
                asyncio.run(with_tensor_services(args, run_base_review, use_retrieval=False, allow_single=True))
        previous = {
            "development": args.dev_split,
            "original": args.splits / "test500",
            "confirmation": args.splits / "confirmation3125",
            "earlier_validation": args.splits / "action_validation2700",
        }
        report = analyze_trained(args.output, args.splits / "search_r1_independent1800", previous)
        write_json(args.output / "analysis.json", report)
        overlap = json.loads(args.overlap.read_text(encoding="utf-8"))
        robust = analyze_robustness(args.output, overlap)
        write_json(args.output / "robustness.json", robust)
        p = report["groups"]["prior_unmatched"]
        f = report["fixed"]
        print(f"Qwen2.5-7B base review prior_unmatched (n={p['n']}): T-R={100*p['retrieve_minus_reread']['estimate']:+.2f} "
              f"[{100*p['retrieve_minus_reread']['ci95'][0]:+.2f}, {100*p['retrieve_minus_reread']['ci95'][1]:+.2f}], "
              f"T-K={100*p['retrieve']['minus_keep']['estimate']:+.2f} [{100*p['retrieve']['minus_keep']['ci95'][0]:+.2f}, {100*p['retrieve']['minus_keep']['ci95'][1]:+.2f}]", flush=True)
        print(f"Qwen2.5-7B base review Fixed 10%: T-K={100*f['retrieve']['minus_keep']['estimate']:+.2f} "
              f"[{100*f['retrieve']['minus_keep']['ci95'][0]:+.2f}, {100*f['retrieve']['minus_keep']['ci95'][1]:+.2f}], "
              f"T-R={100*f['retrieve_minus_reread']['estimate']:+.2f} [{100*f['retrieve_minus_reread']['ci95'][0]:+.2f}, {100*f['retrieve_minus_reread']['ci95'][1]:+.2f}]", flush=True)


if __name__ == "__main__":
    main()
