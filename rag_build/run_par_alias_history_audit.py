"""Audit alias-preserving history pairs using a fixed CPU model and constrained labels."""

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

from analyze_par_matched_budgets import apportion
from evaluate import configure_offline_environment
from par_budget_study import MAX_ANSWER_TOKENS, evidence_for, load_records, prompt_for, proposal_matched
from run_par_action_validation import locked_json, with_tensor_services
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect
from run_par_related_history_control import ARMS, read_plan, unique_passages

LABELS = {"A": "SUPPORTS", "B": "RELATED_ONLY", "C": "UNRELATED", "D": "UNSURE"}
SAMPLE_SALT = "par-preserve-gold-aliases-audit-20261202"
AUDITOR = "Qwen2.5-7B-Instruct"


def audit_protocol(out, runs, predictions, pairs):
    old_audit = load_records(runs / "related_history_control/audit.jsonl")
    by_dataset = defaultdict(list)
    for q in pairs:
        if old_audit.get(f"{q}/original", {}).get("label") == "SUPPORTS":
            by_dataset[predictions[q]["dataset"]].append(q)
    size = sum(map(len, by_dataset.values()))
    quotas = apportion(min(64, size), {d: len(ids) for d, ids in by_dataset.items()})
    selected = sorted(q for d, ids in by_dataset.items() for q in sorted(
        ids, key=lambda q: hashlib.sha256(f"{SAMPLE_SALT}/{q}".encode()).digest())[:quotas[d]])
    plan = {"model": AUDITOR, "device": "CPU float32", "remaining_candidates": size, "audited_pairs": len(selected),
            "strata": quotas, "salt": SAMPLE_SALT, "ids": selected,
            "selection": "First limit to histories with an archived original SUPPORTS label. Sample within dataset, then relabel both arms.",
            "labels": LABELS, "pair_eligibility": ["SUPPORTS", "RELATED_ONLY"]}
    locked_json(out / "audit_protocol.json", plan)
    return plan


def prompt(tokenizer, question, aliases, passages):
    docs = "\n".join(f"{i}. ({p['title']}) {p['text']}" for i, p in enumerate(passages, 1))
    text = (
        "Assess evidence for the reference answer using only the supplied passages.\n"
        f"Question: {question}\nReference answers: {' | '.join(aliases)}\nPassages:\n{docs}\n\n"
        "A. The passages jointly establish the precise answer, including the asked relation and any qualifiers.\n"
        "B. The passages are related to the question but do not establish the reference answer. A mention alone is insufficient.\n"
        "C. The passages are unrelated to the question or its intermediate facts.\n"
        "D. The evidence is ambiguous or cannot be judged.\n"
        "Respond with the single best letter."
    )
    return tokenizer.apply_chat_template([{"role": "user", "content": text}], tokenize=False, add_generation_prompt=True)


def qualified(output):
    plan = json.loads((output / "audit_protocol.json").read_text())
    audit = load_records(output / "audit.jsonl")
    expected = {f"{q}/{arm}" for q in plan["ids"] for arm in ARMS}
    if audit.keys() != expected:
        raise ValueError("The alias-preserving audit is incomplete")
    return [q for q in plan["ids"] if [audit[f"{q}/{arm}"]["label"] for arm in ARMS] == plan["pair_eligibility"]]


async def review(args, llm, unused_retrieval, pairs, checkpoints, selected):
    tasks = {}
    for q in selected:
        state = checkpoints[q]
        for arm, passages in zip(ARMS, (unique_passages(state["passages"]), pairs[q]["passages"]), strict=True):
            evidence = evidence_for({**state, "passages": passages})
            encoded = llm.encode(prompt_for(llm.tokenizer, state, evidence, show_first=True))
            tasks[f"{q}/{arm}"] = (q, arm, evidence, encoded)

    async def decode(task):
        q, arm, evidence, encoded = task
        outputs = await llm.generate(encoded, max_tokens=MAX_ANSWER_TOKENS, temperature=0, top_p=1, n=1,
                                     stop=["</answer>"], logprobs=None, seed=BASE_SEED)
        generation, = outputs
        proposal = generation.text.strip()
        matched = proposal_matched(proposal, evidence)
        returned = (proposal if matched else checkpoints[q]["answer"]).strip()[:MAX_ANSWER_CHARS]
        return {"question_id": q, "arm": arm, "proposal": proposal, "answer": returned,
                "proposal_matched": matched, "prompt_tokens": generation.prompt_tokens,
                "generated_tokens": generation.generated_tokens}

    await collect(tasks, args.output / "reviews.jsonl", "Alias-preserving paired short reviews", args.concurrent, decode)


def run(args, pairs, checkpoints, predictions, plan):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(args.threads)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True, padding_side="left")
    ids = [tok.encode(label, add_special_tokens=False) for label in LABELS]
    if any(len(x) != 1 for x in ids):
        raise ValueError("The four label choices must each be one token")
    output = args.output / "audit.jsonl"
    existing = load_records(output) if output.exists() else {}
    tasks = []
    for q in plan["ids"]:
        original = unique_passages(checkpoints[q]["passages"])
        for arm, passages in zip(ARMS, (original, pairs[q]["passages"]), strict=True):
            key = f"{q}/{arm}"
            if key in existing:
                continue
            text = prompt(tok, checkpoints[q]["question"], predictions[q]["golden_answers"], passages)
            tasks.append((key, q, arm, tok.encode(text, add_special_tokens=False)))
    if not tasks:
        return
    tasks.sort(key=lambda x: (len(x[-1]), x[0]))
    model = AutoModelForCausalLM.from_pretrained(args.model, local_files_only=True, dtype=torch.float32,
                                                attn_implementation="sdpa").eval()
    label_tokens = torch.tensor([i[0] for i in ids])
    started = time.monotonic()
    with output.open("a", encoding="utf-8") as stream, torch.inference_mode():
        for i in range(0, len(tasks), args.batch):
            batch = tasks[i:i + args.batch]
            inputs = tok.pad({"input_ids": [x[-1] for x in batch]}, return_tensors="pt")
            logits = model(**inputs, use_cache=False, logits_to_keep=1).logits[:, -1].index_select(-1, label_tokens)
            probabilities = logits.softmax(-1)
            for (key, q, arm, tokens), row in zip(batch, probabilities, strict=True):
                scores = dict(zip(LABELS.values(), row.tolist(), strict=True))
                label = max(scores, key=scores.get)
                item = {"qid": key, "question_id": q, "arm": arm, "prompt_tokens": len(tokens),
                        "label": label, "option_probabilities": scores}
                stream.write(json.dumps(item, allow_nan=False) + "\n")
            stream.flush()
            print(f"Alias-preserving audit {i + len(batch)}/{len(tasks)} in {time.monotonic() - started:.0f}s",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    execution = parser.add_mutually_exclusive_group()
    execution.add_argument("--model", type=Path)
    execution.add_argument("--reviewer", type=Path)
    parser.add_argument("--threads", type=int, default=20)
    parser.add_argument("--batch", type=int, default=2)
    args = parser.parse_args()
    protocol, checkpoints, predictions = read_plan(args.native, args.runs, args.output)
    if not protocol.get("preserve_aliases"):
        raise ValueError("Supply the alias-preserving history experiment")
    pairs = load_records(args.output / "related_histories.jsonl")
    plan = audit_protocol(args.output, args.runs, predictions, pairs)
    print(f"Locked {plan['audited_pairs']} pairs for alias-preserving audit.", flush=True)
    if args.reviewer:
        if args.reviewer.name != "Qwen3-8B":
            parser.error("Use Qwen3-8B for the short reviews")
        selected = qualified(args.output)
        locked_json(args.output / "review_protocol.json", {"reviewer": "Qwen3-8B", "ids": selected,
                    "primary": "Pooled proposal token F1 before lexical acceptance, original minus alias-preserving replacement"})
        if not selected:
            return
        args.model = args.reviewer
        args.concurrent = 24
        with (args.output / ".review.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
                configure_offline_environment(Path(scratch))

                async def evaluate(config, llm, retrieval):
                    await review(config, llm, retrieval, pairs, checkpoints, selected)

                asyncio.run(with_tensor_services(args, evaluate, use_retrieval=False, allow_single=True))
    elif args.model:
        if args.model.name != AUDITOR or args.batch < 1 or args.threads < 1:
            parser.error(f"Supply a local {AUDITOR} checkpoint and positive threads/batch")
        run(args, pairs, checkpoints, predictions, plan)


if __name__ == "__main__":
    main()
