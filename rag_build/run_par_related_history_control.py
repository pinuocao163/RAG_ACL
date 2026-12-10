"""Test short rereading with original versus length-matched, related passages."""

from __future__ import annotations

import argparse
import fcntl
import json
import re
import tempfile
import time
from dataclasses import asdict
from pathlib import Path

from analyze_par_layer_a import STOPWORDS
from analyze_par_matched_budgets import MODEL_DIRS
from analyze_par_question_only import includes, passage_fields
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import MAX_ANSWER_TOKENS, evidence_for, load_records, normalize, prompt_for, proposal_matched
from rag_env.scoring import normalize_answer
from run_par_evidence_ablation import unique_passages
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS
from run_par_unselected_history_control import sha256_file

ARMS = ("original", "related")
DEEP = "unselected_equal_length_history/protocol.json"
RETRIEVAL_K = 64
MAX_PROMPT_GAP = 0.05
AUDITOR = "Qwen2.5-14B-Instruct"
LABELS = ("SUPPORTS", "RELATED_ONLY", "UNRELATED", "UNSURE")
AUDIT_INSTRUCTION = """Assess the passages for this question using only their contents.
Question: {question}
Reference answer and aliases: {aliases}
Passages:
{documents}

SUPPORTS: The passages establish that the reference answers the question, including every required hop and any qualifiers.
RELATED_ONLY: The passages share the subject, context, or a required intermediate fact, but they do not establish the reference answer.
UNRELATED: The passages do not inform the question or a required intermediate fact.
UNSURE: The passage content is ambiguous under these criteria.
Use no facts that are absent from the passages. Return exactly one label."""


def source(native, runs):
    base = native / MODEL_DIRS["llama"]
    return {"checkpoints": base / "checkpoints.jsonl", "predictions": base / "predictions.jsonl",
            "deep_history_protocol": runs / DEEP}


def frozen_inputs(native, runs):
    paths = source(native, runs)
    checkpoints = load_records(paths["checkpoints"])
    predictions = load_records(paths["predictions"])
    deep_ids = json.loads(paths["deep_history_protocol"].read_text())["question_ids"]
    return paths, checkpoints, predictions, deep_ids


def eligible_slots(checkpoint, prediction):
    gold = prediction["golden_answers"]
    history = unique_passages(checkpoint["passages"])
    return [i for i, p in enumerate(history) if includes(passage_fields([p]), gold)]


def prepare(native, runs, output, preserve_aliases=False):
    paths, checkpoints, predictions, deep_ids = frozen_inputs(native, runs)
    if (output / "protocol.json").exists():
        raise ValueError("The related-history protocol is already frozen")
    slots = {q: eligible_slots(checkpoints[q], predictions[q]) for q in deep_ids}
    slots = {q: indices for q, indices in sorted(slots.items()) if indices}
    proposal = {
        "source_questions": len(deep_ids), "candidate_questions": len(slots), "target_slots": slots,
        "question_only_top_k": RETRIEVAL_K, "max_full_prompt_relative_length_gap": MAX_PROMPT_GAP,
        "selection": "All deep initially EM-wrong Llama histories with a gold alias, filtered on control construction and evidence audit before new review.",
        "intervention": "Replace only gold-alias-bearing history passages using unused question-only dense hits with contextual overlap, without any gold alias. Preserve the first-answer match decision and other passages.",
        "audit": {"model": AUDITOR, "original": "SUPPORTS", "related": "RELATED_ONLY"},
        "primary": "Original minus related for raw proposal token F1 after a single short reread. Accepted-answer effects measure the lexical fallback policy. Both arms show the draft, use no probe and omit gold from the reviewer prompt.",
        "sha256": {key: sha256_file(path) for key, path in paths.items()},
    }
    if preserve_aliases:
        proposal["preserve_aliases"] = True
        proposal["intervention"] = (
            "Replace gold-alias-bearing slots with unused top-64 question-only hits. Match the exact set of "
            "normalized reference aliases in each replaced slot, preserve the question/draft/history, and keep "
            "the reviewer prompt lengths within 5 percent for both tokenizers.")
        proposal["sha256"]["source_candidates"] = sha256_file(runs / "related_history_control/candidates.jsonl")
    write_json(output / "protocol.json", proposal)
    print(f"Frozen {len(slots)} alias-bearing deep errors out of {len(deep_ids)}.", flush=True)


def read_plan(native, runs, output):
    paths, checkpoints, predictions, _ = frozen_inputs(native, runs)
    plan = json.loads((output / "protocol.json").read_text())
    if plan.get("preserve_aliases") and (runs / "related_history_control/candidates.jsonl").is_file():
        paths["source_candidates"] = runs / "related_history_control/candidates.jsonl"
    if any(plan["sha256"][key] != sha256_file(path) for key, path in paths.items()):
        raise ValueError("The frozen history inputs have changed")
    return plan, checkpoints, predictions


def retrieve(output, plan, checkpoints, assets):
    from rag_env.retriever import DenseRetriever

    path = output / "candidates.jsonl"
    saved = load_records(path) if path.exists() else {}
    ids = [q for q in plan["target_slots"] if q not in saved]
    if not ids:
        return
    retriever = DenseRetriever(assets, device="cuda:0")
    with path.open("a", encoding="utf-8") as stream:
        for offset in range(0, len(ids), 32):
            batch = ids[offset:offset + 32]
            docs = retriever.search([checkpoints[q]["question"].strip() for q in batch], k=RETRIEVAL_K)
            for qid, passages in zip(batch, docs, strict=True):
                stream.write(json.dumps({"qid": qid, "passages": [asdict(p) for p in passages]}, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Candidate retrieval {offset + len(batch)}/{len(ids)}", flush=True)


def content_words(text):
    return set(normalize(text).split()) - STOPWORDS


def alias_signature(passage, aliases):
    fields = passage_fields([passage])
    return frozenset(a for alias in aliases if (a := normalize_answer(alias)) and any(f" {a} " in text for text in fields))


def select_replacements(record, prediction, slots, candidates, tokenizer, *, preserve_aliases=False):
    history = unique_passages(record["passages"])
    seen = {p["pid"] for p in history}
    choices = []
    gold = prediction["golden_answers"]
    draft = record["answer"]
    question_words = content_words(record["question"])
    for rank, p in enumerate(candidates, 1):
        fields = passage_fields([p])
        words = content_words(f"{p['title']} {p['text']}")
        aliases = alias_signature(p, gold)
        if p["pid"] not in seen and bool(aliases) == preserve_aliases and question_words & words:
            size = len(tokenizer.encode(f"{p['title']} {p['text']}", add_special_tokens=False))
            choices.append((rank, p, words, size, includes(fields, [draft]), aliases))
    related = history.copy()
    replacements = []
    for i in slots:
        target = history[i]
        target_text = f"{target['title']} {target['text']}"
        target_words = content_words(target_text)
        target_len = len(tokenizer.encode(target_text, add_special_tokens=False))
        target_has_draft = includes(passage_fields([target]), [draft])
        target_aliases = alias_signature(target, gold) if preserve_aliases else frozenset()
        ranked = []
        for rank, doc, words, length, has_draft, aliases in choices:
            overlap = len(target_words & words) / max(1, len(target_words | words))
            gap = abs(length - target_len)
            if (doc["pid"] not in seen and aliases == target_aliases and
                    gap <= max(12, round(0.18 * target_len)) and has_draft == target_has_draft):
                if overlap > 0:
                    ranked.append((-overlap, gap, rank, doc))
        if not ranked:
            return None
        neg_overlap, gap, rank, chosen = min(ranked)
        seen.add(chosen["pid"])
        related[i] = {k: chosen[k] for k in ("pid", "title", "text")}
        replacements.append({"slot": i, "original_pid": target["pid"], "new_pid": chosen["pid"],
                             "question_query_rank": rank, "original_word_overlap": -neg_overlap, "token_gap": gap})
    return history, related, replacements


def construct(output, plan, checkpoints, predictions, models, candidates=None):
    from transformers import AutoTokenizer

    tokenizers = {key: AutoTokenizer.from_pretrained(models / folder, local_files_only=True)
                  for key, folder in MODEL_DIRS.items()}
    candidate_rows = load_records(candidates or output / "candidates.jsonl")
    if candidate_rows.keys() != plan["target_slots"].keys():
        raise ValueError("Candidate retrieval is incomplete")
    constructed = []
    for qid, slots in plan["target_slots"].items():
        checkpoint = checkpoints[qid]
        histories = select_replacements(checkpoint, predictions[qid], slots, candidate_rows[qid]["passages"],
                                        tokenizers["llama"], preserve_aliases=plan.get("preserve_aliases", False))
        if histories is None:
            continue
        original, related, replacements = histories
        records = {arm: {**checkpoint, "passages": docs} for arm, docs in zip(ARMS, (original, related), strict=True)}
        evidence = {arm: evidence_for(row) for arm, row in records.items()}
        if evidence["original"].grounded(checkpoint["answer"]) != evidence["related"].grounded(checkpoint["answer"]):
            continue
        lengths = {key: {arm: len(tokenizer.encode(prompt_for(tokenizer, row, evidence[arm], show_first=True),
                                                         add_special_tokens=False)) for arm, row in records.items()}
                   for key, tokenizer in tokenizers.items()}
        if any(abs(pair["related"] - pair["original"]) > MAX_PROMPT_GAP * pair["original"] for pair in lengths.values()):
            continue
        constructed.append({"qid": qid, "passages": related, "replacements": replacements, "prompt_lengths": lengths})
    with (output / "related_histories.jsonl").open("w", encoding="utf-8") as stream:
        stream.writelines(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n" for row in constructed)
    print(f"Constructed {len(constructed)}/{len(candidate_rows)} matched histories.", flush=True)


def accepted_ids(output):
    controls = load_records(output / "related_histories.jsonl")
    audit = load_records(output / "audit.jsonl")
    expected = {f"{q}/{arm}" for q in controls for arm in ARMS}
    if audit.keys() != expected:
        raise ValueError("The evidence audit is incomplete")
    return [q for q in sorted(controls) if all(audit[f"{q}/{arm}"]["label"] == label
                                              for arm, label in zip(ARMS, ("SUPPORTS", "RELATED_ONLY"), strict=True))]


def decode(output, plan, checkpoints, predictions, args):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    is_audit = args.command == "audit"
    if is_audit and args.model.name != AUDITOR:
        raise ValueError(f"The frozen audit model is {AUDITOR}")
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    controls = load_records(output / "related_histories.jsonl")
    ids = sorted(controls) if is_audit else accepted_ids(output)
    path = output / ("audit.jsonl" if is_audit else f"review_{args.reviewer}.jsonl")
    existing = load_records(path) if path.exists() else {}
    tasks = []
    for qid in ids:
        checkpoint = checkpoints[qid]
        histories = (unique_passages(checkpoint["passages"]), controls[qid]["passages"])
        for arm, passages in zip(ARMS, histories, strict=True):
            rid = f"{qid}/{arm}"
            if rid in existing:
                continue
            record = {**checkpoint, "passages": passages}
            evidence = evidence_for(record)
            if is_audit:
                user = AUDIT_INSTRUCTION.format(question=record["question"], aliases=" | ".join(predictions[qid]["golden_answers"]),
                                                documents="\n".join(f"[{i}] ({p['title']}) {p['text']}" for i, p in enumerate(passages, 1)))
                prompt = tokenizer.apply_chat_template([{"role": "user", "content": user}], tokenize=False, add_generation_prompt=True)
            else:
                prompt = prompt_for(tokenizer, record, evidence, show_first=True)
            tokens = tokenizer.encode(prompt, add_special_tokens=False)
            if not is_audit and len(tokens) != controls[qid]["prompt_lengths"][args.reviewer][arm]:
                raise ValueError(f"{rid}: changed reviewer prompt")
            tasks.append((rid, qid, arm, evidence, tokens))
    if not tasks:
        return
    max_tokens = 16 if is_audit else MAX_ANSWER_TOKENS
    context = max(len(tokens) + max_tokens for *_, tokens in tasks)
    model = LLM(model=str(args.model), dtype="bfloat16", gpu_memory_utilization=args.gpu_memory_utilization,
                tokenizer=str(args.model), max_model_len=context, max_num_seqs=args.max_seqs,
                max_num_batched_tokens=4096, enable_prefix_caching=True, enable_chunked_prefill=True,
                seed=BASE_SEED, disable_log_stats=True)
    params = SamplingParams(temperature=0.0, max_tokens=max_tokens, seed=BASE_SEED,
                            stop=["</answer>"] if not is_audit else None)
    print(f"{args.command}: {len(tasks)} calls on {len(ids)} questions.", flush=True)
    started = time.monotonic()
    with path.open("a", encoding="utf-8") as stream:
        for offset in range(0, len(tasks), 256):
            batch = tasks[offset:offset + 256]
            outputs = model.generate([TokensPrompt(prompt_token_ids=t[-1]) for t in batch], params, use_tqdm=False)
            for (rid, qid, arm, evidence, tokens), output_row in zip(batch, outputs, strict=True):
                raw, = output_row.outputs
                text = raw.text.strip()
                row = {"qid": rid, "question_id": qid, "arm": arm, "prompt_tokens": len(tokens),
                       "generated_tokens": len(raw.token_ids), "raw": text}
                if is_audit:
                    label = re.match(r"^(SUPPORTS|RELATED_ONLY|UNRELATED|UNSURE)\b", text.upper())
                    row["label"] = label[1] if label else "UNPARSED"
                else:
                    proposal = text.removeprefix("<answer>").split("</answer>", 1)[0].strip()
                    matched = proposal_matched(proposal, evidence)
                    answer = (proposal if matched else checkpoints[qid]["answer"]).strip()[:MAX_ANSWER_CHARS]
                    row.update({"proposal": proposal, "proposal_matched": matched, "answer": answer})
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
            print(f"{args.command}: {offset + len(batch)}/{len(tasks)} in {time.monotonic() - started:.0f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("--preserve-aliases", action="store_true")
    commands.add_parser("retrieve").add_argument("assets", type=Path)
    commands.add_parser("construct").add_argument("models", type=Path)
    for command in ("audit", "review"):
        sub = commands.add_parser(command)
        sub.add_argument("model", type=Path)
        sub.add_argument("--gpu-memory-utilization", type=float, required=True)
        sub.add_argument("--max-seqs", type=int, default=48)
        if command == "review":
            sub.add_argument("reviewer", choices=MODEL_DIRS)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / f".{getattr(args, 'reviewer', args.command)}.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.command == "prepare":
            prepare(args.native, args.runs, args.output, args.preserve_aliases)
            return
        plan, checkpoints, predictions = read_plan(args.native, args.runs, args.output)
        with tempfile.TemporaryDirectory(prefix="par-related-") as scratch:
            configure_offline_environment(Path(scratch))
            if args.command == "retrieve":
                retrieve(args.output, plan, checkpoints, args.assets)
            elif args.command == "construct":
                candidates = args.runs / "related_history_control/candidates.jsonl" if plan.get("preserve_aliases") else None
                construct(args.output, plan, checkpoints, predictions, args.models, candidates)
            else:
                decode(args.output, plan, checkpoints, predictions, args)


if __name__ == "__main__":
    main()
