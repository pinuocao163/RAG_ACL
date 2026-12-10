"""Apply the repeated-run gates to the same 500 question IDs on archived first answers."""

from __future__ import annotations

import argparse
import json
import tempfile
from collections import defaultdict
from pathlib import Path

from analyze_par_layer_a import post_retrieval_feature_map, predict_ridge_post
from analyze_par_layer_b import select_two_stage
from analyze_par_routing import write_json
from analyze_par_submission import QUESTION_QUERY
from evaluate import configure_offline_environment
from par_budget_study import budget_eligible, evidence_for, load_records, prompt_for, proposal_matched
from rag_env import Passage
from run_par_evidence_ablation import sha256_file
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS
from run_par_reasoning_review import SHORT_SUFFIX, parse_thinking
from run_par_repeated_e2e_runs import THINKING_CAP, fit_locked_models, tie_hash

POLICIES = ("pre_lex_k3", "postlex_p30_k3")


def paths(runs):
    root = runs / "routing_study"
    frozen = root / "confirmation/Qwen3-8B"
    return {"checkpoints": frozen / "checkpoints.jsonl", "predictions": frozen / "predictions.jsonl",
            "question_only": root / "confirmation_questions/Qwen3-8B/question_only.jsonl",
            "repeated_protocol": runs / "repeated_e2e_runs/protocol.json"}


def prepare(native, runs, output):
    files = paths(runs)
    ids = json.loads(files["repeated_protocol"].read_text())["question_ids"]
    checkpoints, predictions, probes = (load_records(files[k]) for k in ("checkpoints", "predictions", "question_only"))
    datasets = defaultdict(list)
    for q in ids:
        datasets[predictions[q]["dataset"]].append(q)
    eligible = {q for q in ids if budget_eligible(checkpoints[q])}
    forced = {q: checkpoints[q]["forced"] for q in eligible}
    lexical = {q: (int(not evidence_for(checkpoints[q]).grounded(checkpoints[q]["answer"])), tie_hash("e2e_lex", q))
               for q in eligible}
    _, pre = select_two_stage(lexical, lexical, datasets, forced, eligible, 10, 10)
    pool, _ = select_two_stage(lexical, lexical, datasets, forced, eligible, 30, 10)
    _, fit = fit_locked_models(native, runs)
    dummy = {q: {"history": [], QUESTION_QUERY: []} for q in pool}
    features = post_retrieval_feature_map(checkpoints, probes, dummy, QUESTION_QUERY, dict.fromkeys(pool, 0.0), pool)
    post_order = {q: (predict_ridge_post(features[q], fit), tie_hash("e2e_pl", q)) for q in pool}
    _, post = select_two_stage(lexical, post_order, datasets, forced, eligible, 30, 10)
    selections = dict(zip(POLICIES, (pre, post), strict=True))
    if any(len(picks) != 50 for picks in selections.values()):
        raise ValueError("Expected exactly 50 review calls per policy")
    if any(checkpoints[q]["usage"]["generated_tokens"] + THINKING_CAP > 4096 for q in set(pre + post)):
        raise ValueError("A selected frozen state cannot fit the repeated-run thinking cap")
    write_json(output / "protocol.json", {"question_ids": ids, "pool": pool, "selections": selections,
               "sha256": {key: sha256_file(path) for key, path in files.items()},
               "review": "Question-only cached top-3, visible draft, native greedy 2048-token reasoning, separate policy batches"})
    print(f"Locked 50 reviews per policy on the same {len(ids)} questions. Selection overlap {len(set(pre) & set(post))}.", flush=True)


def run(runs, output, model, utilization):
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    plan = json.loads((output / "protocol.json").read_text())
    files = paths(runs)
    if any(sha256_file(path) != plan["sha256"][name] for name, path in files.items()):
        raise ValueError("A frozen bridge input has changed")
    checkpoints, probes = (load_records(files[k]) for k in ("checkpoints", "question_only"))
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    end_id, = tokenizer.encode("</think>", add_special_tokens=False)
    tasks = {}
    for policy, selection in plan["selections"].items():
        path = output / f"reviews_{policy}.jsonl"
        done = load_records(path) if path.exists() else {}
        tasks[policy] = []
        for q in selection:
            if q in done:
                continue
            checkpoint = checkpoints[q]
            evidence = evidence_for(checkpoint, [Passage(**row) for row in probes[q]["passages"]])
            short = prompt_for(tokenizer, checkpoint, evidence, show_first=True)
            if not short.endswith(SHORT_SUFFIX):
                raise ValueError("Expected the archived Qwen3 native template")
            tokens = tokenizer.encode(short.removesuffix(SHORT_SUFFIX), add_special_tokens=False)
            tasks[policy].append((q, evidence, tokens))
    if not any(tasks.values()):
        return
    context = max(len(tokens) + THINKING_CAP for batch in tasks.values() for _, _, tokens in batch)
    llm = LLM(model=str(model), dtype="bfloat16", gpu_memory_utilization=utilization, max_model_len=context,
              max_num_seqs=64, max_num_batched_tokens=4096, enable_prefix_caching=True, enable_chunked_prefill=True,
              seed=BASE_SEED, disable_log_stats=True)
    params = SamplingParams(temperature=0.0, max_tokens=THINKING_CAP, seed=BASE_SEED)
    for policy, batch in tasks.items():
        if not batch:
            continue
        outputs = llm.generate([TokensPrompt(prompt_token_ids=tokens) for _, _, tokens in batch], params, use_tqdm=True)
        with (output / f"reviews_{policy}.jsonl").open("a", encoding="utf-8") as stream:
            for (q, evidence, tokens), result in zip(batch, outputs, strict=True):
                completion, = result.outputs
                proposal, reasoning_tokens, closed = parse_thinking(tokenizer, list(completion.token_ids), end_id)
                proposal = proposal[:MAX_ANSWER_CHARS]
                matched = proposal_matched(proposal, evidence)
                answer = proposal if matched else checkpoints[q]["answer"]
                row = {"qid": q, "proposal": proposal, "proposal_matched": matched, "answer": answer,
                       "prompt_tokens": len(tokens), "generated_tokens": len(completion.token_ids),
                       "closed": closed, "thought_tokens": reasoning_tokens}
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{policy}: completed {len(batch)} reviews.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("native", type=Path)
    parser.add_argument("runs", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if not (args.output / "protocol.json").exists():
        prepare(args.native, args.runs, args.output)
    with tempfile.TemporaryDirectory(prefix="par-frozen-bridge-") as scratch:
        configure_offline_environment(Path(scratch))
        run(args.runs, args.output, args.model, args.gpu_memory_utilization)


if __name__ == "__main__":
    main()
