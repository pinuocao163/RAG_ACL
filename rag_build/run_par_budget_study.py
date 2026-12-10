"""Generate shared one-review outcomes for PAR's equal-call-count controls."""

from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import asdict
from pathlib import Path

from par_budget_study import (
    MAX_ANSWER_TOKENS,
    PROBE_K,
    Passage,
    choose_gates,
    evidence_for,
    initial_budget,
    load_records,
    prompt_for,
    proposal_matched,
)


def read_outcomes(path: Path) -> dict[tuple[str, str], dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    records = {(row["qid"], row["mode"]): row for row in rows}
    if len(records) != len(rows):
        raise ValueError(f"Duplicate review outcomes in {path}")
    return records


def retrieve_probes(args, checkpoints, selected, placement):
    from rag_env.retriever import DenseRetriever

    path = args.output / "probes.jsonl"
    probes = load_records(path) if path.exists() else {}
    if probes.keys() - selected:
        raise ValueError("Cached probes do not match the frozen allocation")
    missing = sorted(selected - probes.keys())
    if not missing:
        return probes
    retriever = DenseRetriever(args.assets, device="cuda:1", spill_device="cuda:0",
                               spill_rows=placement.spill_rows)
    with path.open("a", encoding="utf-8") as stream:
        for start in range(0, len(missing), 128):
            qids = missing[start:start + 128]
            queries = [f"{checkpoints[q]['question'].strip()} {checkpoints[q]['answer']}" for q in qids]
            for qid, passages in zip(qids, retriever.search(queries, PROBE_K), strict=True):
                if len(passages) != PROBE_K:
                    raise RuntimeError(f"{qid}: expected {PROBE_K} probe passages")
                row = {"qid": qid, "passages": [asdict(passage) for passage in passages]}
                probes[qid] = row
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Retrieved {len(probes)}/{len(selected)} review probes", flush=True)
    return probes


def generate_reviews(args, checkpoints, probes, scheduled, existing, placement) -> None:
    from vllm import LLM, SamplingParams
    from vllm.inputs import TokensPrompt

    llm = LLM(
        model=str(args.model), dtype="bfloat16", max_model_len=16384,
        gpu_memory_utilization=placement.llm_gpu_memory_utilization,
        enable_prefix_caching=True, max_num_seqs=256, seed=0,
    )
    tokenizer = llm.get_tokenizer()
    params = SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
    missing = sorted(scheduled - existing.keys())
    with (args.output / "outcomes.jsonl").open("a", encoding="utf-8") as stream:
        for start in range(0, len(missing), args.review_batch):
            keys = missing[start:start + args.review_batch]
            prompts = []
            states = []
            for qid, mode in keys:
                record = checkpoints[qid]
                budget = initial_budget(record)
                probe = []
                if mode == "probe":
                    budget.charge_retrieval(1, PROBE_K)
                    probe = [Passage(**p) for p in probes[qid]["passages"]]
                evidence = evidence_for(record, probe)
                prompt = prompt_for(tokenizer, record, evidence, show_first=True)
                ids = tokenizer.encode(prompt, add_special_tokens=False)
                if budget.charge_llm(len(ids), MAX_ANSWER_TOKENS, 1) != MAX_ANSWER_TOKENS:
                    raise RuntimeError(f"{qid}: review cap differs from the shared quota")
                prompts.append(TokensPrompt(prompt_token_ids=ids))
                states.append((record, evidence, len(ids)))
            responses = llm.generate(prompts, params, use_tqdm=False)
            for (qid, mode), (record, evidence, prompt_tokens), response in zip(keys, states, responses, strict=True):
                completion = response.outputs[0]
                proposal = completion.text.strip()
                matched = proposal_matched(proposal, evidence)
                output = {
                    "qid": qid, "mode": mode, "proposal": proposal, "proposal_matched": matched,
                    "first_matched": evidence.grounded(record["answer"]),
                    "answer": (proposal if matched else record["answer"]).strip()[:300],
                    "llm_calls": 1, "retrieval_calls": int(mode == "probe"),
                    "prompt_tokens": prompt_tokens, "generated_tokens": len(completion.token_ids),
                }
                existing[(qid, mode)] = output
                stream.write(json.dumps(output, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"Generated {len(existing)}/{len(scheduled)} review answers", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoints", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("model", type=Path)
    parser.add_argument("assets", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--review-batch", type=int, default=256)
    args = parser.parse_args()
    checkpoints = load_records(args.checkpoints)
    metadata = load_records(args.predictions)
    gates = choose_gates(checkpoints, metadata, load_records(args.output / "confidence.jsonl"))
    selection = args.output / "selection.json"
    if selection.exists():
        if json.loads(selection.read_text()) != gates:
            raise ValueError("The requested allocation differs from the stored experiment")
    else:
        selection.write_text(json.dumps(gates, indent=2) + "\n", encoding="utf-8")
    selected = {qid for policy in gates["gates"].values() for qid in policy}
    scheduled = {(qid, "probe") for qid in selected}
    scheduled.update((qid, "no_probe") for qid in gates["gates"]["lexical"])
    existing = read_outcomes(args.output / "outcomes.jsonl")
    if existing.keys() - scheduled:
        raise ValueError("Cached outcomes do not match the frozen allocation")
    if scheduled <= existing.keys():
        return
    print(f"Frozen allocation, {len(gates['gates']['lexical'])} reviews per gate, "
          f"{len(selected)} unique probes, {len(scheduled)} review answers", flush=True)

    from evaluate import configure_offline_environment
    from rag_env.placement import check_devices, wait_for_placement
    from rag_env.retriever import index_layout
    import torch

    with tempfile.TemporaryDirectory(prefix="par-budget-") as scratch:
        configure_offline_environment(Path(scratch))
        placement = wait_for_placement(*index_layout(args.assets))
        print(placement.describe(), flush=True)
        check_devices(placement)
        probes = retrieve_probes(args, checkpoints, selected, placement)
        torch.cuda.empty_cache()
        generate_reviews(args, checkpoints, probes, scheduled, existing, placement)


if __name__ == "__main__":
    main()
