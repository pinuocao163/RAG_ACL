"""Bridge-query follow-up arm for the depth-0 2x2 (558 Confirmation + 796 New-validation Qwen3-8B zero-search stops).

The published 2x2 draws the follow-up passages P2 from ranks 4-6 of the same question-only query that produced P1.
Here P2b comes from a different query: Qwen3-8B writes one bridge query from (Q, P1) with the history-conditioned
rewrite instruction of run_par_query_rewrite_control (the draft is never shown), and P2b is the first three passages
of that query not already in P1.  P2b is then held fixed across the three cells of the 2x2:
  b0: draft a0, empty history      -> Retrieve(P2b)      vs. cached Reread(empty)
  fx: draft a0, history P1         -> Retrieve(P1 + P2b) vs. cached Reread(P1)       [fixed-draft decomposition]
  b1: draft a1, history P1         -> Retrieve(P1 + P2b) vs. cached Reread(P1)
The same-query retrieve arms are re-decoded in this session as a reproducibility check of the cached 2x2.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import time
from collections import Counter
from dataclasses import asdict
from pathlib import Path

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from par_budget_study import HERE, MAX_ANSWER_TOKENS, evidence_for, load_records, prompt_for, proposal_matched
from rag_env import Passage
from rag_env.scoring import exact_match, normalize_answer, token_f1
from run_par_depth0_followup_2x2 import load_cohorts, permissive_accepted
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS
from run_par_query_rewrite_control import MAX_QUERY_TOKENS, REWRITE_INSTRUCTION, clean_query, rewrite_prompt_for
from run_par_reasoning_review import digest

SOURCE = "depth0_followup_2x2"
SEARCH_K = 20
MULTI_HOP = {"hotpotqa", "2wikimultihopqa", "musique", "bamboogle"}
ARMS = ("rt0_bridge", "rtfx_bridge", "rt1_bridge", "rt0_same_replay", "rt1_same_replay")


def inputs(runs: Path) -> dict[str, Path]:
    src = runs / SOURCE
    return {
        "rankings": src / "rankings_p1_p2.jsonl",
        "branch1_drafts": src / "branch1_drafts.jsonl",
        "four_arm_reviews": src / "four_arm_reviews.jsonl",
        "conf_checkpoints": runs / "routing_study/confirmation/Qwen3-8B/checkpoints.jsonl",
        "val_checkpoints": runs / "action_validation/checkpoints.jsonl",
    }


def p1_record(rec: dict, rankings: dict) -> dict:
    return {**rec, "passages": [{"pid": p["pid"], "title": p["title"], "text": p["text"]} for p in rankings["p1"]]}


def docs(rows: list[dict]) -> list[Passage]:
    return [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=0.0) for p in rows]


def all_states(runs: Path) -> dict[str, tuple[str, dict]]:
    states = {}
    for cname, cdata in load_cohorts(runs).items():
        for q, rec in cdata["checkpoints"].items():
            states[q] = (cname, rec)
    return states


def prepare(runs: Path, output: Path) -> dict:
    path = output / "protocol.json"
    paths = inputs(runs)
    if path.exists():
        plan = json.loads(path.read_text(encoding="utf-8"))
        for name, p in paths.items():
            if digest(p) != plan["sha256"][name]:
                raise ValueError(f"Input {name} changed since the protocol was frozen")
        return plan
    cohorts = load_cohorts(runs)
    plan = {
        "model": "Qwen/Qwen3-8B",
        "precision": "BF16 (vLLM)",
        "cohorts": {k: {"n": len(v["ids"]), "question_ids": v["ids"]} for k, v in cohorts.items()},
        "bridge_query": "One greedy Qwen3-8B call with the run_par_query_rewrite_control instruction over (Q, P1); draft never shown",
        "rewrite_instruction": REWRITE_INSTRUCTION,
        "max_query_tokens": MAX_QUERY_TOKENS,
        "p2b_definition": f"First 3 passages of the bridge query's e5 top-{SEARCH_K} whose pid is not in P1",
        "review": "Short Show prompt (prompt_for, 32-token cap, greedy), identical to the published 2x2 retrieve arms",
        "rereads": "Reused from the published 2x2 cache: reread_0 (empty, a0), retrieve_0_p1 (P1, a0), reread_1 (P1, a1)",
        "primary_contrast": "(T-R) with P2b at (P1, a1), and the bridge interaction (T-R)_{empty,a0} - (T-R)_{P1,a1}",
        "acceptance": ["permissive", "lexical"],
        "seed": BASE_SEED,
        "sha256": {name: digest(p) for name, p in paths.items()},
    }
    write_json(path, plan)
    return plan


def build_engine(args, max_model_len: int):
    from vllm import AsyncEngineArgs, AsyncLLMEngine
    return AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=str(args.model), tokenizer=str(args.model), dtype="bfloat16", tensor_parallel_size=1,
        max_model_len=max_model_len, gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=True, max_num_seqs=args.max_seqs,
        max_num_batched_tokens=max(args.max_batched_tokens, max_model_len), seed=BASE_SEED,
    ))


async def decode_all(engine, tasks: list[tuple[str, list[int]]], params, label: str, workers: int) -> dict[str, object]:
    from vllm.inputs import TokensPrompt
    queue: asyncio.Queue = asyncio.Queue()
    for item in tasks:
        queue.put_nowait(item)
    results, started = {}, time.monotonic()

    async def worker():
        while True:
            try:
                key, tids = queue.get_nowait()
            except asyncio.QueueEmpty:
                return
            final = None
            async for out in engine.generate(TokensPrompt(prompt_token_ids=tids), params, f"{label}-{key}"):
                final = out
            results[key] = (final.outputs[0], len(tids))
            if len(results) % 500 == 0 or len(results) == len(tasks):
                print(f"{label}: {len(results)}/{len(tasks)} in {time.monotonic() - started:.0f}s", flush=True)

    async with asyncio.TaskGroup() as group:
        for _ in range(min(workers, len(tasks))):
            group.create_task(worker())
    return results


async def phase_rewrite(args) -> None:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    out_path = args.output / "bridge_queries.jsonl"
    if out_path.exists():
        print("Bridge queries already decoded.", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    rankings = load_records(inputs(args.runs)["rankings"])
    states = all_states(args.runs)
    tasks, meta = [], {}
    for q, (cname, rec) in sorted(states.items()):
        prompt = rewrite_prompt_for(tokenizer, rec, evidence_for(p1_record(rec, rankings[q])))
        tasks.append((q, tokenizer.encode(prompt, add_special_tokens=False)))
        meta[q] = (cname, rec)
    engine = build_engine(args, 4096)
    params = SamplingParams(temperature=0.0, max_tokens=MAX_QUERY_TOKENS, stop=["</search>"], seed=BASE_SEED,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    t0 = time.monotonic()
    try:
        results = await decode_all(engine, tasks, params, "bridge-query", args.max_seqs)
    finally:
        engine.shutdown_background_loop()
    with out_path.open("w", encoding="utf-8") as stream:
        for q, _ in tasks:
            out, n_prompt = results[q]
            cname, rec = meta[q]
            query, fallback = clean_query(out.text, rec["question"])
            stream.write(json.dumps({
                "qid": q, "cohort": cname, "raw_query": out.text.strip(), "query": query, "used_fallback": fallback,
                "same_as_question": normalize_answer(query) == normalize_answer(rec["question"]),
                "prompt_tokens": n_prompt, "generated_tokens": len(out.token_ids),
            }, ensure_ascii=False) + "\n")
    write_json(args.output / "rewrite_session.json", {"seconds": time.monotonic() - t0, "n": len(tasks),
                                                       "gpu_memory_utilization": args.gpu_memory_utilization})


def phase_retrieve(args) -> None:
    import torch
    from rag_env.retriever import DenseRetriever

    out_path = args.output / "bridge_rankings.jsonl"
    if out_path.exists():
        print("Bridge rankings already retrieved.", flush=True)
        return
    queries = load_records(args.output / "bridge_queries.jsonl")
    rankings = load_records(inputs(args.runs)["rankings"])
    retriever = DenseRetriever(args.assets, device="cuda:0", stream_index=True, score_chunk_rows=250_000)
    items = sorted(queries)
    t0 = time.monotonic()
    rows = []
    for start in range(0, len(items), 256):
        batch = items[start:start + 256]
        for q, ranked in zip(batch, retriever.search([queries[q]["query"] for q in batch], SEARCH_K)):
            p1_ids = {p["pid"] for p in rankings[q]["p1"]}
            p2b = [p for p in ranked if p.pid not in p1_ids][:3]
            if len(p2b) != 3:
                raise ValueError(f"Fewer than 3 unseen bridge passages for {q}")
            rows.append({"qid": q, "cohort": queries[q]["cohort"], "query": queries[q]["query"],
                         "top3_overlap_p1": sum(p.pid in p1_ids for p in ranked[:3]),
                         "p2b": [asdict(p) for p in p2b]})
        print(f"Bridge retrieval {min(start + 256, len(items))}/{len(items)} in {time.monotonic() - t0:.0f}s", flush=True)
    with out_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    write_json(args.output / "retrieval_session.json", {"seconds": time.monotonic() - t0, "n": len(rows), "k": SEARCH_K})
    del retriever
    torch.cuda.empty_cache()


def arm_inputs(rec0: dict, a1: str, rank: dict, p2b: list[dict]) -> dict[str, tuple[dict, list[Passage]]]:
    rec_fx = p1_record(rec0, rank)
    rec1 = {**rec_fx, "answer": a1}
    return {
        "rt0_bridge": (rec0, docs(p2b)),
        "rtfx_bridge": (rec_fx, docs(p2b)),
        "rt1_bridge": (rec1, docs(p2b)),
        "rt0_same_replay": (rec0, docs(rank["p2"])),
        "rt1_same_replay": (rec1, docs(rank["p2"])),
    }


async def phase_review(args) -> None:
    from transformers import AutoTokenizer
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    out_path = args.output / "bridge_reviews.jsonl"
    if out_path.exists():
        print("Bridge reviews already decoded.", flush=True)
        return
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    paths = inputs(args.runs)
    rankings, b1 = load_records(paths["rankings"]), load_records(paths["branch1_drafts"])
    bridge = load_records(args.output / "bridge_rankings.jsonl")
    states = all_states(args.runs)
    tasks, keys = [], {}
    for q, (cname, rec0) in sorted(states.items()):
        for arm, (rec, extra) in arm_inputs(rec0, b1[q]["answer_a1"], rankings[q], bridge[q]["p2b"]).items():
            prompt = prompt_for(tokenizer, rec, evidence_for(rec, extra), show_first=True)
            key = f"{arm}::{q}"
            tasks.append((key, tokenizer.encode(prompt, add_special_tokens=False)))
            keys[key] = (q, arm)
    max_prompt = max(len(t) for _, t in tasks)
    engine = build_engine(args, max(2048, max_prompt + MAX_ANSWER_TOKENS + 64))
    params = SamplingParams(temperature=0.0, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"], seed=BASE_SEED,
                            output_kind=RequestOutputKind.FINAL_ONLY)
    t0 = time.monotonic()
    try:
        results = await decode_all(engine, tasks, params, "bridge-review", args.max_seqs)
    finally:
        engine.shutdown_background_loop()
    rows: dict[str, dict] = {}
    for key, (q, arm) in keys.items():
        out, n_prompt = results[key]
        row = rows.setdefault(q, {"qid": q, "cohort": states[q][0], "arms": {}})
        row["arms"][arm] = {"proposal": out.text.strip(), "prompt_tokens": n_prompt,
                            "generated_tokens": len(out.token_ids), "finish_reason": out.finish_reason}
    with out_path.open("w", encoding="utf-8") as stream:
        for q in sorted(rows):
            stream.write(json.dumps(rows[q], ensure_ascii=False) + "\n")
    write_json(args.output / "review_session.json", {"seconds": time.monotonic() - t0, "n_prompts": len(tasks),
                                                      "max_prompt_tokens": max_prompt})


def analyze(runs: Path, output: Path) -> dict:
    paths = inputs(runs)
    rankings, b1 = load_records(paths["rankings"]), load_records(paths["branch1_drafts"])
    cached = load_records(paths["four_arm_reviews"])
    queries = load_records(output / "bridge_queries.jsonl")
    bridge = load_records(output / "bridge_rankings.jsonl")
    reviews = load_records(output / "bridge_reviews.jsonl")
    report = {"cohorts": {}}
    for cname, cdata in load_cohorts(runs).items():
        ids, cps, preds = cdata["ids"], cdata["checkpoints"], cdata["predictions"]
        strata = datasets(preds, ids)
        hop = {q: ("multi" if preds[q]["dataset"].lower() in MULTI_HOP else "single") for q in ids}
        modes = {}
        for mode in ("permissive", "lexical"):
            f1, em = {}, {}
            for q in ids:
                rec0, golds, a1 = cps[q], preds[q]["golden_answers"], b1[q]["answer_a1"]
                arms_in = arm_inputs(rec0, a1, rankings[q], bridge[q]["p2b"])
                rec_fx, rec1 = arms_in["rtfx_bridge"][0], arms_in["rt1_bridge"][0]
                cells = {
                    "rr0": (cached[q]["arms"]["reread_0"]["proposal"], rec0, []),
                    "rrfx": (cached[q]["arms"]["retrieve_0_p1"]["proposal"], rec_fx, []),
                    "rr1": (cached[q]["arms"]["reread_1"]["proposal"], rec1, []),
                    "rt0_same": (cached[q]["arms"]["retrieve_0"]["proposal"], rec0, docs(rankings[q]["p2"])),
                    "rt1_same": (cached[q]["arms"]["retrieve_1"]["proposal"], rec1, docs(rankings[q]["p2"])),
                }
                for arm, (rec, extra) in arms_in.items():
                    cells[arm] = (reviews[q]["arms"][arm]["proposal"], rec, extra)
                for cell, (prop, rec, extra) in cells.items():
                    ok = permissive_accepted(prop) if mode == "permissive" else proposal_matched(prop, evidence_for(rec, extra))
                    ans = (prop if ok else rec["answer"]).strip()[:MAX_ANSWER_CHARS]
                    f1.setdefault(cell, {})[q] = float(token_f1(ans, golds))
                    em.setdefault(cell, {})[q] = int(exact_match(ans, golds))
                f1.setdefault("a0", {})[q] = float(token_f1(rec0["answer"], golds))
                f1.setdefault("a1", {})[q] = float(token_f1(a1, golds))
                em.setdefault("a0", {})[q] = int(exact_match(rec0["answer"], golds))
                em.setdefault("a1", {})[q] = int(exact_match(a1, golds))

            def diff(a: str, b: str, qs=ids) -> dict[str, float]:
                return {q: f1[a][q] - f1[b][q] for q in qs}

            vecs = {
                "tr_same_empty_a0": diff("rt0_same", "rr0"),
                "tr_same_p1_a1": diff("rt1_same", "rr1"),
                "tr_bridge_empty_a0": diff("rt0_bridge", "rr0"),
                "tr_bridge_p1_a0": diff("rtfx_bridge", "rrfx"),
                "tr_bridge_p1_a1": diff("rt1_bridge", "rr1"),
                "bridge_minus_same_empty_a0": diff("rt0_bridge", "rt0_same"),
                "bridge_minus_same_p1_a1": diff("rt1_bridge", "rt1_same"),
                "replay_minus_cached_p1_a1": diff("rt1_same_replay", "rt1_same"),
            }
            vecs["interaction_same"] = {q: vecs["tr_same_empty_a0"][q] - vecs["tr_same_p1_a1"][q] for q in ids}
            vecs["interaction_bridge"] = {q: vecs["tr_bridge_empty_a0"][q] - vecs["tr_bridge_p1_a1"][q] for q in ids}
            vecs["bridge_saturation_fixed_a0"] = {q: vecs["tr_bridge_empty_a0"][q] - vecs["tr_bridge_p1_a0"][q] for q in ids}
            vecs["bridge_draft_shift"] = {q: vecs["tr_bridge_p1_a0"][q] - vecs["tr_bridge_p1_a1"][q] for q in ids}
            vecs["interaction_same_minus_bridge"] = {q: vecs["interaction_same"][q] - vecs["interaction_bridge"][q] for q in ids}
            contrasts = paired_effects(vecs, strata)
            by_hop = {}
            for h in ("single", "multi"):
                qs = [q for q in ids if hop[q] == h]
                sub = {k: {q: v[q] for q in qs} for k, v in vecs.items()
                       if k in ("tr_same_empty_a0", "tr_same_p1_a1", "tr_bridge_empty_a0", "tr_bridge_p1_a1",
                                "interaction_same", "interaction_bridge", "bridge_minus_same_p1_a1")}
                by_hop[h] = {"n": len(qs), "contrasts": paired_effects(sub, datasets(preds, qs))}
            trans = {}
            for cell, base in (("rt0_same", "a0"), ("rt0_bridge", "a0"), ("rtfx_bridge", "a0"),
                               ("rt1_same", "a1"), ("rt1_bridge", "a1"), ("rr1", "a1")):
                trans[cell] = {"em_fix": sum(em[base][q] == 0 and em[cell][q] == 1 for q in ids),
                               "em_break": sum(em[base][q] == 1 and em[cell][q] == 0 for q in ids)}
            modes[mode] = {"contrasts": contrasts, "by_hop": by_hop, "transitions": trans}

        def gold_in(rows: list[dict], q: str) -> bool:
            golds = [normalize_answer(g) for g in preds[q]["golden_answers"] if normalize_answer(g)]
            text = " " + " ".join(normalize_answer(p["text"]) for p in rows) + " "
            return any(f" {g} " in text for g in golds)

        n = len(ids)
        overlap = Counter(len({p["pid"] for p in bridge[q]["p2b"]} & {p["pid"] for p in rankings[q]["p2"]}) for q in ids)
        replay_same = sum(reviews[q]["arms"]["rt1_same_replay"]["proposal"] == cached[q]["arms"]["retrieve_1"]["proposal"]
                          for q in ids)
        report["cohorts"][cname] = {
            "n": n,
            "hop_counts": dict(Counter(hop.values())),
            "query_same_as_question": sum(queries[q]["same_as_question"] for q in ids),
            "query_fallback": sum(queries[q]["used_fallback"] for q in ids),
            "p2b_overlap_with_p2": {str(k): v for k, v in sorted(overlap.items())},
            "gold_in_p1_rate": sum(gold_in(rankings[q]["p1"], q) for q in ids) / n,
            "gold_in_p2_rate": sum(gold_in(rankings[q]["p2"], q) for q in ids) / n,
            "gold_in_p2b_rate": sum(gold_in(bridge[q]["p2b"], q) for q in ids) / n,
            "gold_in_p2b_not_p1_rate": sum(gold_in(bridge[q]["p2b"], q) and not gold_in(rankings[q]["p1"], q) for q in ids) / n,
            "gold_in_p2_not_p1_rate": sum(gold_in(rankings[q]["p2"], q) and not gold_in(rankings[q]["p1"], q) for q in ids) / n,
            "replay_identical_rt1_same": replay_same,
            "mean_prompt_tokens": {arm: sum(reviews[q]["arms"][arm]["prompt_tokens"] for q in ids) / n for arm in ARMS},
            "mean_rewrite_tokens": {"prompt": sum(queries[q]["prompt_tokens"] for q in ids) / n,
                                    "generated": sum(queries[q]["generated_tokens"] for q in ids) / n},
            "modes": modes,
        }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027 directory")
    parser.add_argument("output", type=Path)
    parser.add_argument("phase", choices=("prepare", "rewrite", "retrieve", "review", "analyze"))
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.5)
    parser.add_argument("--max-seqs", type=int, default=48)
    parser.add_argument("--max-batched-tokens", type=int, default=8192)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.runs, args.output)
        if args.phase == "rewrite":
            asyncio.run(phase_rewrite(args))
        elif args.phase == "retrieve":
            phase_retrieve(args)
        elif args.phase == "review":
            asyncio.run(phase_review(args))
        elif args.phase == "analyze":
            report = analyze(args.runs, args.output)
            write_json(args.output / "analysis.json", report)
            for cname, c in report["cohorts"].items():
                print(f"\n=== {cname} (n={c['n']}; same-as-Q {c['query_same_as_question']}; replay identical "
                      f"{c['replay_identical_rt1_same']}; gold P2 {100*c['gold_in_p2_rate']:.1f}% vs P2b {100*c['gold_in_p2b_rate']:.1f}%) ===")
                for mode, m in c["modes"].items():
                    ct = m["contrasts"]
                    fmt = lambda k: f"{100*ct[k]['estimate']:+.2f}[{100*ct[k]['ci95'][0]:+.2f},{100*ct[k]['ci95'][1]:+.2f}]"
                    print(f"  [{mode}] same: d0 {fmt('tr_same_empty_a0')} P1 {fmt('tr_same_p1_a1')} int {fmt('interaction_same')}")
                    print(f"  [{mode}] bridge: d0 {fmt('tr_bridge_empty_a0')} P1,a0 {fmt('tr_bridge_p1_a0')} "
                          f"P1 {fmt('tr_bridge_p1_a1')} int {fmt('interaction_bridge')} | B-S@P1 {fmt('bridge_minus_same_p1_a1')}")


if __name__ == "__main__":
    main()
