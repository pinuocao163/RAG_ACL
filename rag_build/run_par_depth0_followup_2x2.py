"""Same-model depth-0 2x2 intervention x follow-up retrieval control (558 Confirmation discovery + 796 New Qwen locked validation).

Tests how intervening to perform one search (P1) before the first answer changes the marginal value of a subsequent
post-answer retrieval using the EXACT SAME unseen follow-up passages (P2 = ranks 4-6 of Q excluding P1):
  - Branch 0 (Allow depth-0 stop): draft a0, history empty -> Reread(empty) vs. Retrieve(empty + P2)
  - Branch 1 (Intercept depth-0 -> 1st search P1): draft a1 from P1 -> Reread(P1) vs. Retrieve(P1 + P2)
Primary estimand: 4-output stratified paired bootstrap interaction
  (Retrieve - Reread)_{allow d=0} - (Retrieve - Reread)_{force P1}
under both consistent permissive acceptance and the lexical guard.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import fcntl
import hashlib
import itertools
import json
import math
import multiprocessing as mp
import os
import subprocess
import tempfile
import time

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
from dataclasses import asdict
from pathlib import Path

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import (
    ANSWER_PREFIX,
    HERE,
    MAX_ANSWER_TOKENS,
    evidence_for,
    initial_budget,
    load_records,
    normalize,
    prompt_for,
    proposal_matched,
)


def permissive_accepted(proposal: str) -> bool:
    return normalize(proposal) not in {"", "unknown"}
from prepare_par_confirmation import fingerprint
from program import INSTRUCTION as SEARCH_R1_INSTRUCTION, STEP_MAX_TOKENS, format_passages
from rag_env import BudgetLimits, Passage, QuestionContext
from rag_env.scoring import exact_match, token_f1
from run_par_action_validation import locked_json
from run_par_native_study import BASE_SEED, MAX_ANSWER_CHARS, collect


def _retrieve_p1_p2_worker(assets_str: str, gpu_index: int, items: list[tuple[str, str, str]], out_path_str: str):
    import torch
    from rag_env.retriever import DenseRetriever

    retriever = DenseRetriever(Path(assets_str), device=f"cuda:{gpu_index}", stream_index=True, score_chunk_rows=250_000)
    out_path = Path(out_path_str)
    tmp_path = out_path.with_name(".rankings_p1_p2.tmp")
    batch_size = 256
    t0 = time.monotonic()
    with tmp_path.open("w", encoding="utf-8") as stream:
        for start in range(0, len(items), batch_size):
            batch = items[start:start + batch_size]
            qs = [qtext for _, _, qtext in batch]
            ranked_batch = retriever.search(qs, 8)
            for (qid, cname, qtext), ranked in zip(batch, ranked_batch):
                p1 = ranked[:3]
                p1_ids = {p.pid for p in p1}
                p2 = [p for p in ranked[3:] if p.pid not in p1_ids][:3]
                if len(p1) != 3 or len(p2) != 3:
                    raise ValueError(f"Expected 3 P1 and 3 P2 passages for {qid}")
                row = {
                    "qid": qid,
                    "cohort": cname,
                    "question": qtext,
                    "p1": [asdict(p) for p in p1],
                    "p2": [asdict(p) for p in p2],
                }
                stream.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(f"Batched E5 P1/P2 retrieval {min(start + batch_size, len(items))}/{len(items)} in {time.monotonic() - t0:.1f}s", flush=True)
    tmp_path.replace(out_path)
    del retriever
    torch.cuda.empty_cache()


def query_gpus_smi() -> list[tuple[int, float, float]]:
    """Return [(gpu_index, free_gib, total_gib)] sorted by free_gib desc without initializing torch.cuda."""
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in raw.strip().splitlines():
        idx_s, free_s, tot_s = [x.strip() for x in line.split(",")]
        rows.append((int(idx_s), float(free_s) / 1024.0, float(tot_s) / 1024.0))
    rows.sort(key=lambda r: r[1], reverse=True)
    return rows


def ensure_rankings(args):
    out_file = args.output / "rankings_p1_p2.jsonl"
    cohorts = load_cohorts(args.runs)
    items = []
    seen = set()
    for cname, cdata in cohorts.items():
        for q, rec in cdata["checkpoints"].items():
            if q in seen:
                raise ValueError(f"Duplicate QID {q} across discovery and validation cohorts!")
            seen.add(q)
            items.append((q, cname, rec["question"]))
    if out_file.exists() and set(load_records(out_file)) == seen:
        print(f"Reusing complete cached P1/P2 rankings ({len(seen)} questions).", flush=True)
        return
    best_idx = query_gpus_smi()[0][0]
    ctx = mp.get_context("spawn")
    proc = ctx.Process(target=_retrieve_p1_p2_worker, args=(str(args.assets), best_idx, items, str(out_file)))
    proc.start()
    proc.join()
    if proc.exitcode != 0:
        raise RuntimeError(f"Batched E5 retrieval subprocess exited with code {proc.exitcode}")


async def with_fast_depth0_services(args, evaluate):
    """Launch zero-shm V0 TP=1 BF16 Qwen3-8B (UniprocExecutor uses zero /dev/shm and zero SemLock)."""
    ensure_rankings(args)
    env_vis = os.environ.get("CUDA_VISIBLE_DEVICES")
    gpus = query_gpus_smi()
    if env_vis and "," not in env_vis:
        chosen_idx = int(env_vis.strip())
        chosen = next(g for g in gpus if g[0] == chosen_idx)
    else:
        chosen = gpus[0]
        os.environ["CUDA_VISIBLE_DEVICES"] = str(chosen[0])
    idx, free_gib, tot_gib = chosen
    if free_gib < 10.5:
        raise RuntimeError(f"GPU {idx} has only {free_gib:.2f} GiB free (need >=10.5 GiB)")
    if free_gib >= 20.5:
        offload_gb = 0
        mem_util = round(min(0.44, (free_gib - 1.8) / tot_gib), 3)
    else:
        usable = free_gib - 1.2
        target_gpu_weights = max(5.5, min(15.3, usable - 3.0))
        offload_gb = max(0, int(math.ceil(15.3 - target_gpu_weights)))
        mem_util = round(min(0.44, usable / tot_gib), 3)

    os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    os.environ["VLLM_USE_V1"] = "0"
    from rag_env.llm import LLMService
    from transformers import AutoTokenizer
    from vllm import AsyncEngineArgs, AsyncLLMEngine

    args._layout = f"v0_tp1_gpu{idx}_ctx2048_off{offload_gb}_u{mem_util}"
    print(f"Launching V0 TP=1 BF16 Qwen3-8B (gpu={idx}, free={free_gib:.2f} GiB, util={mem_util}, offload={offload_gb})", flush=True)
    model = str(args.model.resolve())
    service = object.__new__(LLMService)
    service.tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    service.engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
        model=model,
        dtype="bfloat16",
        max_model_len=2048,
        gpu_memory_utilization=mem_util,
        cpu_offload_gb=offload_gb,
        tensor_parallel_size=1,
        enforce_eager=True,
        max_num_seqs=24 if offload_gb == 0 else 16,
        enable_prefix_caching=(offload_gb == 0),
        seed=BASE_SEED,
        disable_log_stats=True,
    ))
    service._ids = itertools.count()
    service.failures = 0
    try:
        await evaluate(args, service, None)
    finally:
        service.shutdown()


def forced_searchr1_prompt(tokenizer, question: str, passages: list[Passage]) -> str:
    base = tokenizer.apply_chat_template(
        [{"role": "user", "content": SEARCH_R1_INSTRUCTION.format(question=question.strip())}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    return base + f"<search>{question.strip()}</search>\n<information>\n{format_passages(passages)}\n</information>\n"


def load_cohorts(runs: Path) -> dict[str, dict]:
    # 1. Discovery cohort: all 558 observed depth-0 stops in Confirmation Slices 1+2
    d0_proto = json.loads((runs / "depth0_branch_control/protocol.json").read_text(encoding="utf-8"))
    conf_dir = runs / "routing_study/confirmation/Qwen3-8B"
    conf_cp = load_records(conf_dir / "checkpoints.jsonl")
    conf_pr = load_records(conf_dir / "predictions.jsonl")
    conf_ids = list(d0_proto["question_ids"])
    assert all(conf_cp[q]["usage"]["retrieval_calls"] == 0 for q in conf_ids)

    # 2. Locked disjoint validation cohort: all 796 observed depth-0 stops in New Qwen 2,700 (retaining initially correct items)
    val_dir = runs / "action_validation"
    val_cp = load_records(val_dir / "checkpoints.jsonl")
    val_pr = load_records(val_dir / "predictions.jsonl")
    val_ids = sorted(q for q, rec in val_cp.items() if rec["usage"]["retrieval_calls"] == 0)

    return {
        "confirmation_558": {"ids": conf_ids, "checkpoints": {q: conf_cp[q] for q in conf_ids}, "predictions": {q: conf_pr[q] for q in conf_ids}},
        "new_qwen_796": {"ids": val_ids, "checkpoints": {q: val_cp[q] for q in val_ids}, "predictions": {q: val_pr[q] for q in val_ids}},
    }


def prepare_protocol(runs: Path, output: Path) -> dict:
    cohorts = load_cohorts(runs)
    plan = {
        "model": "Qwen/Qwen3-8B",
        "precision": "BF16 (vLLM)",
        "retriever": "intfloat/e5-base-v2 over wiki-18 (21M passages)",
        "p1_definition": "Top-3 passages (ranks 1..3) for original question Q",
        "p2_definition": "Next 3 unseen passages (ranks 4..6 excluding P1 PIDs) for original question Q, shared identically across both branches",
        "review_prompt": "Short Show prompt (32-token cap, greedy temperature 0)",
        "primary_acceptance": "Consistent permissive acceptance (empty/UNKNOWN falls back to branch draft a0 or a1)",
        "secondary_acceptance": "Paper lexical guard against (Q, displayed passages), plus shared-P1 guard check",
        "cohorts": {
            k: {"n": len(v["ids"]), "question_ids": v["ids"]}
            for k, v in cohorts.items()
        },
        "seed": BASE_SEED,
        "conf_checkpoints_sha256": fingerprint(runs / "routing_study/confirmation/Qwen3-8B/checkpoints.jsonl"),
        "val_checkpoints_sha256": fingerprint(runs / "action_validation/checkpoints.jsonl"),
    }
    locked_json(output / "protocol.json", plan)
    return plan


async def run_experiment(args, llm, retrieval):
    out = args.output
    cohorts = load_cohorts(args.runs)

    # Flatten all questions across both cohorts (disjoint QIDs verified!)
    all_records = {}
    for cname, cdata in cohorts.items():
        for q, rec in cdata["checkpoints"].items():
            if q in all_records:
                raise ValueError(f"Duplicate QID {q} across discovery and validation cohorts!")
            all_records[q] = (cname, rec)

    del retrieval
    t0 = time.monotonic()
    rankings = load_records(out / "rankings_p1_p2.jsonl")

    def context(rec):
        ctx = QuestionContext(qid=rec["qid"], question=rec["question"], llm=llm, retrieval=None,
                              limits=BudgetLimits(), base_seed=BASE_SEED)
        ctx.budget = initial_budget(rec)
        return ctx

    # Step 2: Generate Branch-1 first answer a1 after intercepting depth-0 stop and providing P1
    async def generate_a1(item):
        cname, rec = item
        qid = rec["qid"]
        p1_docs = [Passage(**p) for p in rankings[qid]["p1"]]
        p_sr1 = forced_searchr1_prompt(llm.tokenizer, rec["question"], p1_docs)
        ctx = context(rec)
        g1, = await ctx.generate(prompt=p_sr1, max_tokens=STEP_MAX_TOKENS, stop=["</search>", "</answer>"])
        step_text = g1.text
        gen_toks = g1.generated_tokens
        prompt_toks = g1.prompt_tokens
        llm_calls = 1
        forced = False
        if g1.finish_reason == "stop" and "<answer>" in step_text:
            ans1 = step_text.split("<answer>")[-1].strip()[:MAX_ANSWER_CHARS]
        else:
            forced = True
            llm_calls = 2
            suffix = (step_text + "</search>\n") if "<search>" in step_text else step_text
            p_force = p_sr1 + suffix + ANSWER_PREFIX
            g2, = await ctx.generate(prompt=p_force, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
            ans1 = g2.text.strip()[:MAX_ANSWER_CHARS]
            gen_toks += g2.generated_tokens
            prompt_toks += g2.prompt_tokens
        return {
            "cohort": cname,
            "answer_a1": ans1,
            "forced": forced,
            "llm_calls": llm_calls,
            "prompt_tokens": prompt_toks,
            "generated_tokens": gen_toks,
        }

    branch1_drafts = await collect(all_records, out / "branch1_drafts.jsonl", "Branch-1 P1 first answers", args.concurrent, generate_a1)

    # Step 3: Run all 5 review arms (reread_0, retrieve_0 [P2], retrieve_0_p1 [P1], reread_1, retrieve_1 [P1+P2])
    async def run_four_reviews(item):
        cname, rec0 = item
        qid = rec0["qid"]
        p1_docs = [Passage(**p) for p in rankings[qid]["p1"]]
        p2_docs = [Passage(**p) for p in rankings[qid]["p2"]]

        # Construct synthetic frozen checkpoint for Branch 1 (draft = a1, history = P1; strip 'score' to match checkpoint schema)
        rec1 = copy.deepcopy(rec0)
        rec1["answer"] = branch1_drafts[qid]["answer_a1"]
        rec1["passages"] = [{"pid": p["pid"], "title": p["title"], "text": p["text"]} for p in rankings[qid]["p1"]]

        specs = (
            ("reread_0", rec0, []),
            ("retrieve_0", rec0, p2_docs),
            ("retrieve_0_p1", rec0, p1_docs),
            ("reread_1", rec1, []),
            ("retrieve_1", rec1, p2_docs),
        )
        async def decode_one_arm(arm_name, base_rec, extra_docs):
            ev = evidence_for(base_rec, extra_docs)
            prompt = prompt_for(llm.tokenizer, base_rec, ev, show_first=True)
            gen, = await context(rec0).generate(prompt=prompt, max_tokens=MAX_ANSWER_TOKENS, stop=["</answer>"])
            return arm_name, {
                "draft": base_rec["answer"],
                "proposal": gen.text.strip(),
                "prompt_key": hashlib.sha256(prompt.encode()).hexdigest(),
                "prompt_tokens": gen.prompt_tokens,
                "generated_tokens": gen.generated_tokens,
                "finish_reason": gen.finish_reason,
            }

        pairs = await asyncio.gather(*(decode_one_arm(*sp) for sp in specs))
        return {"cohort": cname, "arms": dict(pairs)}

    await collect(all_records, out / "four_arm_reviews.jsonl", "2x2 follow-up review arms", args.concurrent, run_four_reviews)
    write_json(out / "session.json", {
        "layout": args._layout,
        "seconds": time.monotonic() - t0,
        "total_questions": len(all_records),
    })


def analyze(runs: Path, out_dir: Path) -> dict:
    cohorts = load_cohorts(runs)
    rankings = load_records(out_dir / "rankings_p1_p2.jsonl")
    b1_drafts = load_records(out_dir / "branch1_drafts.jsonl")
    reviews = load_records(out_dir / "four_arm_reviews.jsonl")

    report_cohorts = {}
    for cname, cdata in cohorts.items():
        qids = cdata["ids"]
        cps = cdata["checkpoints"]
        preds = cdata["predictions"]
        strata = datasets(preds, qids)

        # Verify P1/P2 disjointness on every question
        for q in qids:
            p1_ids = {p["pid"] for p in rankings[q]["p1"]}
            p2_ids = {p["pid"] for p in rankings[q]["p2"]}
            if len(p1_ids) != 3 or len(p2_ids) != 3 or (p1_ids & p2_ids):
                raise ValueError(f"Invalid P1/P2 disjointness on {q}")

        # First-answer branch metrics (a0 vs a1)
        a0_f1, a1_f1 = {}, {}
        a0_em = a1_em = a1_fx = a1_bk = 0
        for q in qids:
            golds = preds[q]["golden_answers"]
            ans0 = cps[q]["answer"]
            ans1 = b1_drafts[q]["answer_a1"]
            f0 = float(token_f1(ans0, golds))
            f1 = float(token_f1(ans1, golds))
            e0 = int(exact_match(ans0, golds))
            e1 = int(exact_match(ans1, golds))
            a0_f1[q] = f0
            a1_f1[q] = f1
            a0_em += e0
            a1_em += e1
            if e0 == 0 and e1 == 1:
                a1_fx += 1
            elif e0 == 1 and e1 == 0:
                a1_bk += 1

        branch_eff = paired_effects({
            "a0_f1": a0_f1,
            "a1_f1": a1_f1,
            "a1_minus_a0": {q: a1_f1[q] - a0_f1[q] for q in qids},
        }, strata)

        modes_out = {}
        for mode in ("permissive", "lexical", "shared_old_guard"):
            vecs = {
                "rr0_minus_a0": {}, "rt0_minus_a0": {}, "rt0_p1_minus_a0": {},
                "tr_allow_d0": {}, "tr_allow_d0_p1": {}, "p1_minus_p2_at_d0": {},
                "rr1_minus_a1": {}, "rt1_minus_a1": {}, "tr_force_p1": {},
                "interaction_allow_minus_force": {},
                "total_first_vs_second_drop": {},
                "rt1_minus_rt0_final": {},
                "rt1_minus_rt0_p1_final": {},
                "rr1_minus_rt0_p1_final": {},
            }
            trans = {
                k: {"em_fix": 0, "em_break": 0}
                for k in ("rr0_vs_a0", "rt0_vs_a0", "rt0_p1_vs_a0", "rr1_vs_a1", "rt1_vs_a1")
            }
            for q in qids:
                golds = preds[q]["golden_answers"]
                rec0 = cps[q]
                ans0 = rec0["answer"]
                ans1 = b1_drafts[q]["answer_a1"]
                p1_docs = [Passage(**p) for p in rankings[q]["p1"]]
                p2_docs = [Passage(**p) for p in rankings[q]["p2"]]

                rec1 = {
                    **rec0,
                    "answer": ans1,
                    "passages": [{"pid": p["pid"], "title": p["title"], "text": p["text"]} for p in rankings[q]["p1"]],
                }
                ev_rr0 = evidence_for(rec0, [])
                ev_rt0 = evidence_for(rec0, p2_docs)
                ev_rt0_p1 = evidence_for(rec0, p1_docs)
                ev_rr1 = evidence_for(rec1, [])
                ev_rt1 = evidence_for(rec1, p2_docs)

                arms = reviews[q]["arms"]

                def resolve(arm_key: str, draft_str: str, ev_full, ev_old) -> str:
                    prop = arms[arm_key]["proposal"]
                    if mode == "permissive":
                        ok = permissive_accepted(prop)
                    elif mode == "lexical":
                        ok = proposal_matched(prop, ev_full)
                    else:
                        ok = proposal_matched(prop, ev_old)
                    return (prop if ok else draft_str).strip()[:MAX_ANSWER_CHARS]

                ret_rr0 = resolve("reread_0", ans0, ev_rr0, ev_rr0)
                ret_rt0 = resolve("retrieve_0", ans0, ev_rt0, ev_rr0)
                ret_rt0_p1 = resolve("retrieve_0_p1", ans0, ev_rt0_p1, ev_rr0)
                ret_rr1 = resolve("reread_1", ans1, ev_rr1, ev_rr1)
                ret_rt1 = resolve("retrieve_1", ans1, ev_rt1, ev_rr1)

                f_rr0 = float(token_f1(ret_rr0, golds))
                f_rt0 = float(token_f1(ret_rt0, golds))
                f_rt0_p1 = float(token_f1(ret_rt0_p1, golds))
                f_rr1 = float(token_f1(ret_rr1, golds))
                f_rt1 = float(token_f1(ret_rt1, golds))

                vecs["rr0_minus_a0"][q] = f_rr0 - a0_f1[q]
                vecs["rt0_minus_a0"][q] = f_rt0 - a0_f1[q]
                vecs["rt0_p1_minus_a0"][q] = f_rt0_p1 - a0_f1[q]
                vecs["tr_allow_d0"][q] = f_rt0 - f_rr0
                vecs["tr_allow_d0_p1"][q] = f_rt0_p1 - f_rr0
                vecs["p1_minus_p2_at_d0"][q] = f_rt0_p1 - f_rt0

                vecs["rr1_minus_a1"][q] = f_rr1 - a1_f1[q]
                vecs["rt1_minus_a1"][q] = f_rt1 - a1_f1[q]
                vecs["tr_force_p1"][q] = f_rt1 - f_rr1

                vecs["interaction_allow_minus_force"][q] = (f_rt0 - f_rr0) - (f_rt1 - f_rr1)
                vecs["total_first_vs_second_drop"][q] = (f_rt0_p1 - f_rr0) - (f_rt1 - f_rr1)
                vecs["rt1_minus_rt0_final"][q] = f_rt1 - f_rt0
                vecs["rt1_minus_rt0_p1_final"][q] = f_rt1 - f_rt0_p1
                vecs["rr1_minus_rt0_p1_final"][q] = f_rr1 - f_rt0_p1

                e_a0 = int(exact_match(ans0, golds))
                e_a1 = int(exact_match(ans1, golds))
                for tkey, e_base, cand_str in (
                    ("rr0_vs_a0", e_a0, ret_rr0),
                    ("rt0_vs_a0", e_a0, ret_rt0),
                    ("rt0_p1_vs_a0", e_a0, ret_rt0_p1),
                    ("rr1_vs_a1", e_a1, ret_rr1),
                    ("rt1_vs_a1", e_a1, ret_rt1),
                ):
                    ec = int(exact_match(cand_str, golds))
                    if e_base == 0 and ec == 1:
                        trans[tkey]["em_fix"] += 1
                    elif e_base == 1 and ec == 0:
                        trans[tkey]["em_break"] += 1

            modes_out[mode] = {
                "contrasts": paired_effects(vecs, strata),
                "transitions": trans,
            }

        report_cohorts[cname] = {
            "n": len(qids),
            "first_answers": {
                "a0_macro_f1": branch_eff["a0_f1"],
                "a1_macro_f1": branch_eff["a1_f1"],
                "a1_minus_a0_f1": branch_eff["a1_minus_a0"],
                "a0_em_correct": a0_em,
                "a1_em_correct": a1_em,
                "a1_vs_a0_fix": a1_fx,
                "a1_vs_a0_break": a1_bk,
            },
            "modes": modes_out,
        }

    return {"cohorts": report_cohorts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027 directory")
    parser.add_argument("output", type=Path, help="Output directory for depth0_followup_2x2")
    parser.add_argument("--assets", type=Path, default=HERE / "assets")
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--concurrent", type=int, default=32)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare_protocol(args.runs, args.output)
        if not args.analyze_only:
            with tempfile.TemporaryDirectory(dir=args.output, prefix=".runtime-") as scratch:
                configure_offline_environment(Path(scratch))
                asyncio.run(with_fast_depth0_services(args, run_experiment))
        report = analyze(args.runs, args.output)
        write_json(args.output / "analysis.json", report)
        for cname, cv in report["cohorts"].items():
            fa = cv["first_answers"]
            print(f"\n=== {cname} (n={cv['n']}) ===", flush=True)
            print(f"  First answer F1: a0={100*fa['a0_macro_f1']['estimate']:.2f}%, a1={100*fa['a1_macro_f1']['estimate']:.2f}% "
                  f"(a1-a0={100*fa['a1_minus_a0_f1']['estimate']:+.2f}, F/B={fa['a1_vs_a0_fix']}/{fa['a1_vs_a0_break']})", flush=True)
            for mname in ("permissive", "lexical"):
                ct = cv["modes"][mname]["contrasts"]
                tr = cv["modes"][mname]["transitions"]
                d0 = ct["tr_allow_d0"]
                d1 = ct["tr_force_p1"]
                di = ct["interaction_allow_minus_force"]
                print(f"  [{mname:10s}] (T-R)_d0={100*d0['estimate']:+.2f}[{100*d0['ci95'][0]:+.2f},{100*d0['ci95'][1]:+.2f}] (rt0 F/B={tr['rt0_vs_a0']['em_fix']}/{tr['rt0_vs_a0']['em_break']}) | "
                      f"(T-R)_P1={100*d1['estimate']:+.2f}[{100*d1['ci95'][0]:+.2f},{100*d1['ci95'][1]:+.2f}] (rt1 F/B={tr['rt1_vs_a1']['em_fix']}/{tr['rt1_vs_a1']['em_break']}) | "
                      f"Interaction={100*di['estimate']:+.2f}[{100*di['ci95'][0]:+.2f},{100*di['ci95'][1]:+.2f}]", flush=True)


if __name__ == "__main__":
    main()
