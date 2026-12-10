"""Blinded dual-family LLM evidence-support verification on PPO guard changes (n=9) and New Qwen 10%-routed EM changes (12 fixes, 1 break).

Runs two independent model families in BF16 greedy decoding (Qwen/Qwen2.5-14B-Instruct and meta-llama/Llama-3.1-8B-Instruct)
strictly blinded to reference answers, draft answers, and fix/break status.
Reported transparently as blinded dual-family LLM verification paired with deterministic passage-span checks (never human annotation).
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import json
import itertools
import math
import os
import re
import subprocess
import tempfile
import time

os.environ["VLLM_USE_V1"] = "0"
os.environ["NCCL_SHM_DISABLE"] = "1"
from collections import Counter
from pathlib import Path

from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import HERE, BudgetLimits, Passage, evidence_for, load_records
from par_human_audit import read_csv
from prepare_par_confirmation import fingerprint
from rag_env import QuestionContext
from rag_env.scoring import exact_match
from run_par_action_validation import locked_json
from run_par_native_study import BASE_SEED, collect

VALID_LABELS = ("supports", "partial", "mention_only", "contradicts", "insufficient")

BLINDED_RUBRIC = """You are performing a strict, blinded evidence-support audit for factual question answering.
Given ONLY a Question, a Proposed Answer, and Displayed Passages, determine whether the Displayed Passages substantively establish that the Proposed Answer satisfies the exact entity, relation, and all multi-hop qualifiers asked by the Question.
Do NOT use outside world knowledge; judge ONLY what the Displayed Passages establish.

Choose EXACTLY ONE label from:
- supports: The displayed passages explicitly establish every required hop, entity, and relation needed to conclude the Proposed Answer answers the Question.
- partial: The displayed passages support one hop or part of the claim, but omit a required bridge hop or qualifier.
- mention_only: The Proposed Answer appears in the displayed passages (e.g., homonym, wrong entity, or tangential mention), without establishing the relation asked by the Question.
- contradicts: The displayed passages directly contradict the Proposed Answer for the Question.
- insufficient: The displayed passages do not contain relevant evidence about the Proposed Answer.

Respond in EXACTLY three lines:
LABEL: <supports|partial|mention_only|contradicts|insufficient>
PASSAGE_IDS: <comma-separated integer pids or NONE>
RATIONALE: <concise 1-2 sentence explanation citing specific passage facts>"""


def format_blinded_prompt(tokenizer, question: str, proposal: str, passages: list[dict]) -> str:
    doc_lines = []
    for p in passages:
        doc_lines.append(f"[PID {p['pid']}] {p.get('title', '').strip()}: {p.get('text', '').strip()}")
    docs_block = "\n".join(doc_lines) if doc_lines else "(No passages displayed)"
    user_msg = (
        f"{BLINDED_RUBRIC}\n\n"
        f"Question: {question.strip()}\n"
        f"Proposed Answer: {proposal.strip()}\n"
        f"Displayed Passages:\n{docs_block}\n"
    )
    return tokenizer.apply_chat_template(
        [{"role": "user", "content": user_msg}],
        tokenize=False,
        add_generation_prompt=True,
    )


def parse_judgment(raw_text: str, valid_pids: set[int]) -> dict:
    label = None
    m_lbl = re.search(r"LABEL\s*:\s*([a-z_]+)", raw_text, flags=re.I)
    if m_lbl and m_lbl.group(1).lower() in VALID_LABELS:
        label = m_lbl.group(1).lower()
    else:
        low = raw_text.lower()
        for cand in VALID_LABELS:
            if re.search(rf"\b{cand}\b", low):
                label = cand
                break
    if label is None:
        label = "insufficient"

    pids = []
    m_pid = re.search(r"PASSAGE_IDS\s*:\s*([^\n]+)", raw_text, flags=re.I)
    pid_src = m_pid.group(1) if m_pid else raw_text
    for tok in re.findall(r"\d+", pid_src):
        val = int(tok)
        if val in valid_pids and val not in pids:
            pids.append(val)

    m_rat = re.search(r"RATIONALE\s*:\s*(.+)", raw_text, flags=re.I | re.S)
    rationale = m_rat.group(1).strip().replace("\n", " ") if m_rat else raw_text.strip().replace("\n", " ")
    return {
        "label": label,
        "cited_pids": pids,
        "rationale": rationale[:420],
        "raw": raw_text.strip(),
    }


def build_blinded_items(runs: Path) -> dict[str, dict]:
    items = {}

    # Packet 1: All 9 PPO expanded-guard changed cases from the blinded Phase-1 CSV (live workspace or extracted supplement root)
    rel_csv = "audit_forms/ppo_guard_expansion/phase_1_evidence/annotator_a.csv"
    csv_path = (runs / rel_csv) if (runs / rel_csv).is_file() else (runs.parent.parent / rel_csv)
    for row in read_csv(csv_path):
        aid = row["audit_id"]
        passages = json.loads(row["review_passages_json"])
        items[f"ppo_{aid}"] = {
            "packet": "ppo_guard_9",
            "case_id": aid,
            "question": row["question"],
            "proposal": row["proposal"],
            "passages": [{"pid": int(p["pid"]), "title": p.get("title", ""), "text": p.get("text", "")} for p in passages],
        }

    # Packet 2: All 13 changed-EM items (12 fixes + 1 break) in New Qwen 10% lexical-priority Retrieve routing
    av_dir = runs / "action_validation"
    cp = load_records(av_dir / "checkpoints.jsonl")
    pr = load_records(av_dir / "predictions.jsonl")
    rt = load_records(av_dir / "retrieve.jsonl")
    alloc = json.loads((av_dir / "allocations.json").read_text(encoding="utf-8"))
    for qid in sorted(alloc["lexical"]):
        golds = pr[qid]["golden_answers"]
        e0 = int(exact_match(pr[qid]["answer"], golds))
        e1 = int(exact_match(rt[qid]["answer"], golds))
        if e0 == e1:
            continue
        ev = evidence_for(cp[qid], [Passage(**p) for p in rt[qid]["passages"]])
        plist = [{"pid": int(p.pid), "title": p.title, "text": p.text} for p in ev.passages.values()]
        items[f"newqwen_{qid}"] = {
            "packet": "new_qwen_13",
            "case_id": qid,
            "question": pr[qid]["question"],
            "proposal": rt[qid]["answer"],
            "passages": plist,
        }

    return items


def cohen_kappa(labels_a: list[str], labels_b: list[str], categories: tuple[str, ...]) -> float:
    assert len(labels_a) == len(labels_b) and labels_a
    n = len(labels_a)
    po = sum(a == b for a, b in zip(labels_a, labels_b)) / n
    pe = sum((labels_a.count(c) / n) * (labels_b.count(c) / n) for c in categories)
    if abs(1.0 - pe) < 1e-12:
        return 1.0
    return (po - pe) / (1.0 - pe)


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


async def run_one_judge_hf(args, judge_key: str, items: dict[str, dict], *, is_14b: bool):
    """Run 100% GPU BF16 greedy decoding via pipeline layer split across available GPUs (zero /dev/shm, zero pin_memory, zero CPU layers)."""
    import gc
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out_path = args.output / f"judgments_{judge_key}.jsonl"
    done = load_records(out_path) if out_path.exists() else {}
    pending_list = sorted((k, v) for k, v in items.items() if k not in done)
    if not pending_list:
        return

    gpus = query_gpus_smi()
    by_idx = {idx: free for idx, free, _ in gpus}
    free0 = by_idx.get(0, 0.0)
    free1 = by_idx.get(1, 0.0)

    model_dir = str(args.model.resolve())
    print(f"Loading 2-GPU pipeline BF16 judge {judge_key} from {model_dir} (GPU0 free={free0:.2f} GiB, GPU1 free={free1:.2f} GiB)", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.bfloat16, local_files_only=True).eval()

    n_layers = len(model.model.layers)
    per_layer_gib = (25.6 / n_layers) if is_14b else (13.6 / n_layers)
    head_gib = 1.6 if is_14b else 1.1

    # Allocate layers across cuda:0 and cuda:1 leaving >=2.0 GiB safety margin on GPU 0 and >=1.5 GiB on GPU 1
    cap0 = max(0.0, free0 - 2.2 - head_gib * 0.5)
    cap1 = max(0.0, free1 - 1.6 - head_gib * 0.5)
    n_gpu0 = min(n_layers, max(0, int(cap0 // per_layer_gib)))
    n_gpu1 = min(n_layers - n_gpu0, max(0, int(cap1 // per_layer_gib)))
    if n_gpu0 + n_gpu1 < n_layers:
        raise RuntimeError(f"Insufficient combined VRAM for {judge_key}: placed {n_gpu0}+{n_gpu1}/{n_layers} layers (free0={free0:.2f}, free1={free1:.2f})")

    dev0 = torch.device("cuda:0" if n_gpu0 > 0 else "cuda:1")
    dev_end = torch.device("cuda:1" if n_gpu1 > 0 else "cuda:0")
    print(f"Pipeline placement for {judge_key}: {n_gpu0} layers on cuda:0, {n_gpu1} layers on cuda:1", flush=True)

    model.model.embed_tokens.to(dev0)
    model.model.rotary_emb.to(dev0)
    for i, layer in enumerate(model.model.layers):
        tgt = torch.device("cuda:0") if i < n_gpu0 else torch.device("cuda:1")
        layer.to(tgt)

        def make_pre(target_dev):
            def pre_hook(_mod, h_args, h_kwargs):
                def mv(x):
                    if isinstance(x, torch.Tensor) and x.device != target_dev:
                        return x.to(target_dev)
                    if isinstance(x, tuple):
                        return tuple(mv(v) for v in x)
                    return x
                return tuple(mv(a) for a in h_args), {k: mv(v) for k, v in h_kwargs.items()}
            return pre_hook

        layer.register_forward_pre_hook(make_pre(tgt), with_kwargs=True)

    model.model.norm.to(dev_end)
    model.model.norm.register_forward_pre_hook(lambda _m, a: (a[0].to(dev_end),))
    model.lm_head.to(dev_end)
    if dev_end != dev0:
        model.lm_head.register_forward_hook(lambda _m, _inp, out: out.to(dev0))

    t0 = time.monotonic()
    with out_path.open("a", encoding="utf-8") as stream:
        for item_i, (qid_key, item) in enumerate(pending_list, 1):
            prompt = format_blinded_prompt(tokenizer, item["question"], item["proposal"], item["passages"])
            enc = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
            in_ids = enc["input_ids"].to(dev0)
            att_mask = enc["attention_mask"].to(dev0)
            prompt_len = int(in_ids.shape[1])
            with torch.inference_mode():
                out_ids = model.generate(
                    input_ids=in_ids,
                    attention_mask=att_mask,
                    max_new_tokens=128,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                    use_cache=True,
                )
            gen_ids = out_ids[0, prompt_len:]
            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True)
            valid_pids = {int(p["pid"]) for p in item["passages"]}
            parsed = parse_judgment(gen_text, valid_pids)
            rec = {
                "qid": qid_key,
                "packet": item["packet"],
                "case_id": item["case_id"],
                **parsed,
                "prompt_tokens": prompt_len,
                "generated_tokens": int(gen_ids.shape[0]),
            }
            stream.write(json.dumps(rec, ensure_ascii=False) + "\n")
            stream.flush()
            print(f"  [{judge_key}] {item_i}/{len(pending_list)} ({qid_key} -> {parsed['label']}) in {time.monotonic() - t0:.1f}s", flush=True)

    del model
    gc.collect()
    torch.cuda.empty_cache()


def analyze(runs: Path, out_dir: Path) -> dict:
    items = build_blinded_items(runs)
    ja = load_records(out_dir / "judgments_qwen25_14b.jsonl")
    jb = load_records(out_dir / "judgments_llama31_8b.jsonl")
    det_ppo = json.loads((runs / "guard_case_inspection/analysis.json").read_text(encoding="utf-8"))["cases"]

    # 1. PPO 9 expanded-guard cases
    ppo_keys = sorted(k for k, v in items.items() if v["packet"] == "ppo_guard_9")
    ppo_cases = {}
    la_5, lb_5, ld_5 = [], [], []
    la_2, lb_2, ld_2 = [], [], []
    for k in ppo_keys:
        cid = items[k]["case_id"]
        drow = det_ppo[cid]
        ra, rb = ja[k], jb[k]
        la_5.append(ra["label"])
        lb_5.append(rb["label"])
        ld_5.append(drow["evidence_label"])
        ba = "supports" if ra["label"] == "supports" else "non_supports"
        bb = "supports" if rb["label"] == "supports" else "non_supports"
        bd = "supports" if drow["evidence_label"] == "supports" else "non_supports"
        la_2.append(ba)
        lb_2.append(bb)
        ld_2.append(bd)
        ppo_cases[cid] = {
            "qid": drow["qid"],
            "question": drow["question"],
            "old_return": drow["old_return"],
            "new_return": drow["new_return"],
            "old_em": drow["old_em"],
            "new_em": drow["new_em"],
            "deterministic_span_label": drow["evidence_label"],
            "qwen25_14b_label": ra["label"],
            "qwen25_14b_pids": ra["cited_pids"],
            "qwen25_14b_rationale": ra["rationale"],
            "llama31_8b_label": rb["label"],
            "llama31_8b_pids": rb["cited_pids"],
            "llama31_8b_rationale": rb["rationale"],
            "binary_consensus_supports": (ba == "supports" and bb == "supports"),
        }

    # 2. New Qwen 13 EM-changed cases in 10% lexical routing (12 fixes + 1 break)
    av_dir = runs / "action_validation"
    cp = load_records(av_dir / "checkpoints.jsonl")
    pr = load_records(av_dir / "predictions.jsonl")
    rt = load_records(av_dir / "retrieve.jsonl")
    nq_keys = sorted(k for k, v in items.items() if v["packet"] == "new_qwen_13")
    nq_cases = {}
    fix_a_sup = fix_b_sup = fix_both_sup = fix_either_sup = 0
    n_fixes = n_breaks = 0
    for k in nq_keys:
        qid = items[k]["case_id"]
        golds = pr[qid]["golden_answers"]
        e0 = int(exact_match(pr[qid]["answer"], golds))
        e1 = int(exact_match(rt[qid]["answer"], golds))
        transition = "em_fix" if (e0 == 0 and e1 == 1) else "em_break"
        ra, rb = ja[k], jb[k]
        if transition == "em_fix":
            n_fixes += 1
            sa = (ra["label"] == "supports")
            sb = (rb["label"] == "supports")
            fix_a_sup += int(sa)
            fix_b_sup += int(sb)
            fix_both_sup += int(sa and sb)
            fix_either_sup += int(sa or sb)
        else:
            n_breaks += 1
        nq_cases[qid] = {
            "dataset": pr[qid]["dataset"],
            "search_depth_d": cp[qid]["usage"]["retrieval_calls"],
            "transition": transition,
            "question": pr[qid]["question"],
            "draft_answer": pr[qid]["answer"],
            "returned_answer": rt[qid]["answer"],
            "golden_answers": golds,
            "qwen25_14b_label": ra["label"],
            "qwen25_14b_pids": ra["cited_pids"],
            "qwen25_14b_rationale": ra["rationale"],
            "llama31_8b_label": rb["label"],
            "llama31_8b_pids": rb["cited_pids"],
            "llama31_8b_rationale": rb["rationale"],
        }

    return {
        "methodology": (
            "Blinded dual-family LLM verification (Qwen/Qwen2.5-14B-Instruct and meta-llama/Llama-3.1-8B-Instruct, "
            "BF16 greedy temperature 0, strictly blinded to reference answers, drafts, and arm labels) "
            "paired with deterministic verbatim passage-span checks."
        ),
        "ppo_guard_9": {
            "n": len(ppo_keys),
            "counts_qwen25_14b": dict(sorted(Counter(la_5).items())),
            "counts_llama31_8b": dict(sorted(Counter(lb_5).items())),
            "counts_deterministic_span": dict(sorted(Counter(ld_5).items())),
            "exact_5way_agreement_judges": sum(a == b for a, b in zip(la_5, lb_5)) / len(ppo_keys),
            "cohen_kappa_5way_judges": cohen_kappa(la_5, lb_5, VALID_LABELS),
            "binary_supports_agreement_judges": sum(a == b for a, b in zip(la_2, lb_2)) / len(ppo_keys),
            "cohen_kappa_binary_judges": cohen_kappa(la_2, lb_2, ("supports", "non_supports")),
            "binary_agreement_qwen14b_vs_span": sum(a == d for a, d in zip(la_2, ld_2)) / len(ppo_keys),
            "binary_agreement_llama8b_vs_span": sum(b == d for b, d in zip(lb_2, ld_2)) / len(ppo_keys),
            "consensus_supports_count": sum(1 for c in ppo_cases.values() if c["binary_consensus_supports"]),
            "cases": ppo_cases,
        },
        "new_qwen_10pct_em_changes": {
            "n_total_changed_em": len(nq_keys),
            "n_em_fixes": n_fixes,
            "n_em_breaks": n_breaks,
            "fixes_supported_qwen25_14b": fix_a_sup,
            "fixes_supported_llama31_8b": fix_b_sup,
            "fixes_supported_both_consensus": fix_both_sup,
            "fixes_supported_either": fix_either_sup,
            "cases": nq_cases,
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, help="eval_runs/par_acl2027 directory")
    parser.add_argument("output", type=Path, help="Output directory for dual_model_guard_audit")
    parser.add_argument("--qwen-judge", type=Path, default=HERE / "assets/models/Qwen2.5-14B-Instruct")
    parser.add_argument("--llama-judge", type=Path, default=HERE / "assets/models/Llama-3.1-8B-Instruct")
    parser.add_argument("--concurrent", type=int, default=16)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    with (args.output / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        items = build_blinded_items(args.runs)
        plan = {
            "judges": [
                {"key": "qwen25_14b", "model": "Qwen/Qwen2.5-14B-Instruct", "precision": "BF16 (vLLM)", "temperature": 0},
                {"key": "llama31_8b", "model": "meta-llama/Llama-3.1-8B-Instruct", "precision": "BF16 (vLLM)", "temperature": 0},
            ],
            "blinded_inputs_only": ["question", "proposal", "displayed_passages"],
            "withheld_during_judging": ["golden_answers", "draft_answer", "arm_identity", "em_fix_or_break"],
            "n_ppo_guard_cases": sum(1 for v in items.values() if v["packet"] == "ppo_guard_9"),
            "n_new_qwen_em_changed_cases": sum(1 for v in items.values() if v["packet"] == "new_qwen_13"),
            "ppo_phase1_csv_sha256": fingerprint(args.runs / "audit_forms/ppo_guard_expansion/phase_1_evidence/annotator_a.csv"),
            "new_qwen_retrieve_sha256": fingerprint(args.runs / "action_validation/retrieve.jsonl"),
        }
        locked_json(args.output / "protocol.json", plan)

        if not args.analyze_only:
            t0 = time.monotonic()
            for jkey, mpath in (("qwen25_14b", args.qwen_judge), ("llama31_8b", args.llama_judge)):
                out_file = args.output / f"judgments_{jkey}.jsonl"
                if out_file.exists() and len(load_records(out_file)) == len(items):
                    continue
                args.model = mpath
                with tempfile.TemporaryDirectory(dir=args.output, prefix=f".runtime-{jkey}-") as scratch:
                    configure_offline_environment(Path(scratch))
                    asyncio.run(run_one_judge_hf(args, jkey, items, is_14b=(jkey == "qwen25_14b")))
            write_json(args.output / "session.json", {"seconds": time.monotonic() - t0, "items": len(items)})

        report = analyze(args.runs, args.output)
        write_json(args.output / "analysis.json", report)
        p9 = report["ppo_guard_9"]
        nq = report["new_qwen_10pct_em_changes"]
        print(f"PPO 9 cases: Qwen14B={p9['counts_qwen25_14b']}, Llama8B={p9['counts_llama31_8b']}, "
              f"5-way agree={100*p9['exact_5way_agreement_judges']:.1f}% (kappa={p9['cohen_kappa_5way_judges']:.2f}), "
              f"binary supports agree={100*p9['binary_supports_agreement_judges']:.1f}% (kappa={p9['cohen_kappa_binary_judges']:.2f})", flush=True)
        print(f"New Qwen 10% EM changes ({nq['n_em_fixes']} fixes, {nq['n_em_breaks']} break): "
              f"fixes supported Qwen14B={nq['fixes_supported_qwen25_14b']}/{nq['n_em_fixes']}, "
              f"Llama8B={nq['fixes_supported_llama31_8b']}/{nq['n_em_fixes']}, "
              f"both={nq['fixes_supported_both_consensus']}/{nq['n_em_fixes']}, "
              f"either={nq['fixes_supported_either']}/{nq['n_em_fixes']}", flush=True)


if __name__ == "__main__":
    main()
