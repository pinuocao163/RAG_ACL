"""No-retrieval parametric-knowledge review controls (uniform BF16 Qwen3-8B, 32-token short cap).

Addresses two reviewer questions with identical generation budget and no retrieved passages (and no "write UNKNOWN"
abstention instruction, evaluated under permissive non-empty acceptance):
  1. Zero-search runtime stops (Confirmation 558 stops / 2,000 cohort; locked New validation 796 stops / 2,700 cohort):
     - konly_hide: answer the question directly using parametric knowledge (draft hidden)
     - konly_show: review the earlier answer using parametric knowledge (draft shown)
     Completes the 2x2 factorial with short_q_hide (direct RAG) and short_q_show (draft-shown RAG) to separate
     re-answering alone, first retrieval, and draft protection.
  2. Deep-history initially wrong Llama states (1,580 Original states, Qwen3-8B reviewer):
     - konly_show: review the wrong draft using parametric knowledge without history passages or UNKNOWN instruction,
       compared directly against Empty / Unrelated / Real history reread (pre-guard and guarded).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from statistics import fmean

os.environ["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"

from analyze_par_budget_interventions import paired_effects
from analyze_par_revision_controls import datasets
from analyze_par_revision_round2 import pooled_diff_ci, runtime_cohorts
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import HERE, load_records
from rag_env.scoring import exact_match, token_f1
from run_par_cross_run_paired_check import write_jsonl
from run_par_native_study import MAX_ANSWER_CHARS

PREFIX = "I must give my final answer now. <answer>"
INSTR_HIDE = "Answer the question using your own knowledge. Give only a short final answer."
INSTR_SHOW = "Review the earlier answer using your own knowledge. Keep it if correct or replace it if wrong. Give only a short final answer."


def query_all_gpus() -> list[tuple[int, float, float]]:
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


def build_prompt(tok, question: str, draft: str | None) -> str:
    if draft is None:
        user = f"{INSTR_HIDE}\n\nQuestion: {question}"
    else:
        user = f"{INSTR_SHOW}\n\nQuestion: {question}\nEarlier answer (unverified): {draft}"
    messages = [{"role": "user", "content": user}]
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return text + PREFIX


def decode_prompts(model_path: Path, unique_prompts: dict[str, str], cache_path: Path) -> tuple[dict[str, dict], str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cached = load_records(cache_path) if cache_path.exists() else {}
    todo = [pk for pk in sorted(unique_prompts) if pk not in cached]
    if not todo:
        return cached, "cached"

    resolved = str(model_path.resolve())
    tok = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    all_gpus = query_all_gpus()
    model = AutoModelForCausalLM.from_pretrained(resolved, dtype=torch.bfloat16, local_files_only=True)
    model.eval()
    model.generation_config.do_sample = False
    model.generation_config.temperature = None
    model.generation_config.top_p = None
    model.generation_config.top_k = None

    n_layers = len(model.model.layers)

    def _move(obj, dev):
        if torch.is_tensor(obj):
            return obj.to(dev, non_blocking=(dev.type == "cuda"))
        if isinstance(obj, tuple):
            return tuple(_move(x, dev) for x in obj)
        if isinstance(obj, list):
            return [_move(x, dev) for x in obj]
        return obj

    if all_gpus[0][1] >= 17.5:
        g0, f0, _ = all_gpus[0]
        dev0 = torch.device(f"cuda:{g0}")
        model.to(dev0)
        input_dev = dev0
        batch_size = 48
        layout = f"hf_bf16_single_g{g0}"
    elif len(all_gpus) >= 2 and (all_gpus[0][1] + all_gpus[1][1]) >= 16.5:
        (g0, f0, _), (g1, f1, _) = all_gpus[0], all_gpus[1]
        dev0, dev1, dev_cpu = torch.device(f"cuda:{g0}"), torch.device(f"cuda:{g1}"), torch.device("cpu")
        # Keep embed_tokens on CPU (lookup-only, saves 1.24 GiB VRAM); pack layers onto larger GPU (dev0) first
        # leaving ~1.6 GiB headroom on dev0, so dev1 comfortably holds remaining layers + lm_head (1.16 GiB).
        max_on_0 = int((f0 - 1.6) / 0.39)
        split = max(4, min(n_layers - 2, max_on_0))
        if (n_layers - split) * 0.39 + 1.8 > f1:
            # If dev1 is still tight, keep lm_head on CPU as well (fast for short 6-tok generation)
            lm_on_cpu = True
        else:
            lm_on_cpu = False
        for i in range(split):
            model.model.layers[i].to(dev0)
        for i in range(split, n_layers):
            model.model.layers[i].to(dev1)
        if not lm_on_cpu:
            model.model.norm.to(dev1)
            model.lm_head.to(dev1)

        def _make_pre_hook(target_dev):
            def _hook(_mod, args, kwargs):
                new_args = tuple(_move(a, target_dev) for a in args)
                new_kwargs = {k: (v if k == "past_key_values" else _move(v, target_dev)) for k, v in kwargs.items()}
                return new_args, new_kwargs
            return _hook

        for i in range(split):
            model.model.layers[i].register_forward_pre_hook(_make_pre_hook(dev0), with_kwargs=True)
        for i in range(split, n_layers):
            model.model.layers[i].register_forward_pre_hook(_make_pre_hook(dev1), with_kwargs=True)
        if lm_on_cpu:
            model.model.norm.register_forward_pre_hook(_make_pre_hook(dev_cpu), with_kwargs=True)
        else:
            model.lm_head.register_forward_hook(lambda _m, _inp, out: out.to(dev_cpu))
        input_dev = dev_cpu
        batch_size = 32
        layout = f"hf_bf16_2gpu_embedcpu_g{g0}_L0_{split-1}_g{g1}_L{split}_{n_layers-1}{'_lmcpu' if lm_on_cpu else ''}"
    else:
        raise RuntimeError(f"Insufficient GPU memory: {all_gpus}")

    print(f"Decoding {len(todo)} unique short prompts ({layout}, free={[(g, round(f,2)) for g,f,_ in all_gpus]}, bs={batch_size})", flush=True)

    # Sort by prompt length for tight batching
    plens = {pk: len(tok.encode(unique_prompts[pk], add_special_tokens=False)) for pk in todo}
    ordered = sorted(todo, key=lambda pk: plens[pk])
    eos_ids = [tok.eos_token_id]
    nl_ids = tok.encode("\n", add_special_tokens=False)
    if len(nl_ids) == 1:
        eos_ids.append(nl_ids[0])
    eos_set = set(eos_ids)

    t0 = time.monotonic()
    done = 0
    for start in range(0, len(ordered), batch_size):
        chunk = ordered[start:start + batch_size]
        enc = tok([unique_prompts[pk] for pk in chunk], return_tensors="pt", padding=True, add_special_tokens=False)
        in_len = enc["input_ids"].shape[1]
        p_lens = enc["attention_mask"].sum(dim=1).tolist()
        enc = {k: v.to(input_dev) for k, v in enc.items()}
        with torch.inference_mode():
            out_ids = model.generate(
                **enc,
                max_new_tokens=32,
                do_sample=False,
                use_cache=True,
                eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                pad_token_id=tok.pad_token_id,
            )
        gen_batch = out_ids[:, in_len:].cpu().tolist()
        del enc, out_ids
        torch.cuda.empty_cache()
        for pk, raw_ids, plen in zip(chunk, gen_batch, p_lens):
            g_ids = []
            for tid in raw_ids:
                if tid == tok.pad_token_id:
                    continue
                if tid in eos_set:
                    break
                g_ids.append(tid)
            txt = tok.decode(g_ids, skip_special_tokens=True).split("</answer>", 1)[0].strip()[:MAX_ANSWER_CHARS]
            cached[pk] = {
                "qid": pk,
                "proposal": txt,
                "prompt_tokens": int(plen),
                "generated_tokens": len(g_ids),
            }
        done += len(chunk)
        if done % 256 == 0 or done == len(ordered):
            write_jsonl(cache_path, [cached[pk] for pk in sorted(cached)])
            print(f"  [konly] {done}/{len(ordered)} ({time.monotonic() - t0:.1f}s)", flush=True)
    return cached, layout


def analyze(runs: Path, out_dir: Path) -> dict:
    out = {"zero_search_runtime": {}, "deep_history_llama_1580": {}}

    # 1. Zero-search runtime cohorts (Confirmation 2000 & New val 2700)
    for cname, (cp, pr, ids, arm_dir) in runtime_cohorts(runs).items():
        ids = sorted(ids or pr)
        d0 = sorted(q for q in ids if cp[q]["usage"]["retrieval_calls"] == 0)
        d0_set = set(d0)
        init_em = {q: int(exact_match(pr[q]["answer"], pr[q]["golden_answers"])) for q in d0}
        n_wrong = sum(1 - init_em[q] for q in d0)
        n_corr = sum(init_em[q] for q in d0)

        k_hide = load_records(out_dir / f"{cname}_konly_hide.jsonl")
        k_show = load_records(out_dir / f"{cname}_konly_show.jsonl")
        s_hide = load_records(arm_dir / "short_q_hide.jsonl")
        s_show = load_records(arm_dir / "short_q_show.jsonl")

        arms_map = {
            "konly_hide": k_hide,
            "konly_show": k_show,
            "rag_short_hide_noguard": s_hide,
            "rag_short_show_noguard": s_show,
            "rag_short_show_lex": s_show,
        }

        deltas, brk, fix = {}, {}, {}
        for aname, amap in arms_map.items():
            d, b, f = {}, {}, {}
            for q in ids:
                if q in d0_set:
                    row = amap[q]
                    if aname.startswith("konly_"):
                        prop = row["proposal"].strip()[:MAX_ANSWER_CHARS]
                        ans = prop if prop.lower() not in {"", "unknown"} else cp[q]["answer"]
                    elif aname.endswith("_noguard"):
                        ans = row.get("answer_permissive_fallback") or (
                            row["proposal"].strip()[:MAX_ANSWER_CHARS]
                            if row["proposal"].strip().lower() not in {"", "unknown"} else cp[q]["answer"]
                        )
                    else:
                        ans = row["answer"]
                    golds = pr[q]["golden_answers"]
                    d[q] = float(token_f1(ans, golds)) - float(pr[q]["f1"])
                    e1, e0 = int(exact_match(ans, golds)), init_em[q]
                    b[q], f[q] = int(e0 == 1 and e1 == 0), int(e0 == 0 and e1 == 1)
                else:
                    d[q], b[q], f[q] = 0.0, 0, 0
            deltas[aname], brk[aname], fix[aname] = d, b, f

        vecs = dict(deltas)
        vecs["rag_hide_minus_konly_hide"] = {q: deltas["rag_short_hide_noguard"][q] - deltas["konly_hide"][q] for q in ids}
        vecs["rag_show_minus_konly_show_noguard"] = {q: deltas["rag_short_show_noguard"][q] - deltas["konly_show"][q] for q in ids}
        vecs["rag_show_lex_minus_konly_show"] = {q: deltas["rag_short_show_lex"][q] - deltas["konly_show"][q] for q in ids}
        vecs["konly_show_minus_konly_hide"] = {q: deltas["konly_show"][q] - deltas["konly_hide"][q] for q in ids}
        eff = paired_effects(vecs, datasets(pr, ids))

        fb = {}
        for aname in arms_map:
            fx = sum(fix[aname].values())
            bk = sum(brk[aname].values())
            fb[aname] = {
                "fix": fx, "break": bk,
                "brk_per_1k": 1000.0 * bk / len(ids),
                "fix_rate_on_wrong": fx / n_wrong if n_wrong else 0.0,
                "break_rate_on_correct": bk / n_corr if n_corr else 0.0,
            }
        # Conditional on d0 stops only
        d0_eff = paired_effects(
            {"konly_hide_d0": {q: deltas["konly_hide"][q] for q in d0},
             "konly_show_d0": {q: deltas["konly_show"][q] for q in d0}},
            datasets(pr, d0),
        )
        out["zero_search_runtime"][cname] = {
            "n": len(ids), "d0": len(d0), "init_wrong": n_wrong, "init_correct": n_corr,
            "effects": eff,
            "effects_d0": d0_eff,
            "fix_break": fb,
            "tok_per_stop": {
                "konly_hide": fmean(k_hide[q]["generated_tokens"] for q in d0),
                "konly_show": fmean(k_show[q]["generated_tokens"] for q in d0),
            },
            "break_diffs": {
                "konly_hide_minus_konly_show": pooled_diff_ci(brk["konly_hide"], brk["konly_show"], pr, ids),
                "konly_show_minus_rag_show_lex": pooled_diff_ci(brk["konly_show"], brk["rag_short_show_lex"], pr, ids),
            },
        }

    # 2. Deep-history 1,580 initially wrong Llama states (Qwen3-8B reviewer)
    pr_l = load_records(runs.parent / "par_native_controls/Llama-3.1-8B-Instruct/predictions.jsonl")
    cp_l = load_records(runs.parent / "par_native_controls/Llama-3.1-8B-Instruct/checkpoints.jsonl")
    k_hist = load_records(out_dir / "llama_deep1580_konly_show.jsonl")
    ids_h = sorted(k_hist)
    strata_h = datasets(pr_l, ids_h)
    raw_em = non_unk = changed = 0
    raw_f1s, perm_df1 = {}, {}
    for q in ids_h:
        prop = k_hist[q]["proposal"].strip()[:MAX_ANSWER_CHARS]
        golds = pr_l[q]["golden_answers"]
        ok = prop.lower() not in {"", "unknown"}
        ans = prop if ok else cp_l[q]["answer"]
        non_unk += int(ok)
        changed += int(ans.strip().lower() != cp_l[q]["answer"].strip().lower())
        raw_em += int(exact_match(prop, golds))
        raw_f1s[q] = float(token_f1(prop, golds))
        perm_df1[q] = float(token_f1(ans, golds)) - float(pr_l[q]["f1"])
    eff_h = paired_effects({"perm_minus_keep": perm_df1}, strata_h)
    out["deep_history_llama_1580"] = {
        "n": len(ids_h),
        "non_unknown": non_unk,
        "changed_from_draft": changed,
        "raw_em_fixes": raw_em,
        "raw_em_rate": raw_em / len(ids_h),
        "raw_proposal_macro_f1": fmean(fmean(raw_f1s[q] for q in qs) for qs in strata_h.values()),
        "perm_minus_keep": eff_h["perm_minus_keep"],
        "mean_generated_tokens": fmean(k_hist[q]["generated_tokens"] for q in ids_h),
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "eval_runs/par_acl2027")
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--output", type=Path, default=HERE / "eval_runs/par_acl2027/knowledge_only_control")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    configure_offline_environment(args.output)
    args.output.mkdir(parents=True, exist_ok=True)

    if not args.analyze_only:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(str(args.model.resolve()), local_files_only=True)

        unique_prompts: dict[str, str] = {}
        mapping: dict[str, list[tuple[str, str, str]]] = {}

        # 1. Zero-search runtime cohorts
        for cname, (cp, pr, ids, _) in runtime_cohorts(args.runs).items():
            ids = sorted(ids or pr)
            d0 = sorted(q for q in ids if cp[q]["usage"]["retrieval_calls"] == 0)
            for arm_tag, show in (("konly_hide", False), ("konly_show", True)):
                rows_meta = []
                for q in d0:
                    p = build_prompt(tok, pr[q]["question"], cp[q]["answer"] if show else None)
                    pk = hashlib.sha256(p.encode()).hexdigest()
                    unique_prompts[pk] = p
                    rows_meta.append((q, pk, cp[q]["answer"]))
                mapping[f"{cname}_{arm_tag}"] = rows_meta

        # 2. Deep-history 1,580 initially wrong Llama states
        cp_l = load_records(args.runs.parent / "par_native_controls/Llama-3.1-8B-Instruct/checkpoints.jsonl")
        pr_l = load_records(args.runs.parent / "par_native_controls/Llama-3.1-8B-Instruct/predictions.jsonl")
        hist_rows = load_records(args.runs / "unselected_equal_length_history/reviewer_qwen.jsonl")
        rows_meta = []
        for q in sorted(hist_rows):
            p = build_prompt(tok, pr_l[q]["question"], cp_l[q]["answer"])
            pk = hashlib.sha256(p.encode()).hexdigest()
            unique_prompts[pk] = p
            rows_meta.append((q, pk, cp_l[q]["answer"]))
        mapping["llama_deep1580_konly_show"] = rows_meta

        cache_path = args.output / "unique_decodes.jsonl"
        cached, layout = decode_prompts(args.model, unique_prompts, cache_path)
        for tag, meta in mapping.items():
            out_rows = []
            for q, pk, draft in meta:
                dec = cached[pk]
                prop = dec["proposal"]
                ans = prop if prop.strip().lower() not in {"", "unknown"} else draft
                out_rows.append({
                    "qid": q, "prompt_key": pk, "proposal": prop, "answer": ans,
                    "prompt_tokens": dec["prompt_tokens"], "generated_tokens": dec["generated_tokens"],
                })
            write_jsonl(args.output / f"{tag}.jsonl", out_rows)
        write_json(args.output / "session.json", {"layout": layout, "unique_prompts": len(unique_prompts)})

    rep = analyze(args.runs, args.output)
    write_json(args.output / "analysis.json", rep)

    print("\n=== NO-RETRIEVAL KNOWLEDGE-ONLY SELF-REVIEW CONTROL ===")
    for cname, d in rep["zero_search_runtime"].items():
        print(f"\n[{cname}: N={d['n']}, d0={d['d0']}]")
        for aname in ("konly_hide", "konly_show", "rag_short_hide_noguard", "rag_short_show_noguard", "rag_short_show_lex"):
            e = d["effects"][aname]
            fb = d["fix_break"][aname]
            print(f"  {aname:24s} dF1={100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f},{100*e['ci95'][1]:+.2f}] F/B={fb['fix']:3d}/{fb['break']:2d} brk/1k={fb['brk_per_1k']:4.1f} fixW={100*fb['fix_rate_on_wrong']:4.1f}% brkC={100*fb['break_rate_on_correct']:4.1f}%")
        for ck in ("rag_hide_minus_konly_hide", "rag_show_minus_konly_show_noguard", "rag_show_lex_minus_konly_show", "konly_show_minus_konly_hide"):
            e = d["effects"][ck]
            print(f"  contrast {ck:34s}: {100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f},{100*e['ci95'][1]:+.2f}]")
        print("  tok/stop:", {k: round(v, 1) for k, v in d["tok_per_stop"].items()})
    h = rep["deep_history_llama_1580"]
    e = h["perm_minus_keep"]
    print(f"\n[deep_history_llama_1580, n={h['n']}]: non_unk={h['non_unknown']}, changed={h['changed_from_draft']}, raw_EM_fixes={h['raw_em_fixes']} ({100*h['raw_em_rate']:.2f}%), raw_F1={100*h['raw_proposal_macro_f1']:.2f}, perm_dF1={100*e['estimate']:+.2f} [{100*e['ci95'][0]:+.2f},{100*e['ci95'][1]:+.2f}], gen_tok={h['mean_generated_tokens']:.1f}")
    os._exit(0)


if __name__ == "__main__":
    main()
