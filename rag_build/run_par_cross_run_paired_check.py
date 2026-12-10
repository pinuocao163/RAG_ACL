"""Cross-run paired replication of Table 3 (10% Keep/Reread/Retrieve) and Table 7(a) (Fixed-seat A vs B) across R=3 independent E2E runs (N=500)."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path
from statistics import fmean, stdev

from analyze_par_budget_interventions import paired_effects, score_answers
from analyze_par_matched_budgets import LEXICAL_TIE_SEED, apportion
from analyze_par_revision_controls import datasets
from analyze_par_routing import write_json
from evaluate import configure_offline_environment
from par_budget_study import (
    HERE,
    MAX_ANSWER_TOKENS,
    evidence_for,
    load_records,
    prompt_for,
    proposal_matched,
)
from rag_env import Passage
from run_par_action_validation import allocations, input_groups
from run_par_native_study import MAX_ANSWER_CHARS

RUN_IDS = ("run0", "run1", "run2")


def query_gpus_smi() -> list[tuple[int, float, float]]:
    raw = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=index,memory.free,memory.total", "--format=csv,noheader,nounits"],
        text=True,
    )
    rows = []
    for line in raw.strip().splitlines():
        idx_s, free_s, tot_s = [x.strip() for x in line.split(",")]
        rows.append((int(idx_s), float(free_s) / 1024.0, float(tot_s) / 1024.0))
    return rows


class HFBatchEngine:
    """Zero-/dev/shm, zero-pin_memory, zero-accelerate BF16 2-GPU pipeline batched greedy decoder."""

    def __init__(self, model_path: Path, headroom_gib: float = 3.0):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        gpus = query_gpus_smi()
        avail = [(idx, max(0.0, free_gib - headroom_gib)) for idx, free_gib, _ in gpus]
        avail = [(idx, cap) for idx, cap in avail if cap >= 3.0]
        total_alloc = sum(cap for _, cap in avail)
        if total_alloc < 16.0:
            raise RuntimeError(f"Need >=16.0 GiB aggregate free VRAM for BF16 Qwen3-8B, got {total_alloc:.2f} GiB ({gpus})")
        resolved = str(model_path.resolve())
        self.tokenizer = AutoTokenizer.from_pretrained(resolved, local_files_only=True)
        self.tokenizer.padding_side = "left"
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        self.model = AutoModelForCausalLM.from_pretrained(
            resolved,
            dtype=torch.bfloat16,
            local_files_only=True,
        )
        self.model.eval()
        self.model.generation_config.do_sample = False
        self.model.generation_config.temperature = None
        self.model.generation_config.top_p = None
        self.model.generation_config.top_k = None

        n_layers = len(self.model.model.layers)
        best_idx, best_cap = max(avail, key=lambda x: x[1])
        if best_cap >= 19.5 or len(avail) == 1:
            dev0 = torch.device(f"cuda:{best_idx}")
            self.model.to(dev0)
            self._input_device = dev0
            self.layout = f"hf_bf16_single_cuda{best_idx}"
        else:
            (g0, c0), (g1, c1) = avail[0], avail[1]
            dev0, dev1 = torch.device(f"cuda:{g0}"), torch.device(f"cuda:{g1}")
            split = max(4, min(n_layers - 4, int(round(n_layers * (c0 / (c0 + c1))))))
            self.model.model.embed_tokens.to(dev0)
            self.model.model.rotary_emb.to(dev0)
            for i in range(split):
                self.model.model.layers[i].to(dev0)
            for i in range(split, n_layers):
                self.model.model.layers[i].to(dev1)
            self.model.model.norm.to(dev1)
            self.model.lm_head.to(dev1)

            def _move(obj, dev):
                if torch.is_tensor(obj):
                    return obj.to(dev, non_blocking=True)
                if isinstance(obj, tuple):
                    return tuple(_move(x, dev) for x in obj)
                if isinstance(obj, list):
                    return [_move(x, dev) for x in obj]
                return obj

            def _to_dev1_pre_hook(_mod, args, kwargs):
                new_args = tuple(_move(a, dev1) for a in args)
                new_kwargs = {k: (v if k == "past_key_values" else _move(v, dev1)) for k, v in kwargs.items()}
                return new_args, new_kwargs

            for i in range(split, n_layers):
                self.model.model.layers[i].register_forward_pre_hook(_to_dev1_pre_hook, with_kwargs=True)

            self.model.lm_head.register_forward_hook(lambda _m, _inp, out: out.to(dev0, non_blocking=True))
            self._input_device = dev0
            self.layout = f"hf_bf16_split_g{g0}_L0_{split-1}_g{g1}_L{split}_{n_layers-1}"
        print(f"Loaded BF16 Qwen3-8B ({self.layout}; aggregate={total_alloc:.1f} GiB)", flush=True)

    def generate_batch(
        self,
        prompts: list[str],
        max_new_tokens: int,
        batch_size: int = 16,
        stop_strings: list[str] | None = None,
        label: str = "HF decode",
        max_batch_tokens: int = 8192,
    ) -> list[dict]:
        import torch

        n = len(prompts)
        tok_lens = [len(self.tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
        order = sorted(range(n), key=lambda i: tok_lens[i])
        # Build token-budgeted dynamic batches (never OOMs on long multi-turn histories!)
        batches: list[list[int]] = []
        cur: list[int] = []
        for idx in order:
            eff_len = tok_lens[idx] + min(max_new_tokens, 512)
            cand_max = max([tok_lens[i] + min(max_new_tokens, 512) for i in cur] + [eff_len])
            if cur and (len(cur) >= batch_size or cand_max * (len(cur) + 1) > max_batch_tokens):
                batches.append(cur)
                cur = [idx]
            else:
                cur.append(idx)
        if cur:
            batches.append(cur)

        eos_ids = [self.tokenizer.eos_token_id]
        if stop_strings and "\n" in stop_strings:
            nl_ids = self.tokenizer.encode("\n", add_special_tokens=False)
            if len(nl_ids) == 1:
                eos_ids.append(nl_ids[0])
        eos_set = set(eos_ids)
        pad_id = self.tokenizer.pad_token_id

        results: list[dict | None] = [None] * n
        t0 = time.monotonic()
        done = 0
        for idxs in batches:
            batch_prompts = [prompts[i] for i in idxs]
            enc = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            in_len = enc["input_ids"].shape[1]
            prompt_lens = enc["attention_mask"].sum(dim=1).tolist()
            enc = {k: v.to(self._input_device) for k, v in enc.items()}
            with torch.inference_mode():
                out_ids = self.model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    use_cache=True,
                    eos_token_id=eos_ids if len(eos_ids) > 1 else eos_ids[0],
                    pad_token_id=pad_id,
                )
            gen_only = out_ids[:, in_len:].cpu().tolist()
            del enc, out_ids
            torch.cuda.empty_cache()
            for j, orig_i in enumerate(idxs):
                toks = gen_only[j]
                clean_toks = []
                hit_eos = False
                for tid in toks:
                    if tid in eos_set or tid == pad_id:
                        hit_eos = True
                        break
                    clean_toks.append(tid)
                text = self.tokenizer.decode(clean_toks, skip_special_tokens=True)
                stopped = hit_eos
                if stop_strings:
                    for s in stop_strings:
                        if s in text:
                            text = text.split(s, 1)[0]
                            stopped = True
                            break
                results[orig_i] = {
                    "text": text,
                    "token_ids": clean_toks,
                    "prompt_tokens": int(prompt_lens[j]),
                    "generated_tokens": len(clean_toks),
                    "finish_reason": "stop" if stopped else "length",
                }
            done += len(idxs)
            print(f"  [{label}] {done}/{n} ({time.monotonic() - t0:.1f}s)", flush=True)
        return results  # type: ignore[return-value]

    def generate_batch_pruned(
        self,
        prompts: list[str],
        max_new_tokens: int,
        batch_size: int = 16,
        stop_strings: list[str] | None = None,
        label: str = "HF pruned",
        max_batch_tokens: int = 12288,
    ) -> list[dict]:
        """Exact greedy decoding with active-sequence KV-cache pruning as soon as sequences finish."""
        import torch

        n = len(prompts)
        tok_lens = [len(self.tokenizer.encode(p, add_special_tokens=False)) for p in prompts]
        order = sorted(range(n), key=lambda i: tok_lens[i])
        batches: list[list[int]] = []
        cur: list[int] = []
        for idx in order:
            cand_max = max([tok_lens[i] for i in cur] + [tok_lens[idx]])
            if cur and (len(cur) >= batch_size or cand_max * (len(cur) + 1) > max_batch_tokens):
                batches.append(cur)
                cur = [idx]
            else:
                cur.append(idx)
        if cur:
            batches.append(cur)

        eos_id = self.tokenizer.eos_token_id
        stop_seqs = [self.tokenizer.encode(s, add_special_tokens=False) for s in (stop_strings or []) if s]
        results: list[dict | None] = [None] * n
        t0 = time.monotonic()
        done = 0

        for idxs in batches:
            batch_prompts = [prompts[i] for i in idxs]
            enc = self.tokenizer(batch_prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            input_ids = enc["input_ids"].to(self._input_device)
            attn_mask = enc["attention_mask"].to(self._input_device)
            prompt_lens = {orig_i: int(attn_mask[j].sum().item()) for j, orig_i in enumerate(idxs)}
            # Left-padded position_ids so KV positions are exact
            pos_ids = attn_mask.long().cumsum(-1) - 1
            pos_ids.masked_fill_(attn_mask == 0, 1)

            active_orig = list(idxs)
            gen_toks: dict[int, list[int]] = {i: [] for i in idxs}
            finish_reason: dict[int, str] = {i: "length" for i in idxs}

            with torch.inference_mode():
                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    use_cache=True,
                    logits_to_keep=1,
                )
                pkv = out.past_key_values
                next_tok = out.logits[:, -1, :].argmax(dim=-1)
                cur_pos = pos_ids[:, -1:] + 1
                del out, input_ids, pos_ids

                for step in range(max_new_tokens):
                    toks_cpu = next_tok.tolist()
                    keep_local = []
                    for j, (orig_i, tid) in enumerate(zip(active_orig, toks_cpu)):
                        if tid == eos_id:
                            finish_reason[orig_i] = "stop"
                            continue
                        gen_toks[orig_i].append(tid)
                        hit_stop = False
                        for seq in stop_seqs:
                            if len(gen_toks[orig_i]) >= len(seq) and gen_toks[orig_i][-len(seq):] == seq:
                                hit_stop = True
                                break
                        if hit_stop:
                            finish_reason[orig_i] = "stop"
                        else:
                            keep_local.append(j)

                    if not keep_local or step + 1 == max_new_tokens:
                        break
                    if len(keep_local) < len(active_orig):
                        keep_t = torch.tensor(keep_local, dtype=torch.long, device=self._input_device)
                        active_orig = [active_orig[j] for j in keep_local]
                        next_tok = next_tok[keep_t]
                        attn_mask = attn_mask[keep_t]
                        cur_pos = cur_pos[keep_t]
                        for layer in pkv.layers:
                            if layer.get_seq_length() > 0:
                                layer.batch_select_indices(keep_t.to(layer.keys.device))

                    attn_mask = torch.cat(
                        [attn_mask, torch.ones((attn_mask.shape[0], 1), dtype=attn_mask.dtype, device=self._input_device)],
                        dim=1,
                    )
                    out = self.model(
                        input_ids=next_tok.unsqueeze(1),
                        attention_mask=attn_mask,
                        position_ids=cur_pos,
                        past_key_values=pkv,
                        use_cache=True,
                        logits_to_keep=1,
                    )
                    pkv = out.past_key_values
                    next_tok = out.logits[:, -1, :].argmax(dim=-1)
                    cur_pos = cur_pos + 1
                    del out

            del pkv, attn_mask, cur_pos, next_tok
            torch.cuda.empty_cache()

            for orig_i in idxs:
                toks = gen_toks[orig_i]
                text = self.tokenizer.decode(toks, skip_special_tokens=True)
                if stop_strings:
                    for s in stop_strings:
                        if s in text:
                            text = text.split(s, 1)[0]
                            break
                results[orig_i] = {
                    "text": text,
                    "token_ids": toks,
                    "prompt_tokens": prompt_lens[orig_i],
                    "generated_tokens": len(toks),
                    "finish_reason": finish_reason[orig_i],
                }
            done += len(idxs)
            print(f"  [{label}] {done}/{n} ({time.monotonic() - t0:.1f}s)", flush=True)
        return results  # type: ignore[return-value]


def write_jsonl(path: Path, rows: list[dict]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    with tmp.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def load_raw_q_probes(runs: Path) -> dict[str, list[dict]]:
    """Load exact raw top-3 Q passages (e5-base-v2) for all 500 Confirmation questions."""
    q500 = load_records(runs / "routing_study/confirmation_questions/Qwen3-8B/question_only.jsonl")
    out = {}
    for q, row in q500.items():
        ps = row["passages"][:3]
        if len(ps) != 3:
            raise ValueError(f"Expected 3 raw Q passages for {q}, got {len(ps)}")
        out[q] = [{"pid": p["pid"], "title": p["title"], "text": p["text"]} for p in ps]
    for rid in RUN_IDS:
        p30 = load_records(runs / "repeated_e2e_runs" / rid / "probes_pool30_k3.jsonl")
        for q, row in p30.items():
            if [p["pid"] for p in out[q]] != [p["pid"] for p in row["passages"][:3]]:
                raise ValueError(f"Probe parity mismatch for {rid}/{q}")
    return out


def compute_analysis(runs: Path, out_dir: Path) -> dict:
    per_run = {}
    keep_vecs, rt_vecs, rr_vecs = {}, {}, {}
    common_strata = None

    for rid in RUN_IDS:
        rdir = runs / "repeated_e2e_runs" / rid
        cp = load_records(rdir / "checkpoints.jsonl")
        pr = load_records(rdir / "predictions.jsonl")
        rr = load_records(out_dir / f"{rid}_reread.jsonl")
        rt = load_records(out_dir / f"{rid}_retrieve.jsonl")
        groups = input_groups(cp)
        chosen = allocations(cp, pr, all_eligible=True)["lexical"]
        n_total = len(pr)
        all_qids = sorted(pr)
        strata = datasets(pr, all_qids)
        if common_strata is None:
            common_strata = strata

        s_rr = score_answers(pr, rr, use_lexical=True)
        s_rt = score_answers(pr, rt, use_lexical=True)
        depth = {q: cp[q]["usage"]["retrieval_calls"] for q in all_qids}
        tie = {q: (hashlib.sha256(f"{LEXICAL_TIE_SEED}/{q}".encode()).digest(), q) for q in all_qids}

        d_rr = {q: s_rr[q]["f1"] if q in chosen else 0.0 for q in all_qids}
        d_rt = {q: s_rt[q]["f1"] if q in chosen else 0.0 for q in all_qids}
        d_tr = {q: d_rt[q] - d_rr[q] for q in all_qids}
        d_tr_d0 = {q: d_tr[q] if (q in chosen and depth[q] == 0) else 0.0 for q in all_qids}
        d_tr_d1 = {q: d_tr[q] if (q in chosen and depth[q] > 0) else 0.0 for q in all_qids}
        d_tk_d0 = {q: d_rt[q] if (q in chosen and depth[q] == 0) else 0.0 for q in all_qids}

        keep_vecs[rid] = {q: pr[q]["f1"] for q in all_qids}
        rt_vecs[rid] = {q: pr[q]["f1"] + d_rt[q] for q in all_qids}
        rr_vecs[rid] = {q: pr[q]["f1"] + d_rr[q] for q in all_qids}

        ret_total = (5 * n_total + 50) // 100
        cell_seats = Counter((pr[q]["dataset"], bool(cp[q]["forced"])) for q in chosen)
        ret_quotas = apportion(ret_total, cell_seats)
        by_cell = defaultdict(list)
        for q in chosen:
            by_cell[pr[q]["dataset"], bool(cp[q]["forced"])].append(q)

        pol_picks = {"zero_first_retrieve": {"retrieve": [], "reread": []},
                     "prior_first_retrieve": {"retrieve": [], "reread": []}}
        for cell, qs in sorted(by_cell.items()):
            k_ret = ret_quotas[cell]
            rk_a = sorted(qs, key=lambda q: (depth[q] > 0, tie[q]))
            pol_picks["zero_first_retrieve"]["retrieve"].extend(rk_a[:k_ret])
            pol_picks["zero_first_retrieve"]["reread"].extend(rk_a[k_ret:])
            rk_b = sorted(qs, key=lambda q: (depth[q] == 0, tie[q]))
            pol_picks["prior_first_retrieve"]["retrieve"].extend(rk_b[:k_ret])
            pol_picks["prior_first_retrieve"]["reread"].extend(rk_b[k_ret:])

        pol_deltas, pol_fb = {}, {}
        for pk, picks in pol_picks.items():
            vec = {}
            fx = bk = 0
            for q in picks["retrieve"]:
                vec[q] = s_rt[q]["f1"]; fx += s_rt[q]["em_fix"]; bk += s_rt[q]["em_break"]
            for q in picks["reread"]:
                vec[q] = s_rr[q]["f1"]; fx += s_rr[q]["em_fix"]; bk += s_rr[q]["em_break"]
            pol_deltas[pk] = {q: vec.get(q, 0.0) for q in all_qids}
            pol_fb[pk] = {
                "em_fix": fx, "em_break": bk,
                "d0_retrievals": sum(1 for q in picks["retrieve"] if depth[q] == 0),
                "prior_retrievals": sum(1 for q in picks["retrieve"] if depth[q] > 0),
            }

        eff = paired_effects({
            "keep_f1": keep_vecs[rid],
            "reread_minus_keep": d_rr,
            "retrieve_minus_keep": d_rt,
            "retrieve_minus_reread": d_tr,
            "d0_tr_contrib": d_tr_d0,
            "d1_tr_contrib": d_tr_d1,
            "d0_tk_contrib": d_tk_d0,
            "policy_a": pol_deltas["zero_first_retrieve"],
            "policy_b": pol_deltas["prior_first_retrieve"],
            "a_minus_b": {q: pol_deltas["zero_first_retrieve"][q] - pol_deltas["prior_first_retrieve"][q] for q in all_qids},
        }, strata)

        per_run[rid] = {
            "questions": n_total,
            "keep_macro_f1": eff["keep_f1"]["estimate"],
            "keep_em": fmean(fmean(pr[q]["em"] for q in qs) for qs in strata.values()),
            "depth0_total": sum(1 for q in all_qids if depth[q] == 0),
            "unmatched_total": sum(1 for g in groups.values() if g in ("zero_unmatched", "searched_unmatched")),
            "selected_seats": len(chosen),
            "selected_d0": sum(1 for q in chosen if depth[q] == 0),
            "selected_prior": sum(1 for q in chosen if depth[q] > 0),
            "table3": {
                "reread_minus_keep": eff["reread_minus_keep"],
                "retrieve_minus_keep": eff["retrieve_minus_keep"],
                "retrieve_minus_reread": eff["retrieve_minus_reread"],
                "d0_tr_contrib": eff["d0_tr_contrib"],
                "d1_tr_contrib": eff["d1_tr_contrib"],
                "d0_tk_contrib": eff["d0_tk_contrib"],
                "reread_fb": {"em_fix": sum(s_rr[q]["em_fix"] for q in chosen), "em_break": sum(s_rr[q]["em_break"] for q in chosen)},
                "retrieve_fb": {"em_fix": sum(s_rt[q]["em_fix"] for q in chosen), "em_break": sum(s_rt[q]["em_break"] for q in chosen)},
            },
            "table7a": {
                "policy_a": {**pol_fb["zero_first_retrieve"], "delta_macro_f1": eff["policy_a"]},
                "policy_b": {**pol_fb["prior_first_retrieve"], "delta_macro_f1": eff["policy_b"]},
                "a_minus_b": eff["a_minus_b"],
            },
        }

    def mean_sd(vals: list[float]) -> dict:
        return {"mean": float(fmean(vals)), "sd": float(stdev(vals)) if len(vals) > 1 else 0.0,
                "min": float(min(vals)), "max": float(max(vals))}

    unpaired_tk = []
    for r_ret in RUN_IDS:
        for r_keep in RUN_IDS:
            if r_ret == r_keep:
                continue
            val = fmean(fmean(rt_vecs[r_ret][q] - keep_vecs[r_keep][q] for q in qs) for qs in common_strata.values())
            unpaired_tk.append({"ret_run": r_ret, "keep_run": r_keep, "delta": float(val)})

    paired_tk = [per_run[r]["table3"]["retrieve_minus_keep"]["estimate"] for r in RUN_IDS]
    paired_tr = [per_run[r]["table3"]["retrieve_minus_reread"]["estimate"] for r in RUN_IDS]
    paired_d0 = [per_run[r]["table3"]["d0_tr_contrib"]["estimate"] for r in RUN_IDS]
    paired_ab = [per_run[r]["table7a"]["a_minus_b"]["estimate"] for r in RUN_IDS]
    keep_f1s = [per_run[r]["keep_macro_f1"] for r in RUN_IDS]

    all_qids = sorted(keep_vecs[RUN_IDS[0]])
    pooled_eff = paired_effects({
        "retrieve_minus_keep": {q: fmean(rt_vecs[r][q] - keep_vecs[r][q] for r in RUN_IDS) for q in all_qids},
        "retrieve_minus_reread": {q: fmean(rt_vecs[r][q] - rr_vecs[r][q] for r in RUN_IDS) for q in all_qids},
    }, common_strata)

    return {
        "questions_per_run": len(all_qids),
        "runs": per_run,
        "summary_across_runs": {
            "keep_macro_f1": mean_sd(keep_f1s),
            "within_run_retrieve_minus_keep": mean_sd(paired_tk),
            "within_run_retrieve_minus_reread": mean_sd(paired_tr),
            "within_run_d0_tr_contrib": mean_sd(paired_d0),
            "within_run_a_minus_b": mean_sd(paired_ab),
            "unpaired_cross_run_retrieve_minus_keep": mean_sd([x["delta"] for x in unpaired_tk]),
            "unpaired_pairs": unpaired_tk,
            "pooled_3run_paired": pooled_eff,
        },
    }


def run_all(args) -> None:
    runs = args.runs
    out_dir = args.output
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_q_probes = load_raw_q_probes(runs)

    needed_by_run = {}
    pending_total = 0
    for rid in RUN_IDS:
        rdir = runs / "repeated_e2e_runs" / rid
        cp = load_records(rdir / "checkpoints.jsonl")
        pr = load_records(rdir / "predictions.jsonl")
        chosen = sorted(allocations(cp, pr, all_eligible=True)["lexical"])
        needed_by_run[rid] = (cp, chosen)
        for arm in ("reread", "retrieve"):
            p = out_dir / f"{rid}_{arm}.jsonl"
            done = set(load_records(p)) if p.exists() else set()
            pending_total += len(set(chosen) - done)

    if pending_total > 0:
        engine = HFBatchEngine(args.model)
        t0 = time.monotonic()
        for rid in RUN_IDS:
            cp, chosen = needed_by_run[rid]
            for arm in ("reread", "retrieve"):
                out_path = out_dir / f"{rid}_{arm}.jsonl"
                existing = load_records(out_path) if out_path.exists() else {}
                todo_qids = [q for q in chosen if q not in existing]
                if not todo_qids:
                    continue
                prompts, metas = [], []
                for q in todo_qids:
                    rec = cp[q]
                    seen = {p["pid"] for p in rec["passages"]}
                    new_ps = (
                        [Passage(pid=p["pid"], title=p["title"], text=p["text"], score=0.0)
                         for p in raw_q_probes[q] if p["pid"] not in seen]
                        if arm == "retrieve" else []
                    )
                    ev = evidence_for(rec, new_ps)
                    prompts.append(prompt_for(engine.tokenizer, rec, ev, show_first=True))
                    metas.append((q, rec, new_ps, ev))
                gens = engine.generate_batch(prompts, max_new_tokens=MAX_ANSWER_TOKENS, batch_size=args.batch_size,
                                             stop_strings=["</answer>", "\n"], label=f"{rid}_{arm}")
                for (q, rec, new_ps, ev), g in zip(metas, gens):
                    prop = g["text"].split("</answer>", 1)[0].split("\n", 1)[0].strip()[:MAX_ANSWER_CHARS]
                    matched = proposal_matched(prop, ev)
                    existing[q] = {
                        "qid": q,
                        "arm": arm,
                        "passages": [asdict(p) for p in new_ps],
                        "proposal": prop,
                        "proposal_matched": matched,
                        "answer": prop if matched else rec["answer"],
                        "llm_calls": 1,
                        "retrieval_calls": 1 if arm == "retrieve" else 0,
                        "new_passages": len(new_ps),
                        "prompt_tokens": g["prompt_tokens"],
                        "generated_tokens": g["generated_tokens"],
                        "finish_reason": g["finish_reason"],
                    }
                write_jsonl(out_path, [existing[q] for q in chosen])
        write_json(out_dir / "session.json", {
            "layout": engine.layout,
            "seconds": round(time.monotonic() - t0, 2),
            "prompts_decoded": pending_total,
        })

    analysis = compute_analysis(runs, out_dir)
    write_json(out_dir / "analysis.json", analysis)
    print("\n=== CROSS-RUN PAIRED REPLICATION (R=3 x 500 Confirmation Questions) ===", flush=True)
    for rid in RUN_IDS:
        r = analysis["runs"][rid]
        t3, t7 = r["table3"], r["table7a"]
        print(
            f"  {rid}: Keep={100*r['keep_macro_f1']:.2f} (d0_sel={r['selected_d0']}/{r['selected_seats']}) | "
            f"T-K={100*t3['retrieve_minus_keep']['estimate']:+.2f}[{100*t3['retrieve_minus_keep']['ci95'][0]:+.2f},{100*t3['retrieve_minus_keep']['ci95'][1]:+.2f}] "
            f"(F/B={t3['retrieve_fb']['em_fix']}/{t3['retrieve_fb']['em_break']}) | "
            f"T-R={100*t3['retrieve_minus_reread']['estimate']:+.2f}[{100*t3['retrieve_minus_reread']['ci95'][0]:+.2f},{100*t3['retrieve_minus_reread']['ci95'][1]:+.2f}] "
            f"(d0={100*t3['d0_tr_contrib']['estimate']:+.2f}) | "
            f"A-B={100*t7['a_minus_b']['estimate']:+.2f}[{100*t7['a_minus_b']['ci95'][0]:+.2f},{100*t7['a_minus_b']['ci95'][1]:+.2f}]",
            flush=True,
        )
    s = analysis["summary_across_runs"]
    print(f"  Within-run T-K mean={100*s['within_run_retrieve_minus_keep']['mean']:+.2f} (SD={100*s['within_run_retrieve_minus_keep']['sd']:.2f}, range=[{100*s['within_run_retrieve_minus_keep']['min']:+.2f},{100*s['within_run_retrieve_minus_keep']['max']:+.2f}])", flush=True)
    print(f"  Unpaired  T-K mean={100*s['unpaired_cross_run_retrieve_minus_keep']['mean']:+.2f} (SD={100*s['unpaired_cross_run_retrieve_minus_keep']['sd']:.2f}, range=[{100*s['unpaired_cross_run_retrieve_minus_keep']['min']:+.2f},{100*s['unpaired_cross_run_retrieve_minus_keep']['max']:+.2f}])", flush=True)
    print(f"  Within-run T-R mean={100*s['within_run_retrieve_minus_reread']['mean']:+.2f} (SD={100*s['within_run_retrieve_minus_reread']['sd']:.2f}), A-B mean={100*s['within_run_a_minus_b']['mean']:+.2f} (SD={100*s['within_run_a_minus_b']['sd']:.2f})", flush=True)
    print(out_dir / "analysis.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=HERE / "eval_runs/par_acl2027")
    parser.add_argument("--model", type=Path, default=HERE / "assets/models/Qwen3-8B")
    parser.add_argument("--output", type=Path, default=HERE / "eval_runs/par_acl2027/cross_run_paired_check")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    configure_offline_environment(args.output)
    args.output.mkdir(parents=True, exist_ok=True)
    lock_file = (args.output / ".run.lock").open("w")
    fcntl.flock(lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
    if args.analyze_only:
        analysis = compute_analysis(args.runs, args.output)
        write_json(args.output / "analysis.json", analysis)
        print(args.output / "analysis.json", flush=True)
        return
    run_all(args)
    lock_file.close()


if __name__ == "__main__":
    main()
