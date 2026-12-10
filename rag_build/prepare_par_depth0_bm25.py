"""BM25 follow-up passages for the depth-0 2x2, plus a BM25 replication of the Q+A echo measurement (CPU only).

followup: writes eval_runs/par_acl2027/depth0_bm25_2x2/{protocol.json, bridge_queries.jsonl, bridge_rankings.jsonl}
          in the format of run_par_depth0_bridge_2x2.py, whose review and analyze phases then run unchanged.
          Here the follow-up set ("p2b") is the BM25 top three for the question Q outside the e5 top three P1,
          so the second search changes retriever rather than query.
echo:     for every eligible Original Qwen3-8B and Llama-3.1-8B state whose draft is EM-wrong, retrieves the BM25
          top three for Q and for Q+A and reports how often the wrong draft appears in passages not already seen.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from analyze_par_routing import write_json
from bm25_fts5 import BM25
from par_budget_study import HERE, load_records
from rag_env.retriever import Corpus
from rag_env.scoring import exact_match, normalize_answer
from run_par_action_validation import input_groups
from run_par_depth0_bridge_2x2 import all_states, inputs
from run_par_reasoning_review import digest

K = 20
_bm25 = None


def _search(query: str) -> list[tuple[int, float]]:
    global _bm25
    if _bm25 is None:
        _bm25 = BM25()
    return _bm25.search(query, K)


def search_all(queries: list[str], workers: int) -> list[list[tuple[int, float]]]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(_search, queries, chunksize=8))


def followup(runs: Path, output: Path, workers: int) -> None:
    output.mkdir(parents=True, exist_ok=True)
    paths = inputs(runs)
    rankings = load_records(paths["rankings"])
    states = all_states(runs)
    corpus = Corpus(HERE / "assets")
    qids = sorted(states)
    hits = search_all([states[q][1]["question"] for q in qids], workers)
    with (output / "bridge_queries.jsonl").open("w", encoding="utf-8") as qs, \
         (output / "bridge_rankings.jsonl").open("w", encoding="utf-8") as rs:
        for q, ranked in zip(qids, hits):
            cname, rec = states[q]
            p1 = {p["pid"] for p in rankings[q]["p1"]}
            chosen = [(pid, s) for pid, s in ranked if pid not in p1][:3]
            if len(chosen) != 3:
                raise ValueError(f"Fewer than 3 BM25 passages outside P1 for {q}")
            p2b = []
            for pid, score in chosen:
                title, text = corpus.get(pid)
                p2b.append({"pid": pid, "title": title, "text": text, "score": score})
            qs.write(json.dumps({"qid": q, "cohort": cname, "raw_query": rec["question"], "query": rec["question"],
                                 "used_fallback": False, "same_as_question": True,
                                 "prompt_tokens": 0, "generated_tokens": 0}, ensure_ascii=False) + "\n")
            rs.write(json.dumps({"qid": q, "cohort": cname, "query": rec["question"],
                                 "top3_overlap_p1": sum(pid in p1 for pid, _ in ranked[:3]), "p2b": p2b},
                                ensure_ascii=False) + "\n")
    write_json(output / "protocol.json", {
        "model": "Qwen/Qwen3-8B", "precision": "BF16 (vLLM)",
        "followup": "BM25 (SQLite FTS5, k1=1.2, b=0.75, unicode61 tokens, stopwords removed, OR query) top three for Q "
                    "outside the e5 top three P1; held fixed across branches",
        "review": "Short Show prompt (prompt_for, 32-token cap, greedy), identical to the published 2x2 retrieve arms",
        "rereads": "Reused from the published 2x2 cache",
        "sha256": {name: digest(p) for name, p in paths.items()},
    })


def passage_text(corpus: Corpus, pid: int) -> str:
    title, text = corpus.get(pid)
    return normalize_answer(f"{title} {text}")


def echo(runs: Path, native: Path, output: Path, workers: int) -> None:
    corpus = Corpus(HERE / "assets")
    report = {}
    for model in ("Qwen3-8B", "Llama-3.1-8B-Instruct"):
        cp, pr = load_records(native / model / "checkpoints.jsonl"), load_records(native / model / "predictions.jsonl")
        wrong = sorted(q for q in input_groups(cp) if not exact_match(cp[q]["answer"], pr[q]["golden_answers"])
                       and normalize_answer(cp[q]["answer"]))
        res = {}
        for probe, build in (("question", lambda q: cp[q]["question"]),
                             ("question_plus_draft", lambda q: f"{cp[q]['question'].strip()} {cp[q]['answer']}")):
            hits = search_all([build(q) for q in wrong], workers)
            draft_new = gold_new = 0
            for q, ranked in zip(wrong, hits):
                seen = {p["pid"] for p in cp[q]["passages"]}
                new = [pid for pid, _ in ranked[:3] if pid not in seen]
                text = " " + " ".join(passage_text(corpus, pid) for pid in new) + " "
                draft_new += f" {normalize_answer(cp[q]['answer'])} " in text
                gold_new += any(f" {g} " in text for g in map(normalize_answer, pr[q]["golden_answers"]) if g)
            res[probe] = {"draft_in_new_rate": draft_new / len(wrong), "gold_in_new_rate": gold_new / len(wrong)}
        res["wrong_drafts"] = len(wrong)
        res["echo_increase_pp"] = 100 * (res["question_plus_draft"]["draft_in_new_rate"] - res["question"]["draft_in_new_rate"])
        report[model] = res
        print(model, json.dumps(res), flush=True)
    write_json(output / "bm25_echo.json", report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("followup", "echo"))
    parser.add_argument("--runs", type=Path, default=HERE / "eval_runs/par_acl2027")
    parser.add_argument("--native", type=Path, default=HERE / "eval_runs/par_native_controls")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if args.command == "followup":
        followup(args.runs, args.runs / "depth0_bm25_2x2", args.workers)
    else:
        echo(args.runs, args.native, args.runs / "bm25_followup", args.workers)


if __name__ == "__main__":
    main()
