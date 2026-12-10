"""Evaluator for the budgeted agentic-RAG task.

Loads Qwen3-8B (vLLM, GPU 0) and an exact E5 dense retriever over wiki-18 (GPU 1), runs the
candidate's ``async def solve(ctx) -> str`` on every question of the search split
concurrently, and scores answers with exact match / token F1. All model and retrieval
calls go through ``rag_env.QuestionContext`` and are charged to a fixed per-question budget.

Writes ``metrics.json`` (``combined_score`` = macro-averaged F1 over datasets),
``correct.json``, ``predictions.jsonl`` and ``traces.jsonl`` to ``--results_dir``.
Runs offline; the large assets (LLM, encoder, corpus, embeddings) live in the agent image
under ``RAG_ASSETS_DIR`` (default ``/opt/rag``).
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import Any

from capture import OutputCapture

DEFAULT_ASSETS_DIR = "/opt/rag"
MAX_CONCURRENT_QUESTIONS = 128
# Generous so that a slow shared GPU (small KV cache) does not turn into wrong answers; no
# question needs more than a few minutes on an idle GPU.
QUESTION_TIMEOUT_SECONDS = 1800
QUESTIONS_PHASE_TIMEOUT_SECONDS = 5 * 3600
MAX_ANSWER_CHARS = 300
MAX_ERROR_RATE = 0.02
MAX_INFRA_FAILURE_RATE = 0.02  # engine/index failures per question, whatever the method caught
TRACE_SAMPLE = int(os.environ.get("RAG_EVAL_TRACE_SAMPLE", 40))  # operator-only override (held-out analysis)
# Shared GPUs: another job's memory can grow under a running evaluation and kill the vLLM
# engine or the index. Such runs are repeated in a fresh process (which frees the GPUs).
MAX_ATTEMPTS = 3
RETRY_PAUSE_SECONDS = 300
INFRA_EXIT_CODE = 75
BASE_SEED = 0


class InfrastructureError(RuntimeError):
    """The shared GPUs, not the candidate, broke the run (placement or service start-up)."""


def task_dir() -> Path:
    """The task directory: ``TASK_SOURCE_DIR`` when the harness sets it, else this file's."""
    source = os.environ.get("TASK_SOURCE_DIR", "").strip()
    if source and (Path(source) / "rag_env").is_dir():
        return Path(source).resolve()
    return Path(__file__).resolve().parent


def assets_dir() -> Path:
    return Path(os.environ.get("RAG_ASSETS_DIR", DEFAULT_ASSETS_DIR)).resolve()


def questions_dir() -> Path:
    # Operator-only override used for the sealed held-out evaluation; never set during search.
    override = os.environ.get("RAG_EVAL_QUESTIONS_DIR", "").strip()
    return Path(override) if override else task_dir() / "resources" / "search"


def timeouts() -> tuple[float, float]:
    """(per-question, whole-phase) limits; the operator may raise them for the large sealed
    held-out sets on a busy shared GPU (never set during search)."""
    return (
        float(os.environ.get("RAG_EVAL_QUESTION_TIMEOUT", QUESTION_TIMEOUT_SECONDS)),
        float(os.environ.get("RAG_EVAL_PHASE_TIMEOUT", QUESTIONS_PHASE_TIMEOUT_SECONDS)),
    )


def load_questions(directory: Path) -> list[dict[str, Any]]:
    questions = []
    for path in sorted(directory.glob("*.jsonl")):
        dataset = path.stem
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                row = json.loads(line)
                digest = hashlib.sha1(f"{dataset}/{row['id']}".encode()).hexdigest()[:16]
                questions.append(
                    {
                        "qid": digest,
                        "dataset": dataset,
                        "source_id": row["id"],
                        "question": row["question"],
                        "golden_answers": list(row["golden_answers"]),
                    }
                )
    if not questions:
        raise RuntimeError(f"no *.jsonl question files in {directory}")
    return questions


def configure_offline_environment(scratch: Path) -> None:
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        HF_HOME=str(scratch / "hf"),
        XDG_CACHE_HOME=str(scratch / "cache"),
        TRITON_CACHE_DIR=str(scratch / "triton"),
        TORCHINDUCTOR_CACHE_DIR=str(scratch / "inductor"),
        VLLM_CACHE_ROOT=str(scratch / "vllm"),
        VLLM_NO_USAGE_STATS="1",
        DO_NOT_TRACK="1",
        TOKENIZERS_PARALLELISM="false",
        # The harness sandbox mounts /tmp noexec, so V1's Triton/torch.compile JIT stubs cannot
        # load; the in-process V0 engine (CUDA graphs, FlashAttention) runs there unchanged.
        VLLM_USE_V1="0",
    )


def load_program(program_path: Path):
    sys.path.insert(0, str(task_dir()))
    sys.path.insert(0, str(program_path.parent))
    spec = importlib.util.spec_from_file_location("candidate_program", program_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {program_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["candidate_program"] = module
    spec.loader.exec_module(module)
    solve = getattr(module, "solve", None)
    if solve is None or not asyncio.iscoroutinefunction(solve):
        raise RuntimeError("program must define `async def solve(ctx) -> str`")
    return solve


async def run_questions(solve, questions, llm, retrieval, limits) -> list[dict[str, Any]]:
    from rag_env.context import QuestionContext

    question_timeout, phase_timeout = timeouts()
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_QUESTIONS)
    records: list[dict[str, Any]] = [{} for _ in questions]
    done = 0
    started = time.time()

    async def one(index: int, item: dict[str, Any]) -> None:
        nonlocal done
        async with semaphore:
            ctx = QuestionContext(
                qid=item["qid"],
                question=item["question"],
                llm=llm,
                retrieval=retrieval,
                limits=limits,
                base_seed=BASE_SEED,
            )
            t0 = time.time()
            answer, error = "", None
            try:
                result = await asyncio.wait_for(solve(ctx), question_timeout)
                answer = "" if result is None else str(result)
            except asyncio.TimeoutError:
                error = "QuestionTimeout"
            except Exception as exc:  # noqa: BLE001 - one failing question must not stop the run
                error = f"{type(exc).__name__}: {str(exc)[:200]}"
            records[index] = {
                "answer": answer.strip()[:MAX_ANSWER_CHARS],
                "error": error,
                "usage": ctx.budget.usage.as_dict(),
                "seconds": round(time.time() - t0, 2),
                "trace": ctx.trace,
            }
            done += 1
            if done % 100 == 0 or done == len(questions):
                print(f"[rag-eval] {done}/{len(questions)} questions in {time.time() - started:.0f}s",
                      flush=True)

    tasks = [asyncio.ensure_future(one(i, q)) for i, q in enumerate(questions)]
    try:
        await asyncio.wait_for(asyncio.gather(*tasks), phase_timeout)
    except asyncio.TimeoutError:
        print("[rag-eval] question phase timed out; unfinished questions score zero", flush=True)
        for task in tasks:
            task.cancel()
    for index, record in enumerate(records):
        if not record:
            records[index] = {"answer": "", "error": "PhaseTimeout", "usage": {}, "seconds": None,
                              "trace": []}
    return records


def summarize(
    questions, records, elapsed: dict[str, float], infra_failures: int = 0
) -> tuple[dict[str, Any], bool, str]:
    from rag_env.scoring import exact_match, token_f1

    per_dataset: dict[str, dict[str, list[float]]] = {}
    usage_keys = ("llm_calls", "generated_tokens", "prompt_tokens", "retrieval_calls", "passages")
    usage_totals = {key: 0.0 for key in usage_keys}
    errors = 0
    for item, record in zip(questions, records):
        em = exact_match(record["answer"], item["golden_answers"])
        f1 = token_f1(record["answer"], item["golden_answers"])
        record["em"], record["f1"] = em, f1
        bucket = per_dataset.setdefault(item["dataset"], {"em": [], "f1": []})
        bucket["em"].append(em)
        bucket["f1"].append(f1)
        errors += record["error"] is not None
        for key in usage_keys:
            usage_totals[key] += record["usage"].get(key, 0)

    n = len(questions)
    datasets = {
        name: {
            "n": len(values["f1"]),
            "em": sum(values["em"]) / len(values["em"]),
            "f1": sum(values["f1"]) / len(values["f1"]),
        }
        for name, values in sorted(per_dataset.items())
    }
    macro_f1 = sum(d["f1"] for d in datasets.values()) / len(datasets)
    macro_em = sum(d["em"] for d in datasets.values()) / len(datasets)
    error_rate = errors / n
    infra_failure_rate = infra_failures / n
    public = {
        "macro_f1": macro_f1,
        "macro_em": macro_em,
        "micro_f1": sum(r["f1"] for r in records) / n,
        "micro_em": sum(r["em"] for r in records) / n,
        "num_questions": n,
        "error_rate": error_rate,
        "infra_failures": infra_failures,
        **{f"{name}_f1": d["f1"] for name, d in datasets.items()},
        **{f"{name}_em": d["em"] for name, d in datasets.items()},
        **{f"avg_{key}": usage_totals[key] / n for key in usage_keys},
        **{f"{key}_seconds": round(value, 1) for key, value in elapsed.items()},
    }
    finite = all(math.isfinite(v) for v in (macro_f1, macro_em))
    infra_ok = infra_failure_rate <= MAX_INFRA_FAILURE_RATE
    correct = finite and error_rate <= MAX_ERROR_RATE and infra_ok
    if correct:
        message = "Evaluation completed."
    elif not infra_ok:
        message = (f"infrastructure failure: {infra_failures} LLM-engine/retrieval failures for "
                   f"{n} questions; the score does not measure the method")
    else:
        message = f"error_rate={error_rate:.3f} (max {MAX_ERROR_RATE}) or non-finite score"
    metrics = {"combined_score": float(macro_f1) if finite else 0.0, "public": public,
               "private": {"datasets": datasets}}
    return metrics, correct, message


def write_outputs(results_dir: Path, questions, records, metrics, correct, message) -> None:
    results_dir.mkdir(parents=True, exist_ok=True)
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, sort_keys=True)
    payload: dict[str, Any] = {"correct": bool(correct)}
    if not correct:
        payload["error"] = message
    with open(results_dir / "correct.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True)
    if not records:
        return
    with open(results_dir / "predictions.jsonl", "w", encoding="utf-8") as f:
        for item, record in zip(questions, records):
            row = {key: item[key] for key in ("qid", "dataset", "question", "golden_answers")}
            row.update({key: record.get(key) for key in ("answer", "em", "f1", "error", "usage",
                                                           "seconds")})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    with open(results_dir / "traces.jsonl", "w", encoding="utf-8") as f:
        sampled = sorted(range(len(records)), key=lambda i: questions[i]["qid"])[:TRACE_SAMPLE]
        for index in sampled:
            f.write(json.dumps({"qid": questions[index]["qid"],
                                "question": questions[index]["question"],
                                "answer": records[index]["answer"],
                                "trace": records[index]["trace"]}, ensure_ascii=False) + "\n")


async def evaluate(program_path: Path, results_dir: Path) -> tuple[dict, bool, str]:
    from rag_env.placement import check_devices, wait_for_placement
    from rag_env.retriever import index_layout

    elapsed: dict[str, float] = {}
    questions = load_questions(questions_dir())
    print(f"[rag-eval] {len(questions)} questions from {questions_dir()}", flush=True)
    # Shared GPUs: pick the layout before anything (including the candidate) touches CUDA.
    t0 = time.time()
    try:
        placement = wait_for_placement(*index_layout(assets_dir()))
        elapsed["gpu_wait"] = time.time() - t0
        print(f"[rag-eval] placement: {placement.describe()}", flush=True)
        check_devices(placement)
    except RuntimeError as exc:
        raise InfrastructureError(f"GPU placement failed: {exc}") from exc
    solve = load_program(program_path)

    from rag_env.budget import BudgetLimits
    from rag_env.llm import LLMService
    from rag_env.retriever import DenseRetriever, RetrievalService

    # The index loads first so that vLLM's budget-based KV sizing sees the spilled rows.
    try:
        t0 = time.time()
        retriever = DenseRetriever(assets_dir(), device="cuda:1", spill_device="cuda:0",
                                   spill_rows=placement.spill_rows)
        elapsed["retriever_load"] = time.time() - t0
        t0 = time.time()
        llm = LLMService(assets_dir(), seed=BASE_SEED,
                         gpu_memory_utilization=placement.llm_gpu_memory_utilization)
        elapsed["llm_load"] = time.time() - t0
    except Exception as exc:  # noqa: BLE001 - OOM and engine start-up errors vary by library
        raise InfrastructureError(f"service start-up failed: {type(exc).__name__}: {exc}") from exc
    retrieval = RetrievalService(retriever)
    retrieval.start()
    print(f"[rag-eval] LLM ready in {elapsed['llm_load']:.0f}s, retriever ({retriever.corpus.size} "
          f"passages) in {elapsed['retriever_load']:.0f}s", flush=True)
    try:
        t0 = time.time()
        records = await run_questions(solve, questions, llm, retrieval, BudgetLimits())
        elapsed["questions"] = time.time() - t0
    finally:
        await retrieval.close()
        llm.shutdown()
    metrics, correct, message = summarize(questions, records, elapsed,
                                          llm.failures + retrieval.failures)
    metrics["public"]["retrieval_batches"] = retrieval.batches
    metrics["public"]["llm_gpu_memory_utilization"] = llm.gpu_memory_utilization
    metrics["public"]["retriever_spill_rows"] = placement.spill_rows
    write_outputs(results_dir, questions, records, metrics, correct, message)
    return metrics, correct, message


def main(program_path: str, results_dir: str, verbose: bool = True, retryable: bool = False) -> int:
    """One evaluation attempt; INFRA_EXIT_CODE (if retryable) when the shared GPUs broke it."""
    results = Path(results_dir).resolve()
    results.mkdir(parents=True, exist_ok=True)
    scratch = Path(tempfile.mkdtemp(prefix="rag-eval-"))
    status = 1
    with OutputCapture(str(results), tee=verbose):
        print(f"Evaluating program: {os.path.abspath(program_path)}")
        print(f"CUDA_VISIBLE_DEVICES: {os.environ.get('CUDA_VISIBLE_DEVICES', '<unset>')}")
        configure_offline_environment(scratch)
        try:
            metrics, correct, message = asyncio.run(
                evaluate(Path(program_path).resolve(), results)
            )
            print(f"[rag-eval] {message}")
            print(f"[rag-eval] combined_score (macro F1) = {metrics['combined_score']:.4f}")
            for key, value in sorted(metrics["public"].items()):
                print(f"  {key}: {value}")
            infra = not correct and message.startswith("infrastructure failure")
            status = INFRA_EXIT_CODE if infra and retryable else 0
        except Exception as exc:  # noqa: BLE001 - the evaluator must always write results
            print(traceback.format_exc(), file=sys.stderr)
            message = f"{type(exc).__name__}: {exc}"
            print(f"[rag-eval] Error: {message}", file=sys.stderr)
            write_outputs(results, [], [], {"combined_score": 0.0, "error": message}, False,
                          message)
            if isinstance(exc, InfrastructureError) and retryable:
                status = INFRA_EXIT_CODE
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
    return status


def run_attempts(argv: list[str]) -> int:
    """Run attempts in fresh child processes; the last attempt's outputs and exit code stand."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        command = [sys.executable, os.path.abspath(__file__), *argv, "--attempt", str(attempt)]
        code = subprocess.call(command)
        if code != INFRA_EXIT_CODE:
            return code
        print(f"[rag-eval] attempt {attempt} hit an infrastructure failure; retrying in "
              f"{RETRY_PAUSE_SECONDS}s", file=sys.stderr, flush=True)
        time.sleep(RETRY_PAUSE_SECONDS)
    return 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Budgeted agentic-RAG evaluator")
    parser.add_argument("--program_path", default="program_0/src/program.py")
    parser.add_argument("--results_dir", default="results")
    parser.add_argument("--quiet", action="store_true")
    parser.add_argument("--attempt", type=int, default=0, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.attempt == 0:
        sys.exit(run_attempts(sys.argv[1:]))
    code = main(args.program_path, args.results_dir, verbose=not args.quiet,
                retryable=args.attempt < MAX_ATTEMPTS)
    sys.stdout.flush()
    sys.stderr.flush()
    # vLLM's engine-core subprocess and executor threads must not keep the evaluator alive.
    os._exit(code)
