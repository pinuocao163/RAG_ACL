"""Observational analysis outputs for the agentic-RAG program (stdlib only; no rag_env).

The method is not a standalone script: ``evaluate.py`` imports ``program.py`` and calls
``solve(ctx)`` once per question, then scores the answers and calls ``os._exit``. Analysis
output is therefore produced in two phases, neither of which changes what ``solve``
computes or spends:

1. During evaluation (import mode) ``QuestionDiagnostics.record`` appends one JSON line per
   finished question to ``<results_dir>/analysis/question_diagnostics.jsonl``. Each line
   holds counters the method already computes (Search-o1 reasoning segments, searches,
   Reason-in-Documents outcomes, stop reason, per-agent-step kinds and token counts) plus the
   evaluator's budget usage. ``results_dir`` is the evaluator's own ``--results_dir``.
   No labels are visible here and nothing in this phase feeds back into the method.
2. After evaluation, ``python program.py --results_dir <dir>`` (``main`` below) reads the
   evaluator outputs (``metrics.json``, ``correct.json``, ``predictions.jsonl``) and the
   sidecar from that directory and writes ``_results.json`` plus ``analysis/
   run_summary.csv``, ``analysis/metric_values.csv`` and ``analysis/timeseries.csv``.
   Missing or partial evidence is reported (stderr, ``_results.json``), never invented.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import traceback
import uuid
from collections import Counter, defaultdict

DIAGNOSTICS_FILE = "question_diagnostics.jsonl"
PRIMARY_METRIC = "macro_f1"
MAX_SEARCHES_DEFAULT = 4  # Search-o1 MAX_SEARCHES; the run header records the value used
USAGE_KEYS = ("llm_calls", "generated_tokens", "prompt_tokens", "retrieval_calls", "passages")
# Budget dimension -> BudgetLimits field (limits are recorded from ctx.limits at run time).
LIMIT_FIELDS = {
    "llm_calls": "max_llm_calls",
    "generated_tokens": "max_generated_tokens",
    "retrieval_calls": "max_retrieval_calls",
    "passages": "max_passages_total",
}


def build_arg_parser(default_results_dir: str | None) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Write _results.json and analysis/*.csv from an evaluation results dir",
        allow_abbrev=False,
    )
    parser.add_argument(
        "--results_dir",
        type=str,
        default=default_results_dir,
        help="Directory to write _results.json and analysis/ CSVs (the evaluator's "
        "--results_dir, holding metrics.json, correct.json and predictions.jsonl)",
    )
    return parser


# ---------------------------------------------------------------------------------------
# Phase 1: per-question diagnostics during evaluation (import mode)
# ---------------------------------------------------------------------------------------


class QuestionDiagnostics:
    """Streams one JSON line per finished question to the evaluator's results dir.

    The file is opened (truncated) at the first record of this process and flushed after
    every line, because the evaluator ends with ``os._exit`` (no atexit, no buffer flush).
    Failures are printed with a traceback to stderr (the evaluator's stderr.log) and
    counted; they never change a question's answer. Phase 2 reports the resulting
    coverage gap explicitly.
    """

    def __init__(self) -> None:
        self.results_dir: str | None = None
        self.path: str | None = None
        self.handle = None
        self.disabled_reason: str | None = None
        self.completed = 0
        self.write_errors = 0
        self.run_token = f"{os.getpid()}-{uuid.uuid4().hex[:8]}"

    def _open(self, header: dict) -> None:
        args, _ = build_arg_parser(None).parse_known_args(sys.argv[1:])
        if not args.results_dir:
            self.disabled_reason = "no --results_dir in the evaluator command line"
            print(f"[analysis] question diagnostics disabled: {self.disabled_reason}",
                  file=sys.stderr, flush=True)
            return
        self.results_dir = os.path.abspath(args.results_dir)
        analysis_dir = os.path.join(self.results_dir, "analysis")
        os.makedirs(analysis_dir, exist_ok=True)
        self.path = os.path.join(analysis_dir, DIAGNOSTICS_FILE)
        self.handle = open(self.path, "w", encoding="utf-8")
        self._write({"kind": "header", "run_token": self.run_token, **header})

    def _write(self, row: dict) -> None:
        self.handle.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")
        self.handle.flush()

    def record(self, row: dict, header_fn) -> None:
        """Append one question row; ``header_fn()`` supplies the run header on first use."""
        try:
            if self.handle is None and self.disabled_reason is None:
                self._open(header_fn())
            self.completed += 1
            if self.handle is None:
                return
            self._write({"kind": "question", "run_token": self.run_token,
                         "completion_index": self.completed, **row})
        except Exception:  # noqa: BLE001 - reported, and must not change the answer
            self.write_errors += 1
            print(f"[analysis] question diagnostics write failed (#{self.write_errors}) "
                  f"for qid={row.get('qid')}:\n{traceback.format_exc()}",
                  file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------
# Phase 2: _results.json and CSVs after evaluation
# ---------------------------------------------------------------------------------------


def _read_json(path: str) -> dict:
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def _read_jsonl(path: str) -> list[dict]:
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _finite(value) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _numbers(values) -> list[float]:
    """Finite numeric values; booleans count as 1/0, None and NaN are dropped."""
    return [float(v) for v in values if isinstance(v, bool) or _finite(v)]


def _mean(values) -> float | None:
    values = _numbers(values)
    return sum(values) / len(values) if values else None


def _std_err(values) -> float | None:
    values = _numbers(values)
    n = len(values)
    if n < 2:
        return None
    mu = sum(values) / n
    return math.sqrt(sum((v - mu) ** 2 for v in values) / (n - 1) / n)


def _quantile(values, q: float) -> float | None:
    values = sorted(_numbers(values))
    if not values:
        return None
    pos = q * (len(values) - 1)
    lo, hi = math.floor(pos), math.ceil(pos)
    return values[lo] + (values[hi] - values[lo]) * (pos - lo)


class MetricSink:
    def __init__(self) -> None:
        self.values: dict[str, float] = {}
        self.unavailable: list[str] = []

    def put(self, name: str, value) -> None:
        if isinstance(value, bool):
            value = int(value)
        if _finite(value):
            self.values[name] = float(value)
        else:
            self.unavailable.append(name)


def _prediction_metrics(sink: MetricSink, predictions: list[dict]) -> None:
    """Uncertainty, efficiency, latency and failure metrics from predictions.jsonl."""
    by_dataset: dict[str, list[dict]] = defaultdict(list)
    for row in predictions:
        by_dataset[row["dataset"]].append(row)
    se_sq = []
    for name, rows in sorted(by_dataset.items()):
        f1s = [r["f1"] for r in rows]
        se = _std_err(f1s)
        sink.put(f"{name}_n", len(rows))
        sink.put(f"{name}_f1_se", se)
        se_sq.append(se * se if se is not None else None)
        for key in USAGE_KEYS:
            sink.put(f"{name}_avg_{key}", _mean((r.get("usage") or {}).get(key) for r in rows))
        sink.put(f"{name}_mean_seconds", _mean(r.get("seconds") for r in rows))
        sink.put(f"{name}_empty_answer_rate", _mean(not (r.get("answer") or "") for r in rows))
    if by_dataset and all(v is not None for v in se_sq):
        macro_se = math.sqrt(sum(se_sq)) / len(se_sq)
        sink.put("macro_f1_se", macro_se)
    sink.put("micro_f1_se", _std_err(r["f1"] for r in predictions))
    seconds = [r.get("seconds") for r in predictions]
    sink.put("mean_seconds_per_question", _mean(seconds))
    sink.put("median_seconds_per_question", _quantile(seconds, 0.5))
    sink.put("p95_seconds_per_question", _quantile(seconds, 0.95))
    sink.put("max_seconds_per_question", _quantile(seconds, 1.0))
    sink.put("empty_answer_rate", _mean(not (r.get("answer") or "") for r in predictions))
    sink.put("mean_answer_words", _mean(len((r.get("answer") or "").split()) for r in predictions))
    sink.put("rejected_call_rate",
             _mean(((r.get("usage") or {}).get("rejected_calls") or 0) > 0 for r in predictions))
    errors = Counter((r.get("error") or "").split(":")[0] for r in predictions if r.get("error"))
    sink.put("n_errors", sum(errors.values()))
    for kind in ("QuestionTimeout", "PhaseTimeout"):
        sink.put(f"n_errors_{kind}", errors.get(kind, 0))
    sink.put("n_errors_exception", sum(v for k, v in errors.items()
                                       if k not in ("QuestionTimeout", "PhaseTimeout")))


def _diagnostic_metrics(sink: MetricSink, diags: list[dict], f1_by_qid: dict,
                        limits: dict, usage_by_qid: dict) -> None:
    """Search-o1 mechanism diagnostics aggregated from the per-question sidecar."""
    n = len(diags)
    if not n:
        return

    def rate(pred) -> float:
        return sum(bool(pred(d)) for d in diags) / n

    def avg(key) -> float | None:
        return _mean(d.get(key) for d in diags)

    for key in ("n_segments", "n_length_segments", "n_searches", "n_search_rejected",
                "n_refine_no_info", "refine_chars", "n_agent_steps", "wall_seconds"):
        sink.put(f"diag_avg_{key}", avg(key))
    sink.put("diag_rate_any_search", rate(lambda d: d.get("n_searches")))
    sink.put("diag_rate_search_cap_reached",
             rate(lambda d: (d.get("n_searches") or 0) >= MAX_SEARCHES_DEFAULT))
    sink.put("diag_rate_search_rejected", rate(lambda d: d.get("n_search_rejected")))
    sink.put("diag_rate_length_segment", rate(lambda d: d.get("n_length_segments")))
    sink.put("diag_rate_final_budget_exceeded", rate(lambda d: d.get("final_budget_exceeded")))
    sink.put("diag_rate_cancelled", rate(lambda d: d.get("outcome") not in (None, "returned")))
    total_searches = sum(d.get("n_searches") or 0 for d in diags)
    sink.put("diag_refine_no_info_frac",
             sum(d.get("n_refine_no_info") or 0 for d in diags) / total_searches
             if total_searches else None)

    for reason, count in sorted(Counter(d.get("stop_reason", "unknown") for d in diags).items()):
        rows = [d for d in diags if d.get("stop_reason", "unknown") == reason]
        sink.put(f"diag_stop_reason_{reason}_rate", count / n)
        sink.put(f"diag_stop_reason_{reason}_f1", _mean(f1_by_qid.get(d["qid"]) for d in rows))
    for source, count in sorted(Counter(d.get("answer_source", "none") for d in diags).items()):
        rows = [d for d in diags if d.get("answer_source", "none") == source]
        sink.put(f"diag_answer_source_{source}_rate", count / n)
        sink.put(f"diag_answer_source_{source}_f1", _mean(f1_by_qid.get(d["qid"]) for d in rows))
    for searches, count in sorted(Counter(d.get("n_searches") or 0 for d in diags).items()):
        rows = [d for d in diags if (d.get("n_searches") or 0) == searches]
        sink.put(f"diag_searches_{searches}_rate", count / n)
        sink.put(f"diag_searches_{searches}_f1", _mean(f1_by_qid.get(d["qid"]) for d in rows))

    for dim, field in LIMIT_FIELDS.items():
        limit = limits.get(field)
        if not _finite(limit):
            sink.unavailable.append(f"budget_hit_rate_{dim}")
            continue
        sink.put(f"budget_hit_rate_{dim}", _mean(
            (usage_by_qid.get(d["qid"]) or {}).get(dim, 0) >= limit for d in diags))


def _timeseries(diags: list[dict], f1_by_qid: dict, em_by_qid: dict,
                usage_by_qid: dict) -> list[tuple[str, int, float]]:
    """Per-question series in completion order and per-agent-step aggregates."""
    rows: list[tuple[str, int, float]] = []

    def add(series: str, step: int, value) -> None:
        if isinstance(value, bool):
            value = int(value)
        if _finite(value):
            rows.append((series, step, float(value)))

    running, count = 0.0, 0
    for d in sorted(diags, key=lambda d: d["completion_index"]):
        step, qid = d["completion_index"], d["qid"]
        f1 = f1_by_qid.get(qid)
        add("question_f1", step, f1)
        add("question_em", step, em_by_qid.get(qid))
        if _finite(f1):
            running, count = running + f1, count + 1
            add("cumulative_mean_f1", step, running / count)
        usage = usage_by_qid.get(qid) or d.get("usage") or {}
        for key in USAGE_KEYS:
            add(f"question_{key}", step, usage.get(key))
        for key in ("n_segments", "n_length_segments", "n_searches", "n_search_rejected",
                    "n_refine_no_info", "n_agent_steps", "wall_seconds"):
            add(f"question_{key}", step, d.get(key))
        add("question_answer_from_reasoning", step, d.get("answer_source") == "reasoning")

    by_step: dict[int, list[dict]] = defaultdict(list)
    for d in diags:
        for index, s in enumerate(d.get("steps") or [], start=1):
            by_step[index].append(s)
    n = len(diags)
    for index in sorted(by_step):
        steps = by_step[index]
        add("agent_step_active_fraction", index, len(steps) / n if n else None)
        for kind in ("search", "refine", "answer", "final", "other"):
            add(f"agent_step_{kind}_fraction", index,
                sum(s.get("kind") == kind for s in steps) / len(steps))
        add("agent_step_length_fraction", index,
            sum(s.get("finish_reason") == "length" for s in steps) / len(steps))
        add("agent_step_mean_prompt_tokens", index, _mean(s.get("prompt_tokens") for s in steps))
        add("agent_step_mean_generated_tokens", index, _mean(s.get("gen_tokens") for s in steps))
    return rows


def _write_csv(path: str, header: list[str], rows: list[list]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_analysis(results_dir: str, program_dir: str) -> int:
    """Phase 2. Raises on unreadable evaluator outputs or CSV-writing errors."""
    results_dir = os.path.abspath(results_dir)
    analysis_dir = os.path.join(results_dir, "analysis")
    os.makedirs(analysis_dir, exist_ok=True)
    metrics = _read_json(os.path.join(results_dir, "metrics.json"))
    correct = bool(_read_json(os.path.join(results_dir, "correct.json")).get("correct"))
    missing: list[str] = []
    evaluator_error = metrics.get("error")

    predictions_path = os.path.join(results_dir, "predictions.jsonl")
    predictions = _read_jsonl(predictions_path) if os.path.exists(predictions_path) else []
    if not predictions:
        missing.append("predictions.jsonl (absent or empty)")

    diag_path = os.path.join(analysis_dir, DIAGNOSTICS_FILE)
    header, diags = {}, []
    if os.path.exists(diag_path):
        lines = _read_jsonl(diag_path)
        header = next((r for r in lines if r.get("kind") == "header"), {})
        diags = [r for r in lines if r.get("kind") == "question"
                 and r.get("run_token") == header.get("run_token")]
    else:
        missing.append(f"analysis/{DIAGNOSTICS_FILE} (not written during evaluation)")

    f1_by_qid = {r["qid"]: r.get("f1") for r in predictions}
    em_by_qid = {r["qid"]: r.get("em") for r in predictions}
    usage_by_qid = {r["qid"]: r.get("usage") or {} for r in predictions}
    pred_qids = set(f1_by_qid)
    diag_qids = {d["qid"] for d in diags}
    coverage = len(diag_qids & pred_qids) / len(pred_qids) if pred_qids else 0.0
    if predictions and diags and coverage < 1.0:
        missing.append(f"question diagnostics cover {len(diag_qids & pred_qids)}/"
                       f"{len(pred_qids)} questions")
    diags = [d for d in diags if d["qid"] in pred_qids] if pred_qids else diags

    sink = MetricSink()
    combined_score = metrics.get("combined_score")
    sink.put(PRIMARY_METRIC, (metrics.get("public") or {}).get("macro_f1", combined_score))
    sink.put("combined_score", combined_score)
    sink.put("correct", correct)
    for key, value in sorted((metrics.get("public") or {}).items()):
        if key != PRIMARY_METRIC:
            sink.put(key, value)
    if predictions:
        _prediction_metrics(sink, predictions)
    sink.put("diagnostics_coverage", coverage)
    _diagnostic_metrics(sink, diags, f1_by_qid, header.get("limits") or {}, usage_by_qid)
    series = _timeseries(diags, f1_by_qid, em_by_qid, usage_by_qid)

    primary_value = sink.values.get(PRIMARY_METRIC)
    overall_pass = bool(correct and primary_value is not None and evaluator_error is None)
    env = os.environ
    evaluation_id = env.get("EVALUATION_ID") or f"eval-{uuid.uuid4().hex[:12]}"
    variant_id = env.get("VARIANT_ID") or "baseline_search_o1"

    results = {
        "evaluation_id": evaluation_id,
        "variant_id": variant_id,
        "correct": correct,
        "combined_score": combined_score,
        "overall_pass": overall_pass,
        "primary_metric_name": PRIMARY_METRIC,
        "primary_metric_value": primary_value,
        "evaluator_error": evaluator_error,
        "seed": None,
        "seed_note": "The program has no --seed; seeding is evaluator-owned (BASE_SEED, not "
                     "exposed to the program). Per-question ctx.seed values are recorded in "
                     f"analysis/{DIAGNOSTICS_FILE}.",
        "method_config": header.get("config"),
        "budget_limits": header.get("limits"),
        "n_predictions": len(predictions),
        "n_question_diagnostics": len(diags),
        "diagnostics_coverage": coverage,
        "diagnostics_write_errors_note": "see stderr.log lines starting with '[analysis]'",
        "timeseries_step_basis": "question completion order (agent_step_* series: agent "
                                 "step index within a question)",
        "missing_evidence": missing,
        "unavailable_metrics": sorted(set(sink.unavailable)),
        "metrics": sink.values,
    }
    with open(os.path.join(results_dir, "_results.json"), "w", encoding="utf-8") as handle:
        json.dump(results, handle, indent=2, sort_keys=True)

    _write_csv(
        os.path.join(analysis_dir, "run_summary.csv"),
        ["evaluation_id", "variant_id", "variant_kind", "base_program", "agent_name",
         "correct", "combined_score", "overall_pass", "primary_metric_name",
         "primary_metric_value", "program_dir", "results_dir"],
        [[evaluation_id, variant_id, env.get("VARIANT_KIND") or "baseline",
          env.get("BASE_PROGRAM") or "reference", env.get("AGENT_NAME") or "unknown",
          correct, combined_score, overall_pass, PRIMARY_METRIC, primary_value,
          os.path.abspath(program_dir), results_dir]],
    )
    _write_csv(
        os.path.join(analysis_dir, "metric_values.csv"),
        ["evaluation_id", "variant_id", "metric_name", "metric_value", "is_primary_metric"],
        [[evaluation_id, variant_id, name, value, name == PRIMARY_METRIC]
         for name, value in sink.values.items()],
    )
    _write_csv(
        os.path.join(analysis_dir, "timeseries.csv"),
        ["evaluation_id", "variant_id", "series_name", "step", "value"],
        [[evaluation_id, variant_id, name, step, value] for name, step, value in series],
    )

    for item in missing:
        print(f"[analysis] missing evidence: {item}", file=sys.stderr, flush=True)
    if evaluator_error is not None:
        print(f"[analysis] evaluator reported an error: {evaluator_error}", file=sys.stderr,
              flush=True)
        return 1
    print(f"[analysis] wrote _results.json and analysis/*.csv to {results_dir} "
          f"({len(sink.values)} metrics, {len(series)} timeseries rows, "
          f"diagnostics coverage {coverage:.3f})", flush=True)
    return 0


def main(default_results_dir: str, program_dir: str, argv=None) -> int:
    args = build_arg_parser(default_results_dir).parse_args(argv)
    os.makedirs(args.results_dir, exist_ok=True)
    return write_analysis(args.results_dir, program_dir)

