"""Within-run effect of answer review, with the exact counterfactual.

Answer review acts only after an agent's first answer, and everything before that answer is the
unreviewed agent's policy. Inside one run, the first answer is therefore exactly what the
no-review version would have returned on the same trajectory. The per-question difference
F1(final) - F1(first) thus measures what review added, free of the run-to-run variation of
batched decoding.

This script reports the macro difference with a dataset-stratified bootstrap CI over questions
(10k draws), plus the review rate and the EM fixes/breaks.

    OPENBLAS_NUM_THREADS=1 python within_run_effects.py [--out within_run_effects.json] run_dir[:review_field] ...

`review_field` is the diagnostics field that marks a reviewed question. When it is omitted,
reviews are read from the `review_round:` trace lines.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

import make_revision_tables as T

HERE = Path(__file__).resolve().parent
_SCORING = next(p for p in (HERE / "heldout_task/rag_env/scoring.py",
                            HERE.parent / "evaluator/rag_env/scoring.py") if p.is_file())
_spec = importlib.util.spec_from_file_location("scoring", _SCORING)
_scoring = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_scoring)


def effect(run_dir: Path, review_field: str | None, rng: np.random.RandomState) -> dict:
    preds = {}
    for line in (run_dir / "predictions.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        preds[row["qid"]] = row
    traces = {}
    for line in (run_dir / "traces.jsonl").open(encoding="utf-8"):
        row = json.loads(line)
        traces[row["qid"]] = row.get("trace") or []
    diags = T.Run(run_dir).diags if review_field else {}
    by_ds: dict[str, list[float]] = defaultdict(list)
    first_by_ds: dict[str, list[float]] = defaultdict(list)
    reviewed = fixed = broken = 0
    for qid, p in sorted(preds.items()):
        trace = traces.get(qid, [])
        answers = [l[len("answer: "):] for l in trace if l.startswith("answer: ")]
        if review_field:
            was_reviewed = (diags.get(qid, {}).get(review_field) or 0) > 0
        else:
            was_reviewed = any(l.startswith("review_round: ") for l in trace)
        gold, final = p["golden_answers"], p["answer"] or ""
        first = answers[0] if (answers and was_reviewed) else final
        f0, f1 = _scoring.token_f1(first, gold), _scoring.token_f1(final, gold)
        by_ds[p["dataset"]].append(f1 - f0)
        first_by_ds[p["dataset"]].append(f0)
        if was_reviewed:
            reviewed += 1
            e0, e1 = _scoring.exact_match(first, gold), _scoring.exact_match(final, gold)
            fixed += e0 < e1
            broken += e0 > e1
    order = [d for d in T.DATASETS if d in by_ds]
    boot = np.zeros(T.N_BOOT)
    for d in order:
        values = np.array(by_ds[d])
        boot += values[T.resample(rng, len(values))].mean(axis=1)
    boot /= len(order)
    delta = float(np.mean([np.mean(by_ds[d]) for d in order]))
    return {"first_pass_macro_f1": float(np.mean([np.mean(first_by_ds[d]) for d in order])),
            "delta": delta, "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
            "reviewed": reviewed / len(preds), "fixed": fixed, "broken": broken}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    rng = np.random.RandomState(0)
    out = {}
    for spec in args.runs:
        path, _, field = spec.partition(":")
        out[path] = effect(Path(path), field or None, rng)
        r = out[path]
        print(f"{path:45s} first {100 * r['first_pass_macro_f1']:.2f}  review effect {100 * r['delta']:+.2f} "
              f"[{100 * r['ci95'][0]:+.2f}, {100 * r['ci95'][1]:+.2f}]  reviewed {r['reviewed']:.1%}  "
              f"fix/break {r['fixed']}/{r['broken']}")
    if args.out:
        Path(args.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
