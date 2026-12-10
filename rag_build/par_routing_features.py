"""Fit deterministic, paired-gain routing policies using only pre-review inputs."""

from __future__ import annotations

import math
from statistics import fmean, pstdev

import numpy as np

from par_budget_study import evidence_for, normalize

FEATURES = (
    "mean_answer_logprob", "min_answer_logprob", "last_answer_logprob", "sd_answer_logprob",
    "answer_tokens", "question_words", "forced", "llm_calls_used", "retrieval_calls_used",
    "log_input_tokens_used", "log_output_tokens_used", "unique_passages", "unique_titles",
    "best_question_token_coverage", "answer_unmatched",
)
POLICY_TARGETS = {
    "predicted_error": ("first_f1_error", FEATURES),
    "predicted_gain": ("review_delta_f1", FEATURES[:-1]),
    "predicted_gain_lexical": ("review_delta_f1", FEATURES),
}
ALPHA = 10.0


def features(record: dict) -> dict:
    answer_scores = [row["logprob"] for row in record["answer_token_scores"]]
    if not answer_scores:
        raise ValueError(f"{record['qid']}: pre-review route requires native answer-token log probabilities")
    usage = record["usage"]
    passages = {row["pid"]: row for row in record["passages"]}
    question = normalize(record["question"]).split()
    content_words = set(question) - {"what", "which", "who", "when", "where", "how", "is", "in", "of", "for"}
    coverage = [len(content_words.intersection(normalize(f"{p['title']} {p['text']}").split()))
                for p in passages.values()]
    values = (
        fmean(answer_scores), min(answer_scores), answer_scores[-1], pstdev(answer_scores),
        len(answer_scores), len(question), int(record["forced"]), usage["llm_calls"], usage["retrieval_calls"],
        math.log1p(usage["prompt_tokens"]), math.log1p(usage["generated_tokens"]),
        len(passages), len({p["title"] for p in passages.values()}),
        max(coverage, default=0) / max(1, len(content_words)),
        int(not evidence_for(record).grounded(record["answer"])),
    )
    return dict(zip(FEATURES, values, strict=True))


def fit_rows(features_by_qid: dict, targets: dict) -> dict:
    ids = sorted(features_by_qid)
    fitted = {}
    for policy, (target, columns) in POLICY_TARGETS.items():
        x = np.asarray([[features_by_qid[qid][key] for key in columns] for qid in ids], dtype=float)
        y = np.asarray([targets[target][qid] for qid in ids])
        mean, scale = x.mean(axis=0), x.std(axis=0)
        scale[scale == 0] = 1
        centered = (x - mean) / scale
        coefficients = np.linalg.solve(centered.T @ centered + ALPHA * np.eye(len(columns)),
                                       centered.T @ (y - y.mean()))
        fitted[policy] = {"target": target, "features": list(columns), "feature_mean": mean.tolist(),
                          "feature_scale": scale.tolist(), "coefficients": coefficients.tolist(),
                          "intercept": float(y.mean())}
    return fitted


def score(row: dict, model: dict) -> float:
    linear_part = sum(weight * (row[key] - mean) / scale for key, mean, scale, weight in zip(
        model["features"], model["feature_mean"], model["feature_scale"], model["coefficients"], strict=True,
    ))
    return model["intercept"] + linear_part
