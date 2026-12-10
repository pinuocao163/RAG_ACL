"""Distinguish a lexical match from its availability in an answer-free search."""

from par_budget_study import PROBE_K, evidence_for, normalize


def match_source(record: dict) -> str:
    """Classify the lexical match using the ordered queries and displayed passages."""
    answer = record["answer"]
    normalized = normalize(answer)
    if not normalized or normalized in {"yes", "no"}:
        return "matcher_exception"
    queries = [line.removeprefix("search: ") for line in record["trace"] if line.startswith("search: ")]
    shown = record["passages"]
    if len(queries) != record["usage"]["retrieval_calls"] or len(shown) != PROBE_K * len(queries):
        raise ValueError(f"{record['qid']}: cannot recover the exact displayed passages for each query")
    if not evidence_for(record).grounded(answer):
        return "unmatched"
    phrase = f" {normalized} "
    answer_free = []
    for index, query in enumerate(queries):
        if phrase not in f" {normalize(query)} ":
            answer_free.extend(shown[index * PROBE_K:(index + 1) * PROBE_K])
    if evidence_for({**record, "passages": answer_free}).grounded(answer):
        return "question_or_answer_free_query"
    return "answer_bearing_queries_only"
