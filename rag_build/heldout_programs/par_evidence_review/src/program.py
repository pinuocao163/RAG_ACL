"""PAR with a fresh answer review over the passages seen before and after the probe."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from provenance import ProvenanceTracker, normalize
from rag_env import BudgetExceeded, Passage, QuestionContext

MAX_SEARCHES = 6
TOP_K = 3
STEP_MAX_TOKENS = 384
ANSWER_MAX_TOKENS = 32

# --- PAR switches
REVIEW_ROUNDS = 2
REVIEW_FORCED = True
EVIDENCE_PROBE = True
REVIEW_STEPS = 2  # agent steps granted per review turn (e.g. one search, then an answer)

INSTRUCTION = (
    "Answer the given question. Reason step by step about what you know and what you still "
    "need. Whenever you lack some knowledge, call a search engine with <search> query "
    "</search>; it returns the top Wikipedia passages between <information> and "
    "</information>. You can search as many times as you want. When no further external "
    "knowledge is needed, give the final answer inside <answer> and </answer> without "
    "explanation, using as few words as possible, for example <answer> Beijing </answer>.\n"
    "Question: {question}\n"
)
NOTE = (
    'Note: the answer "{answer}" does not appear in any retrieved document, so it is not '
    "verified yet. Search to verify it, or answer from the documents."
)
NOTE_EVIDENCE = (
    'Note: the answer "{answer}" does not appear in any document retrieved before. The documents '
    "above were retrieved for the question together with this answer. Check whether they support "
    "it; search again if needed, or answer from the documents."
)

REVIEW_INSTRUCTION = (
    "Answer the question using the evidence below. Give only a short answer. "
    "If the evidence is insufficient, write UNKNOWN."
)

class ShownEvidence(ProvenanceTracker):
    def __init__(self, question: str) -> None:
        super().__init__(question)
        self.passages: dict[int, Passage] = {}

    def add_passages(self, passages: list[Passage]) -> None:
        for passage in passages:
            self.passages.setdefault(passage.pid, passage)
        super().add_passages(passages)


@dataclass(frozen=True)
class FirstAnswer:
    prompt: str
    answer: str
    forced: bool
    tracker: ShownEvidence
    passages: tuple[Passage, ...]


@dataclass(frozen=True)
class Review:
    proposal: str
    selected: str


def format_passages(passages) -> str:
    return "\n".join(f"Doc {i + 1}{p.format()}" for i, p in enumerate(passages))


async def force_answer(ctx: QuestionContext, prompt: str) -> str:
    try:
        outputs = await ctx.generate(
            prompt=prompt + "\nI must give my final answer now. <answer>",
            max_tokens=ANSWER_MAX_TOKENS,
            stop=["</answer>"],
        )
    except BudgetExceeded:
        return ""
    return outputs[0].text.strip()


def review_fits(ctx: QuestionContext) -> bool:
    """A review turn needs one probe retrieval, REVIEW_STEPS agent steps and a forced answer."""
    rem = ctx.remaining()
    return (rem["llm_calls"] >= REVIEW_STEPS + 1
            and rem["generated_tokens"] >= STEP_MAX_TOKENS + ANSWER_MAX_TOKENS
            and (not EVIDENCE_PROBE or (rem["retrieval_calls"] >= 1 and rem["passages"] >= TOP_K)))


def select(answers: list[str], tracker: ProvenanceTracker) -> str:
    answers = [a for a in answers if a.strip()]
    if not answers:
        return ""
    for answer in reversed(answers):
        if tracker.grounded(answer):
            return answer
    counts = Counter(normalize(a) for a in answers)
    best = max(counts.values())
    return next(a for a in answers if counts[normalize(a)] == best)


async def run_agent(ctx: QuestionContext, prompt: str, steps: int, tracker: ProvenanceTracker):
    """The seed loop for at most ``steps`` LLM steps. Returns (prompt, answer, forced)."""
    for _ in range(steps):
        try:
            outputs = await ctx.generate(
                prompt=prompt, max_tokens=STEP_MAX_TOKENS, stop=["</search>", "</answer>"]
            )
        except BudgetExceeded:
            return prompt, await force_answer(ctx, prompt), True
        step = outputs[0].text
        if outputs[0].finish_reason == "stop" and "<answer>" in step:
            prompt += step + "</answer>\n"
            return prompt, step.split("<answer>")[-1].strip(), False
        if "<search>" in step:
            query = step.split("<search>")[-1].strip()
            prompt += step + "</search>\n"
            if not query:
                continue
            try:
                passages = await ctx.retrieve(query, k=TOP_K)
            except BudgetExceeded:
                return prompt, await force_answer(ctx, prompt), True
            ctx.log(f"search: {query}")
            tracker.add_passages(passages)
            prompt += f"<information>\n{format_passages(passages)}\n</information>\n"
            continue
        # Neither a search nor an answer: keep the text and ask for the answer directly.
        prompt += step
        break
    forced = await force_answer(ctx, prompt)
    return prompt + "\nI must give my final answer now. <answer>" + forced + "</answer>\n", forced, True


async def first_answer(ctx: QuestionContext) -> FirstAnswer:
    question = ctx.question.strip()
    tracker = ShownEvidence(question)
    prompt = ctx.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(question=question)}],
        enable_thinking=False,
    )
    prompt, answer, forced = await run_agent(ctx, prompt, MAX_SEARCHES + 1, tracker)
    return FirstAnswer(prompt, answer, forced, tracker, tuple(tracker.passages.values()))


def eligible(ctx: QuestionContext, first: FirstAnswer) -> bool:
    return (bool(first.answer) and not first.tracker.grounded(first.answer)
            and (REVIEW_FORCED or not first.forced) and review_fits(ctx))


async def reference_review(ctx: QuestionContext, first: FirstAnswer) -> str:
    """Continue the original PAR policy from the shared first answer."""
    question = first.tracker.question
    prompt, answer, forced, tracker = first.prompt, first.answer, first.forced, first.tracker
    answers: list[str] = []
    reviews = 0
    while True:
        matched = bool(answer) and tracker.grounded(answer)
        ctx.log(f"answer: {answer}")
        ctx.log(f"answer_matched: {matched} forced={forced}")
        if answer:
            answers.append(answer)
        if (matched or not answer or reviews >= REVIEW_ROUNDS or (forced and not REVIEW_FORCED)
                or not review_fits(ctx)):
            break
        reviews += 1
        ctx.log(f"review_round: {reviews} forced={forced}")
        shown = ""
        note = NOTE.format(answer=answer)
        if EVIDENCE_PROBE:
            try:
                passages = await ctx.retrieve(f"{question} {answer}", k=TOP_K)
            except BudgetExceeded:
                passages = []
            if passages:
                tracker.add_passages(passages)
                shown = format_passages(passages) + "\n"
                note = NOTE_EVIDENCE.format(answer=answer)
        prompt += f"<information>\n{shown}{note}\n</information>\n"
        prompt, answer, forced = await run_agent(ctx, prompt, REVIEW_STEPS, tracker)
    final = select(answers, tracker)
    ctx.log(f"final: {final!r} matched={bool(final) and tracker.grounded(final)} reviews={reviews}")
    return final


async def retrieve_probe(ctx: QuestionContext, first: FirstAnswer, *, include_answer: bool) -> list[Passage]:
    question = first.tracker.question
    query = f"{question} {first.answer}" if include_answer else question
    try:
        return await ctx.retrieve(query, k=TOP_K)
    except BudgetExceeded:
        return []


async def review_evidence(
    ctx: QuestionContext, first: FirstAnswer, probe: list[Passage], *, show_answer: bool,
) -> Review:
    if not probe:
        return Review("", first.answer)

    question = first.tracker.question
    evidence = ShownEvidence(question)
    evidence.add_passages(list(first.passages))
    evidence.add_passages(probe)
    documents = format_passages(evidence.passages.values())
    content = f"{REVIEW_INSTRUCTION}\nQuestion: {question}\n<information>\n{documents}\n</information>"
    if show_answer:
        content += f"\nEarlier answer (unverified): {first.answer}"
    prompt = ctx.apply_chat_template([{"role": "user", "content": content}], enable_thinking=False)
    proposal = await force_answer(ctx, prompt)
    normalized = normalize(proposal)
    if normalized and normalized != "unknown" and evidence.grounded(proposal):
        return Review(proposal, proposal)
    return Review(proposal, first.answer)


async def solve(ctx: QuestionContext) -> str:
    first = await first_answer(ctx)
    ctx.log(f"answer: {first.answer}")
    ctx.log(f"answer_matched: {bool(first.answer) and first.tracker.grounded(first.answer)} forced={first.forced}")
    if not eligible(ctx, first):
        return first.answer
    ctx.log(f"review_round: 1 forced={first.forced}")
    probe = await retrieve_probe(ctx, first, include_answer=True)
    review = await review_evidence(ctx, first, probe, show_answer=False)
    ctx.log(f"review_proposal: {review.proposal}")
    ctx.log(f"final: {review.selected!r}")
    return review.selected
