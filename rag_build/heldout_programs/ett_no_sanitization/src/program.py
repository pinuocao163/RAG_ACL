"""Epistemic Taint Tracking (ETT) on top of the seed Search-R1-style agent (Qwen3-8B).

The seed agent reasons in plain text, issues ``<search> query </search>`` to retrieve the
top-3 wiki passages (returned inside ``<information>``), and finishes with
``<answer> ... </answer>``. ETT adds a deterministic information-flow (provenance) tracker
to the agent's working memory:

* Every salient span in model text (capitalized entity spans, 3-4 digit years/numbers,
  quoted strings) is labelled *grounded* if it occurs in the question or in any retrieved
  passage, otherwise *tainted* (it can only come from the model's parametric memory).
* Query sink: a search query carrying tainted spans is additionally issued in a
  de-tainted form (tainted spans removed) in the same batched retrieval call, so the
  evidence gathered does not merely echo the guess (confirmation-biased retrieval).
* Answer sink: a tainted final answer is not accepted at once; the agent receives a
  sanitization observation and may search again (up to SANITIZE_ROUNDS rounds). Final
  selection prefers grounded answers and falls back to the most frequent (first) answer.
* Working-memory notes: after reasoning that asserts tainted spans, an ``[Unverified: ...]``
  note is appended to the observation.

Prompt, TOP_K and token limits are identical to the seed so taint tracking is the only
change.

Retrieval-Lineage Taint Propagation (this program) extends ETT against *retrieval
laundering*: the model guesses a bridge entity B from memory, searches for B, and B's own
page then makes B (and the answer read from it) look grounded although no retrieved text
links B to the question.

* Lineage: every retrieved passage inherits the taint of the query that retrieved it. Query
  taint is computed against the *clean* corpus (question + clean-lineage passages), so a
  span grounded only in tainted-lineage passages is itself tainted (laundered).
* Redemption: a deterministic fixpoint promotes a tainted passage to clean once each of its
  parent spans co-occurs, in some retrieved passage, with a clean anchor (a question anchor
  or the title of a clean passage).
* Answers are ``verified`` (in clean text), ``laundered`` (only in tainted-lineage text) or
  ``tainted`` (nowhere). Answers copied from the question (yes/no, comparison options) are
  verified only when every question anchor occurs in some retrieved passage. A laundered
  answer triggers batched anchor+span link-probe retrievals (no LLM call); if they do not
  redeem it, the agent gets a link-specific observation. Final pick: latest answer of the
  highest tier (verified > laundered > tainted), ETT fallback within the tainted tier.
* ``LINEAGE_MODE = "off"`` treats every passage as clean, which recovers ETT exactly.

Provenance-Gated Variable Abstraction (this program) acts on taint inside the agent's own
working memory: the transcript is kept as raw segments and re-rendered before every LLM
call. Each span of model-authored text that the tracker labels tainted (in no retrieved
passage and not in the question) is shown as a numbered unbound variable
``[unverified #k]``; a side table keeps the raw value. A variable is bound monotonically
(every occurrence shows the concrete span again) once any retrieved passage grounds it.
Retrieved passages and the question are never altered; answers are stored raw, so
placeholders the model copies into an answer are resolved and placeholders in a query are
dropped. No extra LLM or retrieval calls. ``ABSTRACT_MODE``: "variable", "tag" (keep the
span and append " (unverified)": salience control) or "off" (the RLTP prompt byte-for-byte).

Confidence-Gated Variable Abstraction (this program) splits ungrounded claims by their
parametric confidence: the minimum token probability over the span's first generated
occurrence (logprobs=1 on the existing step calls; no extra LLM or retrieval calls).
Only ungrounded *and* unconfident spans (p < CONFIDENT_PROB, or unscored) become
``[unverified #k]`` variables; ungrounded but confident spans stay concrete and are named
in the RLTP ``[Unverified: ...]`` note. ``CONF_GATE_MODE``: "gate", "off" (cycle-6
behaviour, every tainted span is abstracted) or "invert" (abstract only confident spans;
falsification control).
"""

from __future__ import annotations

import math
import os
import re
import time
import unicodedata
from collections import Counter

import analysis_outputs

if __name__ == "__main__":
    # Post-hoc analysis mode: `python program.py --results_dir <evaluator results dir>`
    # writes _results.json and analysis/*.csv (see analysis_outputs). It runs before the
    # rag_env import so it needs neither GPUs nor torch/vLLM.
    _SRC_DIR = os.path.dirname(os.path.abspath(__file__))
    _PROGRAM_DIR = os.path.dirname(_SRC_DIR)
    if not os.path.exists(os.path.join(_PROGRAM_DIR, "program_spec.toml")):
        _PROGRAM_DIR = _SRC_DIR
    raise SystemExit(analysis_outputs.main(default_results_dir=_SRC_DIR,
                                           program_dir=_PROGRAM_DIR))

from rag_env import BudgetExceeded, QuestionContext

TOP_K = 3
STEP_MAX_TOKENS = 384
ANSWER_MAX_TOKENS = 32

# --- ETT switches (ablations: TAINT_QUERY_MODE="off", SANITIZE_ROUNDS=0, ANNOTATE_UNVERIFIED=False)
TAINT_QUERY_MODE = "dual"
SANITIZE_ROUNDS = 0  # held-out ablation of ETT: accept the first emitted answer
ANNOTATE_UNVERIFIED = True

# --- Lineage switches (ablation: LINEAGE_MODE="off" recovers ETT behaviour)
LINEAGE_MODE = "off"  # held-out ETT: every retrieved passage clean (recovers cycle-2 ETT)
LINK_PROBES = 2
STATUS_RANK = {"verified": 2, "laundered": 1, "tainted": 0}
REDEEM_MAX_ITERS = 5
MIN_TITLE_ANCHOR_CHARS = 4

# --- Variable abstraction switches (ablations: "tag" = salience control, "off" = RLTP prompt)
ABSTRACT_MODE = "off"  # ablation_no_variable_abstraction: RLTP prompt, ungrounded spans verbatim
MAX_VARIABLES = 6
VAR_TEMPLATE = "[unverified #{i}]"
TAG_SUFFIX = " (unverified)"

# --- Confidence gate (ablations: "off" = cycle-6 abstraction, "invert" = mask confident only)
CONF_GATE_MODE = "gate"
CONFIDENT_PROB = 0.5  # every token of the span emitted with probability >= 0.5
MAX_CONF_LOG = 8

MAX_LOOP_LLM_CALLS = 10  # 12 allowed: 1 reserved for force_answer, 1 spare
MAX_SHOWN_PASSAGES = TOP_K + 2
MAX_UNVERIFIED_NOTES = 4
MAX_PROMPT_TOKENS = 11000  # per-call limit is 12288; leave room for the step itself
GROUNDED_TOKEN_FRACTION = 0.8

INSTRUCTION = (
    "Answer the given question. Reason step by step about what you know and what you still "
    "need. Whenever you lack some knowledge, call a search engine with <search> query "
    "</search>; it returns the top Wikipedia passages between <information> and "
    "</information>. You can search as many times as you want. When no further external "
    "knowledge is needed, give the final answer inside <answer> and </answer> without "
    "explanation, using as few words as possible, for example <answer> Beijing </answer>.\n"
    "Question: {question}\n"
)

SEARCH_RE = re.compile(r"<search>(.*?)</search>", re.DOTALL)
ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL)


# ---------------------------------------------------------------------------------------
# Normalization
# ---------------------------------------------------------------------------------------

_QUOTE_MAP = str.maketrans(
    {
        "‘": "'", "’": "'", "‚": "'", "‛": "'", "′": "'",
        "“": '"', "”": '"', "„": '"', "‟": '"', "″": '"',
        "‐": "-", "‑": "-", "‒": "-", "–": "-", "—": "-",
        "―": "-", "−": "-",
    }
)
_NUMBER_WORDS = {
    "zero": "0", "one": "1", "two": "2", "three": "3", "four": "4", "five": "5", "six": "6",
    "seven": "7", "eight": "8", "nine": "9", "ten": "10", "eleven": "11", "twelve": "12",
    "thirteen": "13", "fourteen": "14", "fifteen": "15", "sixteen": "16",
    "seventeen": "17", "eighteen": "18", "nineteen": "19", "twenty": "20",
}
_ARTICLES = {"a", "an", "the"}
_FUNCTION_TOKENS = _ARTICLES | {
    "of", "in", "on", "at", "for", "to", "and", "or", "by", "with", "from", "is", "was",
    "are", "were", "de", "la", "le", "du", "da", "del", "der", "von", "van", "s",
}
_NUM_COMMA_RE = re.compile(r"(?<=\d),(?=\d{3}\b)")
_NON_WORD_RE = re.compile(r"[^\w\s]|_")


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", str(text).translate(_QUOTE_MAP))
    text = "".join(ch for ch in text if not unicodedata.combining(ch)).lower()
    text = _NUM_COMMA_RE.sub("", text)
    text = _NON_WORD_RE.sub(" ", text)
    tokens = [_NUMBER_WORDS.get(t, t) for t in text.split() if t not in _ARTICLES]
    return " ".join(tokens)


def content_tokens(normalized: str) -> list[str]:
    return [t for t in normalized.split() if t not in _FUNCTION_TOKENS]


# ---------------------------------------------------------------------------------------
# Span extraction
# ---------------------------------------------------------------------------------------

_SPAN_STOPLIST = {
    "the", "a", "an", "this", "that", "these", "those", "it", "its", "i", "we", "he", "she",
    "they", "you", "my", "our", "his", "her", "their", "however", "so", "therefore", "thus",
    "hence", "since", "based", "according", "let", "lets", "let's", "now", "next", "first",
    "second", "third", "then", "to", "in", "on", "at", "for", "from", "by", "with", "if",
    "but", "and", "or", "as", "after", "before", "also", "yes", "no", "not", "doc",
    "question", "answer", "wikipedia", "title", "information", "search", "step", "note",
    "unverified", "which", "what", "who", "whom", "whose", "when", "where", "why", "how",
    "there", "here", "both", "each", "one", "some", "many", "is", "was", "are", "were", "do",
    "does", "did", "while", "although", "because", "given", "okay", "ok", "alright", "wait",
    "hmm", "final", "looking", "assuming", "checking", "searching", "unfortunately",
    "additionally", "furthermore", "moreover", "finally", "instead", "otherwise", "perhaps",
    "maybe", "actually", "indeed", "still", "yet", "once", "upon", "of", "even", "only",
    "all", "any", "most", "more", "again", "sure", "great", "good", "to answer", "however,",
    "january", "february", "march", "april", "may", "june", "july", "august", "september",
    "october", "november", "december", "monday", "tuesday", "wednesday", "thursday",
    "friday", "saturday", "sunday", "from the", "in the", "the answer", "documents",
    "document", "passage", "passages", "retrieved", "result", "results", "found",
    "provided", "given the", "need", "find", "know", "we need", "i need", "is there",
}
_CONNECTORS = {"of", "the", "de", "von", "van", "and", "&", "la", "le", "du", "da", "del", "der"}
_WORD_RE = re.compile(r"[\w&][\w'’.\-&]*")
_NUMBER_SPAN_RE = re.compile(r"\b\d{1,3}(?:,\d{3})+\b|\b\d{3,4}\b")
_QUOTED_RE = re.compile(r"[\"“]([^\"“”\n]{2,80})[\"”]")


def _is_cap(word: str) -> bool:
    return word[:1].isupper()


def _clean_span(tokens: list[str]) -> str:
    while tokens and (tokens[0].lower() in _SPAN_STOPLIST or tokens[0].lower() in _CONNECTORS):
        tokens = tokens[1:]
    while tokens and tokens[-1].lower() in _CONNECTORS:
        tokens = tokens[:-1]
    if not tokens:
        return ""
    span = " ".join(tokens)
    if span.lower() in _SPAN_STOPLIST:
        return ""
    if len(tokens) == 1 and len(normalize(span).replace(" ", "")) < 3:
        return ""
    return span


def extract_spans(text: str) -> list[str]:
    """Salient spans: capitalized (multi-)token entity spans, years/numbers, quoted strings."""
    spans: list[str] = []
    words = [(m.group(0), m.start(), m.end()) for m in _WORD_RE.finditer(text)]
    current: list[str] = []
    pending: list[str] = []  # connectors seen after a capitalized word
    prev_end = None
    for word, start, end in words:
        gap = text[prev_end:start] if prev_end is not None else " "
        contiguous = prev_end is not None and gap.strip() == ""
        stripped = word.rstrip(".") if (word.count(".") == 1 and len(word) > 4) else word
        sentence_end = stripped != word
        stripped = re.sub(r"['\u2019]s$", "", stripped) or stripped
        if _is_cap(word) and not word[:1].isdigit():
            if current and contiguous:
                current.extend(pending)
                current.append(stripped)
            else:
                if current:
                    spans.append(_clean_span(current))
                current = [stripped]
            pending = []
        elif current and contiguous and word.lower() in _CONNECTORS and not pending:
            pending = [word]
        else:
            if current:
                spans.append(_clean_span(current))
            current, pending = [], []
        if sentence_end and current:
            spans.append(_clean_span(current))
            current, pending = [], []
        prev_end = end
    if current:
        spans.append(_clean_span(current))
    spans.extend(m.group(0) for m in _NUMBER_SPAN_RE.finditer(text))
    spans.extend(m.group(1).strip() for m in _QUOTED_RE.finditer(text))
    out, seen = [], set()
    for span in spans:
        key = normalize(span)
        if span and key and key not in seen and key not in _SPAN_STOPLIST:
            seen.add(key)
            out.append(span)
    return out


# ---------------------------------------------------------------------------------------
# Provenance labels
# ---------------------------------------------------------------------------------------


def is_grounded(span: str, grounded_text: str, passage_token_sets, question: str) -> bool:
    """A span is grounded if it is in the question or a retrieved passage (normalized)."""
    norm = normalize(span)
    if not norm or norm in ("yes", "no"):
        return True
    if f" {norm} " in grounded_text:
        return True
    toks = set(content_tokens(norm))
    if len(toks) >= 2:
        need = GROUNDED_TOKEN_FRACTION * len(toks)
        q_tokens = set(normalize(question).split())
        for token_set in [q_tokens, *passage_token_sets]:
            if len(toks & token_set) >= need:
                return True
    return False


def find_tainted_spans(text: str, grounded_text: str, question: str, passage_token_sets=()):
    return [
        span
        for span in extract_spans(text)
        if not is_grounded(span, grounded_text, passage_token_sets, question)
    ]


def detaint_query(query: str, tainted: list[str]) -> str:
    """Remove tainted spans; keep relation words and grounded entities (>=2 content tokens)."""
    clean = query
    for span in sorted(tainted, key=len, reverse=True):
        clean = re.sub(re.escape(span), " ", clean, flags=re.IGNORECASE)
    clean = re.sub(r"\(\s*\)|\"\s*\"", " ", clean)
    clean = re.sub(r"\s+([,?.;:])", r"\1", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" ,;:-'\"")
    if len(content_tokens(normalize(clean))) < 2:
        return ""
    if normalize(clean) == normalize(query):
        return ""
    return clean


class ProvenanceTracker:
    """Grounded corpus: the question plus every passage retrieved so far."""

    def __init__(self, question: str) -> None:
        self.question = question
        self.pieces = [normalize(question)]
        self.passage_token_sets: list[set] = []
        self.seen_pids: set = set()
        self.grounded_text = f" {self.pieces[0]} "

    def add_passages(self, passages) -> None:
        for p in passages:
            if p.pid in self.seen_pids:
                continue
            self.seen_pids.add(p.pid)
            norm = normalize(f"{p.title} {p.text}")
            self.pieces.append(norm)
            self.passage_token_sets.append(set(norm.split()))
        self.grounded_text = " | ".join([""] + self.pieces + [""])

    def tainted(self, text: str) -> list[str]:
        return find_tainted_spans(
            text, self.grounded_text, self.question, self.passage_token_sets
        )

    def grounded(self, span: str) -> bool:
        return is_grounded(span, self.grounded_text, self.passage_token_sets, self.question)


# ---------------------------------------------------------------------------------------
# Retrieval lineage
# ---------------------------------------------------------------------------------------

_ANCHOR_STOP = {
    "has", "have", "had", "can", "could", "would", "should", "will", "name", "list", "give",
    "tell", "identify", "during", "among", "between", "whats", "who s", "what s", "s",
}
_PAREN_RE = re.compile(r"\s*\([^)]*\)")
_YES_NO = {"yes", "no"}


def _is_anchor(norm: str) -> bool:
    if len(norm.replace(" ", "")) < 3 or norm in _SPAN_STOPLIST or norm in _ANCHOR_STOP:
        return False
    toks = content_tokens(norm)
    return any(t not in _SPAN_STOPLIST and t not in _ANCHOR_STOP for t in toks)


def question_anchors(question: str):
    """Question anchors (normalized, display): salient spans, else content-token bigrams."""
    anchors: dict = {}
    for span in extract_spans(question):
        norm = normalize(span)
        if _is_anchor(norm):
            anchors.setdefault(norm, span)
    if anchors:
        return list(anchors.items()), True
    toks = normalize(question).split()
    for a, b in zip(toks, toks[1:]):
        if all(
            t not in _FUNCTION_TOKENS and t not in _SPAN_STOPLIST and t not in _ANCHOR_STOP
            for t in (a, b)
        ):
            anchors.setdefault(f"{a} {b}", f"{a} {b}")
    return list(anchors.items()), False


def mentions(padded_text: str, token_set: set, phrase: str) -> bool:
    """Padded normalized substring; multi-token phrases also match on content tokens."""
    if not phrase:
        return False
    if f" {phrase} " in padded_text:
        return True
    toks = set(content_tokens(phrase))
    return len(toks) >= 2 and len(toks & token_set) >= GROUNDED_TOKEN_FRACTION * len(toks)


def _contains(outer: str, inner: str) -> bool:
    return f" {inner} " in f" {outer} "


class LineageTracker(ProvenanceTracker):
    """ETT corpus plus retrieval lineage: each passage is clean or tainted according to the
    query that retrieved it; tainted passages are redeemed by co-mention links to anchors."""

    def __init__(self, question: str) -> None:
        super().__init__(question)
        self.docs: dict = {}  # pid -> (padded normalized title+text, token set, title)
        self.lineage: dict = {}  # pid -> "clean" | "tainted"
        self.parent_sets: dict = {}  # pid -> list of parent-span tuples (one per query)
        self.redeemed: set = set()
        self.clean_pieces = [self.pieces[0]]
        self.clean_token_sets: list[set] = []
        self.clean_text = f" {self.pieces[0]} "
        self.q_anchors, self.span_anchored = question_anchors(question)
        self.anchors: dict = dict(self.q_anchors)  # normalized -> display
        self.linked: set = set()
        self.probed: set = set()
        self.norm_question = f" {self.pieces[0]} "

    def add_passages(self, passages, lineage: str = "clean", parent_spans=()) -> None:
        super().add_passages(passages)
        if LINEAGE_MODE == "off" or not parent_spans:
            lineage = "clean"
        for p in passages:
            if p.pid not in self.docs:
                norm = normalize(f"{p.title} {p.text}")
                self.docs[p.pid] = (f" {norm} ", set(norm.split()), p.title)
                self.lineage[p.pid] = lineage
                self.parent_sets[p.pid] = []
                if lineage == "clean":
                    self._make_clean(p.pid)
            elif lineage == "clean" and self.lineage[p.pid] == "tainted":
                self.lineage[p.pid] = "clean"  # already seen: keep the cleaner label
                self._make_clean(p.pid)
            if self.lineage[p.pid] == "tainted":
                spans = tuple(parent_spans)
                if spans not in self.parent_sets[p.pid]:
                    self.parent_sets[p.pid].append(spans)

    def _make_clean(self, pid) -> None:
        text, tokens, title = self.docs[pid]
        self.clean_pieces.append(text.strip())
        self.clean_token_sets.append(tokens)
        self.clean_text = " | ".join([""] + self.clean_pieces + [""])
        norm_title = normalize(_PAREN_RE.sub("", title))
        if len(norm_title.replace(" ", "")) >= MIN_TITLE_ANCHOR_CHARS and _is_anchor(norm_title):
            self.anchors.setdefault(norm_title, _PAREN_RE.sub("", title).strip())

    def lineage_tainted(self, text: str) -> list[str]:
        """Spans not grounded in the clean corpus (memory guesses and laundered spans)."""
        if LINEAGE_MODE == "off":
            return self.tainted(text)
        return find_tainted_spans(text, self.clean_text, self.question, self.clean_token_sets)

    def clean_grounded(self, span: str) -> bool:
        return is_grounded(span, self.clean_text, self.clean_token_sets, self.question)

    def span_linked(self, span: str) -> bool:
        """Some retrieved passage co-mentions the span and a clean anchor not inside it."""
        if span in self.linked:
            return True
        norm = normalize(span)
        if not norm or self.clean_grounded(span):
            self.linked.add(span)
            return True
        for text, tokens, _ in self.docs.values():
            if not mentions(text, tokens, norm):
                continue
            for anchor in self.anchors:
                if not _contains(norm, anchor) and mentions(text, tokens, anchor):
                    self.linked.add(span)
                    return True
        return False

    def redeem(self) -> int:
        """Fixpoint: promote tainted passages whose parent spans are all linked."""
        if LINEAGE_MODE == "off":
            return 0
        promoted = 0
        for _ in range(REDEEM_MAX_ITERS):
            changed = False
            for pid, lineage in list(self.lineage.items()):
                if lineage != "tainted":
                    continue
                sets = self.parent_sets[pid]
                if not sets or any(all(self.span_linked(s) for s in spans) for spans in sets):
                    self.lineage[pid] = "clean"
                    self.redeemed.add(pid)
                    self._make_clean(pid)
                    promoted += 1
                    changed = True
            if not changed:
                break
        return promoted

    def copied_from_question(self, norm_answer: str) -> bool:
        return norm_answer in _YES_NO or _contains(self.norm_question, norm_answer)

    def missing_anchors(self) -> list[str]:
        """Question span anchors that no retrieved passage mentions."""
        if not self.span_anchored:
            return []
        return [
            display
            for norm, display in self.q_anchors
            if not any(mentions(text, tokens, norm) for text, tokens, _ in self.docs.values())
        ]

    def unlinked_parent_spans(self, answer: str) -> list[str]:
        """Unlinked parent spans of the tainted passages that contain the answer."""
        norm = normalize(answer)
        out: list[str] = []
        for pid, (text, tokens, _) in self.docs.items():
            if self.lineage[pid] != "tainted" or not mentions(text, tokens, norm):
                continue
            for spans in self.parent_sets[pid]:
                for span in spans:
                    if span not in out and not self.span_linked(span):
                        out.append(span)
        return out

    def probe_anchor(self, span: str) -> str:
        """Longest question anchor that neither contains nor is contained in the span."""
        norm = normalize(span)
        for anchor, display in sorted(self.q_anchors, key=lambda x: -len(x[0])):
            if not _contains(norm, anchor) and not _contains(anchor, norm):
                return display
        return ""

    def summary(self) -> str:
        n_clean = sum(1 for v in self.lineage.values() if v == "clean")
        return (
            f"clean={n_clean - len(self.redeemed)} tainted={len(self.lineage) - n_clean} "
            f"redeemed={len(self.redeemed)} anchors={len(self.anchors)}"
        )


def lineage_of(spans) -> tuple:
    return ("tainted", tuple(spans)) if spans else ("clean", ())


def answer_status(answer: str, tracker: ProvenanceTracker) -> str:
    """verified (clean evidence) > laundered (tainted-lineage evidence only) > tainted."""
    if LINEAGE_MODE == "off" or not isinstance(tracker, LineageTracker):
        return "verified" if tracker.grounded(answer) else "tainted"
    norm = normalize(answer)
    if not norm or tracker.copied_from_question(norm):
        return "laundered" if tracker.missing_anchors() else "verified"
    if tracker.clean_grounded(answer):
        return "verified"
    if tracker.grounded(answer):
        return "laundered"
    return "tainted"


async def link_probe(ctx: QuestionContext, tracker: LineageTracker, answer: str) -> list:
    """Batched anchor+span retrievals that try to link a laundered answer to the question.

    No LLM call: results enter as tainted lineage with the probed span as parent, then the
    redeem() fixpoint decides whether the link exists in retrieved text.
    """
    if tracker.copied_from_question(normalize(answer)):
        return []  # coverage of question anchors is the agent's job (see link_feedback)
    queries = []
    for span in tracker.unlinked_parent_spans(answer):
        if span in tracker.probed:
            continue
        anchor = tracker.probe_anchor(span)
        if anchor:
            queries.append((span, f"{anchor} {span}"))
        if len(queries) >= LINK_PROBES:
            break
    if not queries:
        return []
    rem = ctx.remaining()
    if rem["retrieval_calls"] < len(queries) or rem["passages"] < TOP_K * len(queries):
        ctx.log(f"link_probe: skipped (budget) spans={[s for s, _ in queries]}")
        return []
    try:
        if len(queries) == 1:
            results = [await ctx.retrieve(queries[0][1], k=TOP_K)]
        else:
            results = await ctx.retrieve([q for _, q in queries], k=TOP_K)
    except BudgetExceeded:
        return []
    probe_passages, seen = [], set()
    for (span, _), passages in zip(queries, results):
        tracker.probed.add(span)
        tracker.add_passages(passages, "tainted", [span])
        for p in passages:
            if p.pid not in seen:
                seen.add(p.pid)
                probe_passages.append(p)
    promoted = tracker.redeem()
    linked = [span for span, _ in queries if tracker.span_linked(span)]
    ctx.log(
        f"link_probe: queries={[q for _, q in queries]} linked={linked} promoted={promoted}"
    )
    return probe_passages


def link_feedback(answer: str, tracker: LineageTracker) -> str:
    copied = tracker.copied_from_question(normalize(answer))
    spans = [] if copied else tracker.unlinked_parent_spans(answer)[:LINK_PROBES]
    notes = []
    for span in spans:
        anchor = tracker.probe_anchor(span) or "the question"
        notes.append(
            f"No retrieved document links {span} to {anchor}; {span} came from your memory."
        )
    if notes:
        return " ".join(notes) + " Verify the link or answer from the documents."
    missing = tracker.missing_anchors()[:3]
    if missing:
        return (
            f"No retrieved document mentions {'; '.join(missing)}, so the answer \"{answer}\" "
            "is not verified yet. Search for it, or answer from the documents."
        )
    return sanitize_feedback(answer)


def sanitize_feedback(answer: str) -> str:
    return (
        f'Note: the answer "{answer}" does not appear in any retrieved document, so it is not '
        "verified yet. Search to verify it, or answer from the documents."
    )


# ---------------------------------------------------------------------------------------
# Variable abstraction of the agent's own tainted spans
# ---------------------------------------------------------------------------------------

_VAR_RE = re.compile(r"\[?\s*unverified\s*#\s*(\d+)\s*\]?", re.IGNORECASE)
_BARE_VAR_RE = re.compile(r"^\W*#\s*(\d+)\W*$")
_TAG_RE = re.compile(r"\s*\(\s*unverified\s*\)", re.IGNORECASE)


def _word_re(forms) -> re.Pattern:
    alternation = "|".join(re.escape(f) for f in sorted(forms, key=len, reverse=True))
    return re.compile(r"(?<!\w)(?:" + alternation + r")(?!\w)", re.IGNORECASE)


def _maskable(span: str, text: str) -> bool:
    """Single capitalized words seen only at sentence starts ("Without", "Considering")
    are ordinary words, not guessed values."""
    if " " in span.strip() or not span.isalpha():
        return True
    for m in re.finditer(r"(?<!\w)" + re.escape(span) + r"(?!\w)", text):
        before = text[: m.start()].rstrip(" \t\"'(*#-")
        if before and before[-1] not in ".!?\n":
            return True
    return False


# ---------------------------------------------------------------------------------------
# Parametric confidence of the agent's own spans
# ---------------------------------------------------------------------------------------


def _span_pattern(span: str):
    words = span.split()
    if not words:
        return None
    body = r"\s+".join(re.escape(w) for w in words)
    return re.compile(r"(?<!\w)" + body + r"(?!\w)", re.IGNORECASE)


def span_confidences(gen, spans) -> dict:
    """Min token probability over each span's first (case-insensitive, word-bounded)
    occurrence in the generated tokens; spans are aligned against the concatenated token
    strings. None when logprobs are missing or alignment fails. Never raises."""
    out: dict = {span: None for span in spans}
    try:
        token_logprobs = getattr(gen, "logprobs", None)
        if not token_logprobs:
            return out
        tokens, starts, pos = [], [], 0
        for tl in token_logprobs:
            tok = str(getattr(tl, "token", "") or "")
            tokens.append((tok, getattr(tl, "logprob", None)))
            starts.append(pos)
            pos += len(tok)
        joined = "".join(tok for tok, _ in tokens)
        for span in spans:
            pattern = _span_pattern(span)
            m = pattern.search(joined) if pattern else None
            if not m:
                continue
            probs = []
            for (tok, lp), start in zip(tokens, starts):
                if start >= m.end() or start + len(tok) <= m.start() or not tok:
                    continue
                if lp is None or math.isnan(float(lp)):
                    probs = []
                    break
                probs.append(math.exp(min(0.0, float(lp))))
            out[span] = min(probs) if probs else None
    except Exception:
        return {span: None for span in spans}
    return out


def abstraction_allowed(table, span: str) -> bool:
    """Whether a tainted span may become a variable under CONF_GATE_MODE."""
    if CONF_GATE_MODE == "off":
        return True
    conf = table.confidence.get(normalize(span))
    if CONF_GATE_MODE == "invert":
        return conf is not None and conf >= CONFIDENT_PROB
    return conf is None or conf < CONFIDENT_PROB


def record_step_confidences(table, gen, step: str, answer: str = "") -> list:
    """Record confidences of the spans of a generated step (and its answer string) at their
    first sighting in model text; later mentions are copies and keep the first record."""
    if not step:
        return []
    spans = list(extract_spans(step))
    if answer and not _VAR_RE.search(answer):
        spans += [*extract_spans(answer), answer]
    new, keys = [], set()
    for span in spans:
        key = normalize(span)
        if key and key not in table.confidence and key not in keys:
            keys.add(key)
            new.append(span)
    if not new:
        return []
    confs = span_confidences(gen, new)
    for span in new:
        table.confidence[normalize(span)] = confs.get(span)
    return [(span, None if confs.get(span) is None else round(confs[span], 3)) for span in new]


class VariableTable:
    """Numbered variables for tainted spans of model-authored text.

    vars: normalized span -> (var_id, raw display span); forms: var_id -> raw forms seen.
    A variable is bound (shown concrete again) once a retrieved passage grounds it; binding
    is monotone and never undone.
    """

    def __init__(self) -> None:
        self.vars: dict = {}
        self.forms: dict = {}
        self.bound: set = set()
        self.masked: set = set()  # unbound ids substituted in the latest render
        self.confidence: dict = {}  # normalized span -> min token prob at first sighting
        self.ungrounded: dict = {}  # normalized span -> raw span, tainted at some render

    def var_id(self, span: str) -> int:
        entry = self.vars.get(normalize(span))
        return entry[0] if entry else 0

    def raw(self, vid: int) -> str:
        forms = self.forms.get(vid)
        return forms[0] if forms else ""

    def allocate(self, span: str) -> int:
        key = normalize(span)
        if not key:
            return 0
        if key in self.vars:
            vid = self.vars[key][0]
            if span not in self.forms[vid]:
                self.forms[vid].append(span)
            return vid
        if len(self.vars) >= MAX_VARIABLES:
            return 0
        vid = len(self.vars) + 1
        self.vars[key] = (vid, span)
        self.forms[vid] = [span]
        return vid

    def rebind(self, tracker: ProvenanceTracker) -> list:
        """Bind every variable whose span some retrieved passage now grounds."""
        newly = []
        for vid, forms in self.forms.items():
            if vid not in self.bound and any(tracker.grounded(f) for f in forms):
                self.bound.add(vid)
                newly.append(vid)
        return newly

    def unbound_forms(self) -> dict:
        return {
            f.lower(): vid
            for vid, forms in self.forms.items()
            if vid not in self.bound
            for f in forms
        }

    def mask_text(self, text: str, tracker: ProvenanceTracker, answer: bool = False) -> str:
        """Replace unbound tainted spans by variables ("tag": append an inline marker)."""
        if ABSTRACT_MODE == "off" or not text:
            return text
        for span in tracker.tainted(text):
            if answer or _maskable(span, text):
                key = normalize(span)
                if key:
                    self.ungrounded.setdefault(key, span)
                if abstraction_allowed(self, span):
                    self.allocate(span)
        self.rebind(tracker)
        lookup = self.unbound_forms()
        if not lookup:
            return text

        def substitute(m: re.Match) -> str:
            vid = lookup.get(m.group(0).lower())
            if not vid:
                return m.group(0)
            self.masked.add(vid)
            if ABSTRACT_MODE == "tag":
                return m.group(0) + TAG_SUFFIX
            return VAR_TEMPLATE.format(i=vid)

        return _word_re(lookup).sub(substitute, text)

    def reguessed(self, text: str, masked: set) -> int:
        """Number of variables masked in the prompt whose raw span the model re-typed."""
        forms = [(vid, self.forms[vid]) for vid in sorted(masked) if vid in self.forms]
        return sum(bool(_word_re(fs).search(text)) for _, fs in forms)


def unverified_note(spans, table: VariableTable, tracker: ProvenanceTracker) -> str:
    if not spans:
        return ""
    named = list(spans)
    note = ""
    if ABSTRACT_MODE == "variable":
        ids = sorted({table.var_id(s) for s in spans} - {0} - table.bound)
        named = [s for s in spans if not table.var_id(s) and not tracker.grounded(s)]
        if ids:
            shown = ", ".join(VAR_TEMPLATE.format(i=i) for i in ids)
            note = (
                f"\n[Your notes contain unverified values shown as {shown}; no retrieved "
                "document supports them yet. Find them through their relation to the "
                "question.]"
            )
    if named:
        note += (
            f"\n[Unverified: {'; '.join(named)}] (stated from memory; not "
            "found in the question or any retrieved document)"
        )
    return note


def render_transcript(base_prompt: str, segments, table: VariableTable, tracker) -> str:
    """Rebuild the prompt from raw segments; only model-authored text is masked.

    Segments are (kind, text, extra): "model" (assistant step), "raw" (harness text and
    retrieved passages, never altered), "note" (unverified note, extra = spans) and
    "quote" (feedback quoting the rejected answer, extra = raw answer).
    """
    table.masked = set()
    table.rebind(tracker)
    parts = [base_prompt]
    for kind, text, extra in segments:
        if kind == "model":
            parts.append(table.mask_text(text, tracker))
        elif kind == "note":
            parts.append(unverified_note(extra, table, tracker))
        elif kind == "quote" and extra:
            masked = table.mask_text(extra, tracker, answer=True)
            parts.append(text.replace(f'"{extra}"', f'"{masked}"'))
        else:
            parts.append(text)
    return "".join(parts)


def resolve_variables(text: str, table: VariableTable) -> str:
    """Map '[unverified #k]' (or a bare '#k') in an emitted answer back to its raw span."""
    if ABSTRACT_MODE == "off" or not text:
        return text
    bare = _BARE_VAR_RE.match(text)
    if bare and table.raw(int(bare.group(1))):
        return table.raw(int(bare.group(1)))
    if not (_VAR_RE.search(text) or _TAG_RE.search(text)):
        return text
    out = _VAR_RE.sub(lambda m: f" {table.raw(int(m.group(1)))} ", text)
    out = _TAG_RE.sub("", out)
    return re.sub(r"\s+", " ", out).strip()


def drop_variables(query: str, table: VariableTable) -> tuple:
    """Drop unbound variables from a query (bound ones resolve); fall back to the raw
    spans when fewer than 2 content tokens would remain. Returns (query, had_variable)."""
    if ABSTRACT_MODE == "off" or not (_VAR_RE.search(query) or _TAG_RE.search(query)):
        return query, False

    def substitute(m: re.Match) -> str:
        vid = int(m.group(1))
        return f" {table.raw(vid)} " if vid in table.bound else " "

    clean = _TAG_RE.sub("", _VAR_RE.sub(substitute, query))
    clean = re.sub(r"\(\s*\)|\"\s*\"", " ", clean)
    clean = re.sub(r"\s+([,?.;:])", r"\1", clean)
    clean = re.sub(r"\s+", " ", clean).strip(" ,;:-'\"")
    if len(content_tokens(normalize(clean))) < 2:
        return resolve_variables(query, table), True
    return clean, True


def abstraction_summary(table: VariableTable, stats: Counter, final_tier: str) -> str:
    n_vars, n_bound = len(table.vars), len(table.bound)
    variables = [(vid, raw, vid in table.bound) for vid, raw in table.vars.values()]
    return (
        f"abstraction_summary: mode={ABSTRACT_MODE} n_variables={n_vars} n_bound={n_bound} "
        f"n_unbound_at_end={n_vars - n_bound} "
        f"n_queries_with_variable={stats['n_queries_with_variable']} "
        f"n_reguess={stats['n_reguess']} n_resolved_answers={stats['n_resolved_answers']} "
        f"final_tier={final_tier} variables={variables}"
    )


def confidence_summary(
    table: VariableTable, tracker: ProvenanceTracker, final_answer, record=None
) -> str:
    """Gate counts, eventual grounding per confidence class, final answer quadrant.
    ``record`` (analysis only) receives the same counts as a dict."""
    counts: Counter = Counter()
    for key, span in table.ungrounded.items():
        conf = table.confidence.get(key)
        cls = "unscored" if conf is None else ("conf" if conf >= CONFIDENT_PROB else "low")
        counts[f"{cls}_{'masked' if key in table.vars else 'kept'}"] += 1
        counts[f"{cls}_total"] += 1
        counts[f"{cls}_grounded_later"] += tracker.grounded(span)
    final_conf, quadrant = None, "none"
    if final_answer:
        final_conf = table.confidence.get(normalize(final_answer))
        grounded = "grounded" if tracker.grounded(final_answer) else "ungrounded"
        if final_conf is None:
            confident = "unscored"
        else:
            confident = "confident" if final_conf >= CONFIDENT_PROB else "unconfident"
        quadrant = f"{grounded}_{confident}"
    n_scored = sum(c is not None for c in table.confidence.values())
    if record is not None:
        record["confidence"] = {
            **counts, "n_spans_scored": n_scored, "n_spans_recorded": len(table.confidence),
            "n_ungrounded": len(table.ungrounded),
        }
        record["final_conf"] = final_conf
        record["final_quadrant"] = quadrant
    return (
        f"confidence_summary: mode={CONF_GATE_MODE} n_spans_scored={n_scored} "
        f"n_spans_recorded={len(table.confidence)} n_ungrounded={len(table.ungrounded)} "
        f"n_masked_low={counts['low_masked']} n_kept_confident={counts['conf_kept']} "
        f"n_masked_confident={counts['conf_masked']} n_kept_low={counts['low_kept']} "
        f"n_unscored={counts['unscored_total']} n_unscored_masked={counts['unscored_masked']} "
        f"grounded_later_confident={counts['conf_grounded_later']}/{counts['conf_total']} "
        f"grounded_later_unconfident={counts['low_grounded_later']}/{counts['low_total']} "
        f"grounded_later_unscored={counts['unscored_grounded_later']}/{counts['unscored_total']} "
        f"final_conf={None if final_conf is None else round(final_conf, 3)} "
        f"final_quadrant={quadrant}"
    )


# ---------------------------------------------------------------------------------------
# Agent loop
# ---------------------------------------------------------------------------------------


def format_passages(passages) -> str:
    return "\n".join(f"Doc {i + 1}{p.format()}" for i, p in enumerate(passages))


def merge_results(clean_passages, orig_passages, limit: int):
    merged, seen = [], set()
    for i in range(max(len(clean_passages), len(orig_passages))):
        for plist in (clean_passages, orig_passages):
            if i < len(plist) and plist[i].pid not in seen:
                seen.add(plist[i].pid)
                merged.append(plist[i])
    return merged[:limit]


async def force_answer(ctx: QuestionContext, prompt: str, table=None) -> str:
    try:
        outputs = await ctx.generate(
            prompt=prompt + "\nI must give my final answer now. <answer>",
            max_tokens=ANSWER_MAX_TOKENS,
            stop=["</answer>"],
            logprobs=1,
        )
    except BudgetExceeded:
        return ""
    text = outputs[0].text.strip()
    if table is not None:  # logging only: no render follows the forced answer
        recorded = record_step_confidences(table, outputs[0], outputs[0].text, text)
        if recorded:
            ctx.log(f"conf_record_forced: {recorded[:MAX_CONF_LOG]}")
    return text


def loop_calls_used(ctx: QuestionContext) -> int:
    return ctx.limits.max_llm_calls - ctx.remaining()["llm_calls"]


def select_answer(ctx: QuestionContext, answers: list[str], tracker: LineageTracker) -> str:
    """Latest answer of the highest tier (verified > laundered); in the tainted tier, the
    most frequent answer (ties -> first emitted), as in ETT."""
    answers = [a for a in answers if a.strip()]
    if not answers:
        ctx.log("final_tier: none")
        return ""
    tracker.redeem()
    statuses = [answer_status(a, tracker) for a in answers]
    ctx.log(f"answer_statuses: {list(zip(answers, statuses))}")
    best = max(STATUS_RANK[s] for s in statuses)
    if best > STATUS_RANK["tainted"]:
        for answer, status in zip(reversed(answers), reversed(statuses)):
            if STATUS_RANK[status] == best:
                ctx.log(f"final: {status} '{answer}' from {len(answers)} answers")
                ctx.log(f"final_tier: {status}")
                return answer
    ctx.log("final_tier: tainted")
    counts = Counter(normalize(a) for a in answers)
    best = max(counts.values())
    for answer in answers:
        if counts[normalize(answer)] == best:
            ctx.log(f"final: tainted '{answer}' (freq {best}/{len(answers)})")
            return answer
    return answers[0]


QUESTION_DIAGNOSTICS = analysis_outputs.QuestionDiagnostics()


def _diagnostics_header(ctx: QuestionContext) -> dict:
    """Run-level context for the analysis sidecar: method switches and budget limits."""
    names = (
        "TOP_K", "STEP_MAX_TOKENS", "ANSWER_MAX_TOKENS", "TAINT_QUERY_MODE", "SANITIZE_ROUNDS",
        "ANNOTATE_UNVERIFIED", "LINEAGE_MODE", "LINK_PROBES", "ABSTRACT_MODE", "MAX_VARIABLES",
        "CONF_GATE_MODE", "CONFIDENT_PROB", "MAX_LOOP_LLM_CALLS", "MAX_PROMPT_TOKENS",
    )
    limits = ctx.limits
    return {
        "config": {name: globals()[name] for name in names},
        "limits": {k: getattr(limits, k) for k in vars(limits)},
    }


def _record_diagnostics(ctx: QuestionContext, state: dict, outcome: str, final) -> None:
    """Observational only: one sidecar row per question (no LLM/retrieval calls)."""
    diag = state["diag"]
    row = {
        "qid": ctx.qid,
        "seed": ctx.seed,
        "outcome": outcome,
        "final_answer": final,
        "wall_seconds": round(time.monotonic() - diag.pop("t0"), 3),
        "usage": ctx.budget.usage.as_dict(),
        **diag,
    }
    QUESTION_DIAGNOSTICS.record(row, lambda: _diagnostics_header(ctx))


async def solve(ctx: QuestionContext) -> str:
    state: dict = {
        "answers": [], "tracker": None, "base": "",
        "diag": {"t0": time.monotonic(), "steps": [], "solve_error": False},
    }
    try:
        final = await _solve_with_fallback(ctx, state)
    except BaseException as exc:  # timeout/cancellation: record, then re-raise unchanged
        _record_diagnostics(ctx, state, type(exc).__name__, None)
        raise
    _record_diagnostics(ctx, state, "returned", final)
    return final


async def _solve_with_fallback(ctx: QuestionContext, state: dict) -> str:
    try:
        return await _solve(ctx, state)
    except Exception as exc:  # never lose a question to an unexpected error
        ctx.log(f"solve_error: {exc!r}")
        state["diag"]["solve_error"] = True
        answers, tracker = state["answers"], state["tracker"]
        try:
            if answers and tracker is not None:
                return select_answer(ctx, answers, tracker)
            if state["base"]:
                return await force_answer(ctx, state["base"])
        except Exception as exc2:
            ctx.log(f"fallback_error: {exc2!r}")
        return answers[-1] if answers else ""


async def _solve(ctx: QuestionContext, state: dict) -> str:
    question = ctx.question.strip()
    tracker = LineageTracker(question)
    table = VariableTable()
    base_prompt = ctx.apply_chat_template(
        [{"role": "user", "content": INSTRUCTION.format(question=question)}],
        enable_thinking=False,
    )
    state["tracker"], state["base"] = tracker, base_prompt
    segments: list = []  # raw transcript; rendered (masked) before every LLM call
    answers: list[str] = state["answers"]
    sanitize_used = 0
    awaiting_answer = True  # True unless the last emitted step was an accepted answer
    n_queries = n_tainted_queries = n_dual = n_laundered_queries = 0
    n_laundered_answers = n_probe_redeemed = 0
    stats: Counter = Counter()
    diag = state["diag"]
    steps_log: list = diag["steps"]  # analysis only: per-agent-step kind and token counts
    diag["stop_reason"] = "loop_cap"

    while loop_calls_used(ctx) < MAX_LOOP_LLM_CALLS:
        prompt = render_transcript(base_prompt, segments, table, tracker)
        prompt_tokens = ctx.count_tokens(prompt)
        if prompt_tokens > MAX_PROMPT_TOKENS:
            diag["stop_reason"] = "prompt_limit"
            break
        masked = set(table.masked)
        if masked:
            ctx.log(f"abstraction_render: masked={sorted(masked)} bound={sorted(table.bound)}")
        try:
            outputs = await ctx.generate(
                prompt=prompt,
                max_tokens=STEP_MAX_TOKENS,
                stop=["</search>", "</answer>"],
                logprobs=1,
            )
        except BudgetExceeded:
            diag["stop_reason"] = "llm_budget"
            break
        step = outputs[0].text
        steps_log.append({
            "kind": "other", "finish_reason": outputs[0].finish_reason,
            "prompt_tokens": prompt_tokens, "gen_tokens": outputs[0].generated_tokens,
            "masked": len(masked),
        })
        stats["n_reguess"] += table.reguessed(step, masked)
        # Confidence at first sighting, before the step is rendered (and possibly masked).
        step_answer = ""
        if outputs[0].finish_reason == "stop" and "<answer>" in step:
            step_answer = step.split("<answer>")[-1].strip()
        recorded = record_step_confidences(table, outputs[0], step, step_answer)
        if recorded:
            ctx.log(f"conf_record: {recorded[:MAX_CONF_LOG]}")

        if outputs[0].finish_reason == "stop" and "<answer>" in step:
            steps_log[-1]["kind"] = "answer"
            raw_answer = step.split("<answer>")[-1].strip()
            answer = resolve_variables(raw_answer, table)
            if answer != raw_answer:
                stats["n_resolved_answers"] += 1
                ctx.log(f"resolved_answer: {raw_answer!r} -> {answer!r}")
            grounded = tracker.grounded(answer)
            status = answer_status(answer, tracker)
            ctx.log(f"answer: {answer}")
            ctx.log(f"taint_answer: grounded={grounded}")
            ctx.log(f"answer_status: {status}")
            if answers and answer and normalize(answer) != normalize(answers[-1]):
                ctx.log(f"answer_changed: {answers[-1]} -> {answer}")
                diag["n_answer_changes"] = diag.get("n_answer_changes", 0) + 1
            if answer:
                answers.append(answer)
            probe_passages = []
            if answer and status == "laundered":
                n_laundered_answers += 1
                probe_passages = await link_probe(ctx, tracker, answer)
                table.rebind(tracker)
                status = answer_status(answer, tracker)
                n_probe_redeemed += status == "verified"
                ctx.log(
                    f"answer_status_after_probe: {status} probe_passages={len(probe_passages)}"
                )
            rem = ctx.remaining()
            can_sanitize = (
                answer
                and status != "verified"
                and sanitize_used < SANITIZE_ROUNDS
                and MAX_LOOP_LLM_CALLS - loop_calls_used(ctx) >= 2
                and rem["retrieval_calls"] >= 1
                and rem["passages"] >= TOP_K
                and rem["generated_tokens"] >= STEP_MAX_TOKENS
            )
            if not can_sanitize:
                awaiting_answer = not answers
                diag["stop_reason"] = "answer_" + status if answer else "empty_answer"
                break
            sanitize_used += 1
            ctx.log(f"sanitize_round: {sanitize_used} status={status}")
            shown = ""
            if status == "laundered":
                feedback = link_feedback(answer, tracker)
                if probe_passages:
                    shown = format_passages(probe_passages) + "\n"
            else:
                feedback = sanitize_feedback(answer)
            segments += [
                ("model", step, None),
                ("raw", "</answer>\n<information>\n" + shown, None),
                ("quote", feedback, answer),
                ("raw", "\n</information>\n", None),
            ]
            awaiting_answer = True
            continue

        if "<search>" in step:
            steps_log[-1]["kind"] = "search"
            reasoning, _, query = step.rpartition("<search>")
            query = query.strip()
            segments += [("model", step, None), ("raw", "</search>\n", None)]
            if not query:
                continue
            query, had_variable = drop_variables(query, table)
            if had_variable:
                stats["n_queries_with_variable"] += 1
                ctx.log(f"query_variables: issued {query!r}")
            if not query:
                continue
            n_queries += 1
            # Taint against the clean corpus: spans grounded only in tainted-lineage
            # passages are laundered and count as tainted ("off" -> ETT's test).
            tainted = tracker.lineage_tainted(query)
            laundered_spans = [s for s in tainted if tracker.grounded(s)]
            n_laundered_queries += bool(laundered_spans)
            rem = ctx.remaining()
            clean_query = ""
            if (
                tainted
                and TAINT_QUERY_MODE == "dual"
                and rem["retrieval_calls"] >= 2
                and rem["passages"] >= 2 * TOP_K
            ):
                clean_query = detaint_query(query, tainted)
            ctx.log(f"search: {query}")
            ctx.log(
                f"taint_query: n_tainted={len(tainted)} spans={tainted[:4]} "
                f"laundered={laundered_spans[:4]} clean={clean_query!r}"
            )
            n_tainted_queries += bool(tainted)
            try:
                if clean_query:
                    results = await ctx.retrieve([clean_query, query], k=TOP_K)
                    clean_passages, orig_passages = results
                    passages = merge_results(clean_passages, orig_passages, MAX_SHOWN_PASSAGES)
                    n_dual += 1
                else:
                    passages = await ctx.retrieve(query, k=TOP_K)
            except BudgetExceeded:
                diag["stop_reason"] = "retrieval_budget"
                break
            # Lineage: each passage inherits the taint of the query that retrieved it.
            if clean_query:
                clean_pids = {p.pid for p in clean_passages}
                tracker.add_passages(
                    [p for p in passages if p.pid in clean_pids],
                    *lineage_of(tracker.lineage_tainted(clean_query)),
                )
                tracker.add_passages(
                    [p for p in passages if p.pid not in clean_pids], *lineage_of(tainted)
                )
            else:
                tracker.add_passages(passages, *lineage_of(tainted))
            tracker.redeem()
            newly_bound = table.rebind(tracker)
            if newly_bound:
                ctx.log(f"abstraction_bind: {[(v, table.raw(v)) for v in newly_bound]}")
            unverified = []
            if ANNOTATE_UNVERIFIED:
                unverified = tracker.tainted(reasoning)[:MAX_UNVERIFIED_NOTES]
                if unverified:
                    ctx.log(f"unverified: {unverified}")
            segments += [
                ("raw", f"<information>\n{format_passages(passages)}", None),
                ("note", "", unverified),
                ("raw", "\n</information>\n", None),
            ]
            continue

        # Neither a search nor an answer: keep the text and ask for the answer directly.
        segments.append(("model", step, None))
        diag["stop_reason"] = "no_action"
        break

    diag["force_attempted"] = bool(awaiting_answer or not answers)
    diag["forced_answer_used"] = False
    if awaiting_answer or not answers:
        forced = await force_answer(
            ctx, render_transcript(base_prompt, segments, table, tracker), table
        )
        forced = resolve_variables(forced, table)
        if forced:
            ctx.log(f"forced_answer: {forced} grounded={tracker.grounded(forced)}")
            answers.append(forced)
            diag["forced_answer_used"] = True
    ctx.log(
        f"taint_summary: queries={n_queries} tainted_queries={n_tainted_queries} "
        f"laundered_queries={n_laundered_queries} dual={n_dual} "
        f"sanitize_rounds={sanitize_used} answers={answers}"
    )
    tracker.redeem()
    table.rebind(tracker)
    ctx.log(
        f"lineage_summary: {tracker.summary()} laundered_answers={n_laundered_answers} "
        f"probe_redeemed={n_probe_redeemed} probed_spans={sorted(tracker.probed)}"
    )
    final = select_answer(ctx, answers, tracker)
    final_tier = answer_status(final, tracker) if final else "none"
    ctx.log(abstraction_summary(table, stats, final_tier))
    n_lineage_clean = sum(1 for v in tracker.lineage.values() if v == "clean")
    diag.update(
        final_tier=final_tier, n_queries=n_queries, n_tainted_queries=n_tainted_queries,
        n_laundered_queries=n_laundered_queries, n_dual=n_dual, sanitize_rounds=sanitize_used,
        n_laundered_answers=n_laundered_answers, n_probe_redeemed=n_probe_redeemed,
        n_answers=len(answers), n_distinct_answers=len({normalize(a) for a in answers}),
        n_answer_changes=diag.get("n_answer_changes", 0), n_variables=len(table.vars),
        n_bound=len(table.bound), n_queries_with_variable=stats["n_queries_with_variable"],
        n_reguess=stats["n_reguess"], n_resolved_answers=stats["n_resolved_answers"],
        n_masked_renders=sum(bool(s["masked"]) for s in steps_log),
        n_agent_steps=len(steps_log), lineage_clean=n_lineage_clean - len(tracker.redeemed),
        lineage_tainted=len(tracker.lineage) - n_lineage_clean,
        lineage_redeemed=len(tracker.redeemed), n_anchors=len(tracker.anchors),
        n_probed_spans=len(tracker.probed),
    )
    try:
        ctx.log(confidence_summary(table, tracker, final, record=diag))
    except Exception as exc:  # diagnostics must never change the answer
        ctx.log(f"confidence_summary_error: {exc!r}")
    return final
