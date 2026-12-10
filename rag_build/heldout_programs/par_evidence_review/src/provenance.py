"""ETT's lexical matcher, copied verbatim from the ETT program (normalization, span extraction,
match test, tracker) so that the Search-o1 answer check uses exactly the same rule."""

from __future__ import annotations

import re
import unicodedata

GROUNDED_TOKEN_FRACTION = 0.8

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


    def add_text(self, key: str, text: str) -> None:
        """Add text shown to the agent that is not a retrieval passage (e.g. a refined summary)."""
        self.add_passages([_Shown(key, "", text)])


class _Shown:
    def __init__(self, pid, title, text):
        self.pid, self.title, self.text = pid, title, text
