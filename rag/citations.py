import re
from collections.abc import Mapping

from core.tracing import span
from rag.models import CheckedAnswer, Citation, ModelAnswer, RefusalReason

_REFUSAL_TEXT: dict[RefusalReason, str] = {
    "no_valid_citation": (
        "I can't answer this from the retrieved documents: the answer had no valid citation."
    ),
    "no_documents": "I can't answer this: no documents were retrieved for the question.",
    "invalid_model_output": "I can't answer this: the model returned an invalid response twice.",
    "blocked_question": "I can't answer this: the question was blocked before reaching the model.",
    "blocked_content": "I can't answer this: the model service rejected the prompt.",
}

_SMART_QUOTES = str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'})
_LINK = re.compile(r"\[([^\]]*)\]\([^)]*\)")
_LINE_MARKER = re.compile(r"^\s*(?:[#>]+|[-*+]|\d+\.)\s+", re.MULTILINE)
_INLINE_MARKUP = re.compile(r"[*_`]")
_WHITESPACE = re.compile(r"\s+")
_ELLIPSIS = re.compile(r"\.{3}|…")
# A fragment shorter than this ("the", "logs") matches almost any chunk and proves nothing.
_MIN_FRAGMENT_CHARS = 10


def normalise(text: str) -> str:
    # Models drop markdown and retype quotes when quoting, so both sides are compared bare.
    text = text.lower().translate(_SMART_QUOTES)
    text = _LINK.sub(r"\1", text)
    text = _LINE_MARKER.sub("", text)
    text = _INLINE_MARKUP.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def _quote_in(quote: str, normalised_text: str) -> bool:
    # Models shorten long quotes with an ellipsis; each fragment must still be verbatim, in order.
    fragments = [f for f in (normalise(part) for part in _ELLIPSIS.split(quote)) if f]
    if not fragments or any(len(f) < _MIN_FRAGMENT_CHARS for f in fragments):
        return False
    position = 0
    for fragment in fragments:
        found = normalised_text.find(fragment, position)
        if found < 0:
            return False
        position = found + len(fragment)
    return True


def refusal(reason: RefusalReason) -> CheckedAnswer:
    return CheckedAnswer(
        answerable=False, answer=_REFUSAL_TEXT[reason], citations=[], refusal_reason=reason
    )


def check_answer(answer: ModelAnswer, retrieved: Mapping[str, str]) -> CheckedAnswer:
    if not answer.answerable:
        return CheckedAnswer(
            answerable=False, answer=answer.answer, citations=[], refusal_reason="model_refused"
        )

    valid: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for citation in answer.citations:
        chunk_id = citation.chunk_id.strip()
        quote = normalise(citation.quote)
        if not quote or chunk_id not in retrieved:
            continue
        if (
            not _quote_in(citation.quote, normalise(retrieved[chunk_id]))
            or (chunk_id, quote) in seen
        ):
            continue
        seen.add((chunk_id, quote))
        valid.append(Citation(chunk_id=chunk_id, quote=citation.quote))

    if not valid:
        return refusal("no_valid_citation")
    return CheckedAnswer(
        answerable=True, answer=answer.answer, citations=valid, refusal_reason=None
    )


def check_answer_traced(answer: ModelAnswer, retrieved: Mapping[str, str]) -> CheckedAnswer:
    """`check_answer` inside a guardrail span, so every caller reports a check the same way."""
    with span("check_citations", "guardrail") as current:
        checked = check_answer(answer, retrieved)
        current.set_attribute("copilot.citations.offered", len(answer.citations))
        current.set_attribute("copilot.citations.valid", len(checked.citations))
        if checked.refusal_reason is not None:
            current.set_attribute("copilot.refusal_reason", checked.refusal_reason)
        return checked
