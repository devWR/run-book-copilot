import logging
from dataclasses import replace
from importlib.resources import files
from typing import Literal

import openai
from opentelemetry import trace

from adapters.azure.llm_client import LlmClient, ModelOutputError, PromptRejected
from core.index import RerankError, VectorIndex
from core.models import SearchHit
from core.settings import ChatSearchSettings, SearchSettings
from rag.cache import AnswerCache
from rag.citations import check_answer_traced, refusal
from rag.guardrails import Guardrails
from rag.models import ChatResult, CheckedAnswer, EscalationReason, ModelAnswer

logger = logging.getLogger(__name__)


def load_prompt() -> str:
    return files("rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")


def chunk_text(hit: SearchHit) -> str:
    return f"{hit.context}\n{hit.content}" if hit.context else hit.content


def _prompt_block(hit: SearchHit) -> str:
    """A chunk exactly as the model reads it. The shield gets the same text."""
    return f"[{hit.chunk_id}] ({hit.heading_path})\n{chunk_text(hit)}"


def _user_parts(question: str, hits: list[SearchHit]) -> tuple[str, str]:
    """The two halves of the user message, apart because their tokens are counted apart."""
    chunks = "\n\n".join(_prompt_block(h) for h in hits)
    return f"Question: {question}\n\nChunks:\n\n", chunks


def answer_question(
    question: str,
    llm: LlmClient,
    index: VectorIndex,
    search: SearchSettings,
    prompt: str,
    chat_search: ChatSearchSettings | None = None,
    cache: AnswerCache | None = None,
    cheap_deployment: str | None = None,
    guards: Guardrails | None = None,
) -> ChatResult:
    """Without `chat_search` the plain `search` settings decide which chunks the model sees.

    With `cheap_deployment` that model answers first, and the normal one only when it has to.
    Without `guards` nothing is checked or removed. They belong to one question.
    """
    events = guards.events if guards is not None else []
    if cache is not None and (known := cache.get_exact(question)) is not None:
        return _from_cache(known, "exact", 1.0)
    try:
        [vector] = llm.embed([question])
    except PromptRejected:
        events.append("azure_filter")
        return ChatResult(
            answer=refusal("blocked_content"),
            retrieved_chunk_ids=[],
            top_score=None,
            guard_events=tuple(events),
        )
    if cache is not None and (similar := cache.get_similar(question, vector)) is not None:
        return _from_cache(similar[0], "similar", similar[1])
    hits, rerank_failed = _retrieve(question, vector, index, search, chat_search)
    shown, question_flagged = (hits, False) if guards is None else _guard(question, hits, guards)
    top_score = shown[0].score if shown else None

    checked: CheckedAnswer
    answered_by: str | None = None
    escalated_because: EscalationReason | None = None
    if question_flagged:
        checked = refusal("blocked_question")
    elif not hits:
        checked = refusal("no_documents")
    elif not shown:
        checked = refusal("blocked_content")
    else:
        asked, chunks = _user_parts(question, shown)
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": asked + chunks},
        ]
        prompt_chars = {"system": len(prompt), "runbook": len(chunks), "question": len(asked)}
        retrieved = {h.chunk_id: chunk_text(h) for h in shown}
        checked, answered_by, escalated_because = _route(
            llm, messages, retrieved, prompt_chars, cheap_deployment, events
        )
    if guards is not None:
        checked = guards.finish(checked)
    guard_unavailable = guards is not None and guards.unavailable

    # No question text in logs: it is free text written by a user.
    logger.info(
        "chat llm_calls=%d top_score=%s hits=%d refusal_reason=%s",
        llm.calls,
        top_score,
        len(hits),
        checked.refusal_reason,
    )
    result = ChatResult(
        answer=checked,
        retrieved_chunk_ids=[h.chunk_id for h in shown],
        top_score=top_score,
        rerank_failed=rerank_failed,
        answered_by=answered_by,
        escalated_because=escalated_because,
        guard_events=tuple(events),
        guard_unavailable=guard_unavailable,
        shown_texts=[chunk_text(h) for h in shown],
    )
    # A fallback or unchecked answer would outlive the short failure that caused it.
    if cache is not None and not rerank_failed and not guard_unavailable:
        cache.put(question, vector, result)
    return result


def _guard(
    question: str, hits: list[SearchHit], guards: Guardrails
) -> tuple[list[SearchHit], bool]:
    """The cleaned chunks that the model may see, and whether the question is an attack."""
    cleaned = [
        replace(
            h,
            heading_path=guards.clean(h.heading_path),
            content=guards.clean(h.content),
            context=guards.clean(h.context),
        )
        for h in hits
    ]
    verdict = guards.check(question, [_prompt_block(h) for h in cleaned], "runbooks")
    if verdict.question_flagged:
        return [], True
    return [h for h, bad in zip(cleaned, verdict.flagged, strict=True) if not bad], False


def _from_cache(
    result: ChatResult, kind: Literal["exact", "similar"], similarity: float
) -> ChatResult:
    root = trace.get_current_span()
    root.set_attribute("copilot.cache.hit", kind)
    root.set_attribute("copilot.cache.similarity", similarity)
    logger.info("chat cache=%s similarity=%.3f", kind, similarity)
    return result.model_copy(update={"cached": kind})


def _retrieve(
    question: str,
    vector: list[float],
    index: VectorIndex,
    search: SearchSettings,
    chat_search: ChatSearchSettings | None,
) -> tuple[list[SearchHit], bool]:
    """The chunks, and whether reranking was asked for and failed."""
    if chat_search is None:
        return index.search(question, vector, search.top_k, search.mode), False
    if not chat_search.rerank:
        return index.search(question, vector, chat_search.top_k, search.mode), False
    try:
        return index.search_reranked(question, vector, chat_search.top_k), False
    except RerankError as e:
        logger.warning("reranking failed with %s; using plain search", e)
        trace.get_current_span().set_attribute("copilot.search.rerank_fallback", True)
        # The smaller chunk count was measured with the ranker, so it does not hold without it.
        return index.search(question, vector, search.top_k, search.mode), True


def _route(
    llm: LlmClient,
    messages: list[dict[str, str]],
    retrieved: dict[str, str],
    prompt_chars: dict[str, int],
    cheap_deployment: str | None,
    events: list[str],
) -> tuple[CheckedAnswer, str, EscalationReason | None]:
    """The answer, the deployment that gave it, and why the cheap model's was not used."""
    if cheap_deployment is None:
        return _ask(llm, messages, retrieved, prompt_chars, events), llm.chat_deployment, None
    root = trace.get_current_span()
    # One attempt only: a retry costs about as much as asking the better model.
    checked: CheckedAnswer | None = None
    reason: EscalationReason | None
    try:
        checked = _ask(llm, messages, retrieved, prompt_chars, events, cheap_deployment, attempts=1)
        reason = checked.refusal_reason
        if reason == "blocked_content":
            # The strong model would get the same prompt and Azure would reject it again.
            return checked, cheap_deployment, None
    except openai.OpenAIError as e:
        # The normal model can still answer, so the saving must not cost the user the answer.
        logger.warning("the cheap model failed with %s; asking the normal one", type(e).__name__)
        reason = "cheap_model_failed"
    answered_by = cheap_deployment
    if checked is None or reason is not None:
        root.set_attribute("copilot.routing.escalated_because", reason)
        checked = _ask(llm, messages, retrieved, prompt_chars, events)
        answered_by = llm.chat_deployment
    root.set_attribute("copilot.routing.answered_by", answered_by)
    return checked, answered_by, reason


def _ask(
    llm: LlmClient,
    messages: list[dict[str, str]],
    retrieved: dict[str, str],
    prompt_chars: dict[str, int],
    events: list[str],
    deployment: str | None = None,
    attempts: int = 2,
) -> CheckedAnswer:
    for _attempt in range(attempts):
        try:
            answer = llm.chat_structured(messages, ModelAnswer, prompt_chars, deployment)
            return check_answer_traced(answer, retrieved)
        except PromptRejected:
            events.append("azure_filter")
            return refusal("blocked_content")
        except ModelOutputError:
            continue
    return refusal("invalid_model_output")
