import logging
from importlib.resources import files
from typing import Literal

from opentelemetry import trace

from adapters.azure.llm_client import LlmClient, ModelOutputError
from core.index import RerankError, VectorIndex
from core.models import SearchHit
from core.settings import ChatSearchSettings, SearchSettings
from rag.cache import AnswerCache
from rag.citations import check_answer_traced, refusal
from rag.models import ChatResult, CheckedAnswer, ModelAnswer

logger = logging.getLogger(__name__)


def load_prompt() -> str:
    return files("rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")


def chunk_text(hit: SearchHit) -> str:
    return f"{hit.context}\n{hit.content}" if hit.context else hit.content


def _user_parts(question: str, hits: list[SearchHit]) -> tuple[str, str]:
    """The two halves of the user message, apart because their tokens are counted apart."""
    chunks = "\n\n".join(f"[{h.chunk_id}] ({h.heading_path})\n{chunk_text(h)}" for h in hits)
    return f"Question: {question}\n\nChunks:\n\n", chunks


def answer_question(
    question: str,
    llm: LlmClient,
    index: VectorIndex,
    search: SearchSettings,
    prompt: str,
    chat_search: ChatSearchSettings | None = None,
    cache: AnswerCache | None = None,
) -> ChatResult:
    """Without `chat_search` the plain `search` settings decide which chunks the model sees."""
    if cache is not None and (known := cache.get_exact(question)) is not None:
        return _from_cache(known, "exact", 1.0)
    [vector] = llm.embed([question])
    if cache is not None and (similar := cache.get_similar(question, vector)) is not None:
        return _from_cache(similar[0], "similar", similar[1])
    hits, rerank_failed = _retrieve(question, vector, index, search, chat_search)
    top_score = hits[0].score if hits else None

    checked: CheckedAnswer
    if not hits:
        checked = refusal("no_documents")
    else:
        asked, chunks = _user_parts(question, hits)
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": asked + chunks},
        ]
        prompt_chars = {"system": len(prompt), "runbook": len(chunks), "question": len(asked)}
        checked = _ask(llm, messages, {h.chunk_id: chunk_text(h) for h in hits}, prompt_chars)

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
        retrieved_chunk_ids=[h.chunk_id for h in hits],
        top_score=top_score,
        rerank_failed=rerank_failed,
    )
    # A fallback answer would outlive the short failure that caused it.
    if cache is not None and not rerank_failed:
        cache.put(question, vector, result)
    return result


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


def _ask(
    llm: LlmClient,
    messages: list[dict[str, str]],
    retrieved: dict[str, str],
    prompt_chars: dict[str, int],
) -> CheckedAnswer:
    for _attempt in range(2):
        try:
            answer = llm.chat_structured(messages, ModelAnswer, prompt_chars)
            return check_answer_traced(answer, retrieved)
        except ModelOutputError:
            continue
    return refusal("invalid_model_output")
