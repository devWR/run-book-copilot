import logging
from importlib.resources import files

from adapters.azure.llm_client import LlmClient, ModelOutputError
from core.index import VectorIndex
from core.models import SearchHit
from core.settings import SearchSettings
from rag.citations import check_answer_traced, refusal
from rag.models import ChatResult, CheckedAnswer, ModelAnswer

logger = logging.getLogger(__name__)


def load_prompt() -> str:
    return files("rag").joinpath("prompts/answer.md").read_text(encoding="utf-8")


def chunk_text(hit: SearchHit) -> str:
    return f"{hit.context}\n{hit.content}" if hit.context else hit.content


def _user_block(question: str, hits: list[SearchHit]) -> str:
    chunks = "\n\n".join(f"[{h.chunk_id}] ({h.heading_path})\n{chunk_text(h)}" for h in hits)
    return f"Question: {question}\n\nChunks:\n\n{chunks}"


def answer_question(
    question: str,
    llm: LlmClient,
    index: VectorIndex,
    search: SearchSettings,
    prompt: str,
) -> ChatResult:
    [vector] = llm.embed([question])
    hits = index.search(question, vector, search.top_k, search.mode)
    top_score = hits[0].score if hits else None

    checked: CheckedAnswer
    if not hits:
        checked = refusal("no_documents")
    else:
        messages = [
            {"role": "system", "content": prompt},
            {"role": "user", "content": _user_block(question, hits)},
        ]
        # The runbook text sits in the same message as the question, so it is counted apart.
        runbook = sum(len(chunk_text(h)) for h in hits)
        prompt_chars = {
            "system": len(prompt),
            "runbook": runbook,
            "question": len(messages[1]["content"]) - runbook,
        }
        checked = _ask(llm, messages, {h.chunk_id: chunk_text(h) for h in hits}, prompt_chars)

    # No question text in logs: it is free text written by a user.
    logger.info(
        "chat llm_calls=%d top_score=%s hits=%d refusal_reason=%s",
        llm.calls,
        top_score,
        len(hits),
        checked.refusal_reason,
    )
    return ChatResult(
        answer=checked, retrieved_chunk_ids=[h.chunk_id for h in hits], top_score=top_score
    )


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
