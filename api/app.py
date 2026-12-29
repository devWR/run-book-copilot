import logging
import os
import sys
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Any

import anyio.to_thread
import openai
from azure.core.exceptions import AzureError, ResourceNotFoundError
from fastapi import Depends, FastAPI, HTTPException
from pydantic import BaseModel, StringConstraints

from adapters.azure.llm_client import (
    CallLimitExceeded,
    LlmClient,
    ModelOutputError,
    build_sdk_client,
)
from adapters.azure.vector_index import AzureVectorIndex
from core.index import VectorIndex
from core.settings import Settings, load_settings
from core.tracing import configure_tracing, flush_tracing, question_span, set_answer
from rag.answering import answer_question, load_prompt
from rag.cache import AnswerCache
from rag.guardrails import Guardrails, open_guards
from rag.models import Citation, RefusalReason

logging.basicConfig(level=logging.INFO, stream=sys.stderr)

_FLUSH_TIMEOUT_S = 5.0


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    # At startup and not at import, so importing the app needs no environment.
    configure_tracing("runbook-copilot-api", os.environ)
    yield
    # The flush waits for the network, so it runs off the event loop.
    await anyio.to_thread.run_sync(flush_tracing, _FLUSH_TIMEOUT_S)


# FastAPI's own spans would start a second trace per request and trace /health; the question
# span is the one trace.
app = FastAPI(title="Runbook Copilot", lifespan=lifespan, telemetry={"tracing": False})


class ChatRequest(BaseModel):
    question: Annotated[
        str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)
    ]


class ChatResponse(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation]
    refusal_reason: RefusalReason | None
    retrieved_chunk_ids: list[str]
    top_score: float | None


# Built lazily on first request, so importing the app (and /health) needs no environment.
@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return load_settings()


@lru_cache(maxsize=1)
def _sdk_client() -> Any:
    return build_sdk_client(get_settings().azure_openai)


@lru_cache(maxsize=1)
def _index() -> AzureVectorIndex:
    settings = get_settings()
    return AzureVectorIndex(settings.search, settings.azure_openai.embedding_dimensions)


def get_llm(settings: Annotated[Settings, Depends(get_settings)]) -> LlmClient:
    # A fresh client per request: the call limit is per question, not per process.
    oai = settings.azure_openai
    return LlmClient(
        _sdk_client(),
        oai.chat_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.limits.chat_max_calls,
        temperature=settings.answer.temperature,
    )


def get_index() -> VectorIndex:
    return _index()


@lru_cache(maxsize=1)
def _cache() -> AnswerCache:
    cache = get_settings().answer_cache
    return AnswerCache(
        max_entries=cache.max_entries,
        ttl_s=cache.ttl_s,
        threshold=cache.similarity_threshold,
        names=cache.names,
    )


def get_cache(settings: Annotated[Settings, Depends(get_settings)]) -> AnswerCache | None:
    return _cache() if settings.answer_cache.enabled else None


def get_guards(settings: Annotated[Settings, Depends(get_settings)]) -> Iterator[Guardrails | None]:
    # Built for each request: the call limit of the shield is per question.
    with open_guards(settings.guardrails, os.environ) as guards:
        yield guards


@lru_cache(maxsize=1)
def get_prompt() -> str:
    return load_prompt()


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/chat")
def chat(
    request: ChatRequest,
    settings: Annotated[Settings, Depends(get_settings)],
    llm: Annotated[LlmClient, Depends(get_llm)],
    index: Annotated[VectorIndex, Depends(get_index)],
    prompt: Annotated[str, Depends(get_prompt)],
    cache: Annotated[AnswerCache | None, Depends(get_cache)],
    guards: Annotated[Guardrails | None, Depends(get_guards)],
) -> ChatResponse:
    try:
        with question_span("chat_request", "chain", request.question) as root:
            result = answer_question(
                request.question,
                llm,
                index,
                settings.search,
                prompt,
                settings.chat_search,
                cache,
                settings.routing.deployment,
                guards,
            )
            answer = result.answer
            set_answer(
                root,
                answer.answer,
                answer.refusal_reason,
                [c.model_dump() for c in answer.citations],
            )
    except CallLimitExceeded:
        raise HTTPException(
            status_code=503, detail="LLM call limit reached for this request"
        ) from None
    except ResourceNotFoundError:
        # Before the first ingestion, or after the Free tier deleted an idle service.
        raise HTTPException(
            status_code=503, detail="Search index not found. Run ingestion first."
        ) from None
    # AzureError also covers connection failures, which are not HttpResponseError.
    # ModelOutputError here can only come from embedding; answer parsing is retried.
    except (openai.APIError, AzureError, ModelOutputError) as exc:
        # The message can hold the endpoint and request details.
        logging.getLogger(__name__).error("upstream call failed: %s", type(exc).__name__)
        raise HTTPException(
            status_code=503, detail="An upstream service failed. Try again later."
        ) from None
    return ChatResponse(
        **result.answer.model_dump(),
        retrieved_chunk_ids=result.retrieved_chunk_ids,
        top_score=result.top_score,
    )
