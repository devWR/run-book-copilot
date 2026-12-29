from typing import Literal

from pydantic import BaseModel

RefusalReason = Literal[
    "model_refused", "no_valid_citation", "no_documents", "invalid_model_output"
]


class Citation(BaseModel):
    chunk_id: str
    quote: str


class ModelAnswer(BaseModel):
    """Structured-output schema; every field is required so strict mode accepts it."""

    answerable: bool
    answer: str
    citations: list[Citation]


class CheckedAnswer(BaseModel):
    answerable: bool
    answer: str
    citations: list[Citation]
    refusal_reason: RefusalReason | None


class ChatResult(BaseModel):
    answer: CheckedAnswer
    retrieved_chunk_ids: list[str]
    top_score: float | None
    # Reranking was asked for and failed, so the chunks came from the plain search.
    rerank_failed: bool = False
    # Set when the answer came from the cache: the same question, or a similar one.
    cached: Literal["exact", "similar"] | None = None
