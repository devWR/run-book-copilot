from typing import Literal

from pydantic import BaseModel

RefusalReason = Literal[
    "model_refused",
    "no_valid_citation",
    "no_documents",
    "invalid_model_output",
    "blocked_question",
    "blocked_content",
]

# The cheap model gave no answer to use, or the call itself failed.
EscalationReason = RefusalReason | Literal["cheap_model_failed"]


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
    # Only chunks that were left to show after the guards.
    retrieved_chunk_ids: list[str]
    top_score: float | None
    # Reranking was asked for and failed, so the chunks came from the plain search.
    rerank_failed: bool = False
    # Set when the answer came from the cache: the same question, or a similar one.
    cached: Literal["exact", "similar"] | None = None
    # The deployment whose answer this is. None when no model was asked.
    answered_by: str | None = None
    # Why the cheap model's answer was not used. None without routing, or when it was used.
    escalated_because: EscalationReason | None = None
    # Which guards acted on this request, by name.
    guard_events: tuple[str, ...] = ()
    # The shield was asked and did not answer, so something was used without its verdict.
    guard_unavailable: bool = False
    # The chunks as the model saw them, for a judge that needs the same text.
    shown_texts: list[str] = []
