"""Made-up spans in the shape that Langfuse's observations endpoint returns them."""

import json
from collections.abc import Sequence
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

from core.models import SearchHit
from core.tracing import messages_json
from evals.feedback.batch import Batch, load_batches
from evals.langfuse_api import LangfuseError
from rag.answering import _user_parts

T0 = datetime(2026, 12, 28, 10, 0, tzinfo=UTC)
CHUNK = "runbooks/orders-503.md#checks#0"
OTHER_CHUNK = "services/orders.md#overview#1"
CITED = [{"chunk_id": CHUNK, "quote": "check the connection pool"}]


def span(name: str, trace_id: str = "t1", seconds: float = 0, **fields: Any) -> dict[str, Any]:
    started = T0 + timedelta(seconds=seconds)
    return {
        "id": f"{trace_id}-{name}-{seconds}",
        "traceId": trace_id,
        "startTime": started.isoformat(timespec="milliseconds").replace("+00:00", "Z"),
        "parentObservationId": f"{trace_id}-root",
        "isRootObservation": False,
        "name": name,
        "level": "DEFAULT",
        "statusMessage": None,
        "environment": "dev",
        "input": None,
        "output": None,
        "metadata": {},
        **fields,
    }


def root_span(
    name: str = "chat_request",
    trace_id: str = "t1",
    seconds: float = 0,
    *,
    question: str = "why does orders fail?",
    answer: str | None = "The pool is full.",
    refusal: str | None = None,
    citations: Any = CITED,
    stop: str | None = None,
    error: str | None = None,
    environment: str = "dev",
) -> dict[str, Any]:
    metadata = {}
    if citations is not None:
        text = citations if isinstance(citations, str) else json.dumps(citations)
        metadata["attributes.copilot.citations"] = text
    if refusal:
        metadata["attributes.copilot.refusal_reason"] = refusal
    if stop:
        metadata["attributes.copilot.stop_reason"] = stop
    return span(
        name,
        trace_id,
        seconds,
        id=f"{trace_id}-root",
        parentObservationId=None,
        isRootObservation=True,
        environment=environment,
        level="ERROR" if error else "DEFAULT",
        statusMessage=error,
        input=messages_json([{"role": "user", "content": question}]),
        output=None
        if answer is None
        else messages_json([{"role": "assistant", "content": answer}]),
        metadata=metadata,
    )


def search_span(trace_id: str = "t1", seconds: float = 1, chunks: Sequence[str] = (CHUNK,)):
    documents = json.dumps([{"id": c, "score": 0.5} for c in chunks])
    metadata = {"attributes.gen_ai.retrieval.documents": documents}
    return span("search runbooks", trace_id, seconds, metadata=metadata)


def model_span(messages: list[dict[str, Any]], trace_id: str = "t1", seconds: float = 2):
    return span("chat gpt-4.1-mini", trace_id, seconds, input=messages_json(messages))


def chat_messages(question: str, text: str = "check the connection pool") -> list[dict[str, Any]]:
    asked, chunks = _user_parts(question, [SearchHit(CHUNK, "d", "Checks", text, 0.5)])
    return [
        {"role": "system", "content": "SYSTEM PROMPT"},
        {"role": "user", "content": asked + chunks},
    ]


def chat_trace(trace_id: str = "t1", seconds: float = 0, **root: Any) -> list[dict[str, Any]]:
    """Newest first, as the endpoint returns them."""
    top = root_span(trace_id=trace_id, seconds=seconds, **root)
    question = root.get("question", "why does orders fail?")
    return [
        model_span(chat_messages(question), trace_id, seconds + 2),
        search_span(trace_id, seconds + 1),
        top,
    ]


def tool_message(call_id: str, text: str) -> dict[str, Any]:
    return {"role": "tool", "tool_call_id": call_id, "content": text}


def tool_request(call_id: str, name: str, arguments: str) -> dict[str, Any]:
    function = {"name": name, "arguments": arguments}
    call = {"id": call_id, "type": "function", "function": function}
    return {"role": "assistant", "content": None, "tool_calls": [call]}


def newest_batch(directory: Path) -> Batch:
    batches, unreadable = load_batches(directory)
    assert unreadable == []
    return max(batches, key=lambda b: b.created_at)


class FakeApi:
    """Serves spans as `LangfuseApi.list_spans` does."""

    def __init__(self, spans: list[dict[str, Any]], unreadable: Sequence[str] = ()) -> None:
        self._spans = spans
        self._unreadable = unreadable
        self.traces_read: list[str] = []
        self.names_read: list[str] = []

    def list_spans(self, *, start, end, trace_id=None, name=None):
        if trace_id is not None:
            self.traces_read.append(trace_id)
            if trace_id in self._unreadable:
                raise LangfuseError("HTTP 500")
        if name is not None:
            self.names_read.append(name)
        return [
            s
            for s in sorted(self._spans, key=lambda s: s["startTime"], reverse=True)
            if trace_id in (None, s["traceId"])
            and name in (None, s["name"])
            and start <= datetime.fromisoformat(s["startTime"]) < end
        ]

    def close(self) -> None:
        pass
