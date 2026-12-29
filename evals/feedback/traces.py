"""Turns Langfuse spans back into the question, the answer and what the model saw.

A trace can be cut or have spans missing. Whatever cannot be read is left empty, so that one bad
trace does not stop the others.
"""

import json
import re
from collections.abc import Mapping, Sequence
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

from rag.models import Citation

ROOT_NAMES: dict[str, Literal["chat", "agent"]] = {"chat_request": "chat", "invoke_agent": "agent"}

_CITATIONS = TypeAdapter(tuple[Citation, ...])
_TYPE_NAME = re.compile(r"[A-Za-z_][\w.]*")


class FeedbackTrace(BaseModel):
    model_config = ConfigDict(frozen=True)

    trace_id: str
    root_span_id: str
    source: Literal["chat", "agent"]
    environment: str
    started_at: datetime
    question: str
    answer: str | None
    refusal_reason: str | None
    # None if the trace does not say, which is not the same as an answer without citations.
    citations: tuple[Citation, ...] | None
    stop_reason: str | None
    error: str | None
    evidence: str
    tool_calls: tuple[str, ...]
    documents: tuple[str, ...]
    cache_hit: str | None = None


def roots(spans: Sequence[Mapping[str, Any]]) -> list[FeedbackTrace]:
    """One per trace: a second root would make one answer count twice."""
    found: dict[str, FeedbackTrace] = {}
    for span in spans:
        source = ROOT_NAMES.get(span.get("name") or "")
        if (
            source is None
            or span.get("isRootObservation") is not True
            or span.get("traceId") in found
        ):
            continue
        try:
            root = FeedbackTrace(
                trace_id=span.get("traceId"),
                root_span_id=span.get("id"),
                source=source,
                environment=span.get("environment") or "default",
                started_at=span.get("startTime"),
                question=_text(span.get("input"), "user"),
                answer=_text(span.get("output"), "assistant") or None,
                refusal_reason=_attribute(span, "copilot.refusal_reason"),
                citations=_citations(_metadata(span, "copilot.citations")),
                stop_reason=_attribute(span, "copilot.stop_reason"),
                error=_error(span),
                evidence="",
                tool_calls=(),
                documents=(),
                cache_hit=_attribute(span, "copilot.cache.hit"),
            )
        except ValidationError:
            # Without an id or a start time nothing else of the trace can be read.
            continue
        found[root.trace_id] = root
    return list(found.values())


def rebuild(root: FeedbackTrace, spans: Sequence[Mapping[str, Any]]) -> FeedbackTrace:
    """Adds what the model saw, from the other spans of the same trace."""
    own = sorted(
        (s for s in spans if s.get("traceId") == root.trace_id),
        key=lambda s: s.get("startTime") or "",
    )
    model_inputs = [s.get("input") for s in own if (s.get("name") or "").startswith("chat ")]
    # Each model call repeats the messages before it, so the last one holds everything.
    last = model_inputs[-1] if model_inputs else None
    if root.source == "chat":
        evidence = _chunks(root.question, _text(last, "user"))
    else:
        evidence = "\n\n".join(
            p["response"] for p in _parts(last, "tool") if isinstance(p.get("response"), str)
        )
    return root.model_copy(
        update={
            "evidence": evidence,
            "tool_calls": tuple(
                f"{p.get('name')} {p.get('arguments')}"
                for p in _parts(last, "assistant")
                if p.get("type") == "tool_call"
            ),
            "documents": _documents(own),
        }
    )


def _chunks(question: str, message: str) -> str:
    header = "\n\nChunks:\n\n"
    # A question can hold the same header. Its text must not count as evidence.
    asked = f"Question: {question}{header}"
    if message.startswith(asked):
        return message.removeprefix(asked)
    return message.partition(header)[2]


def _documents(spans: Sequence[Mapping[str, Any]]) -> tuple[str, ...]:
    paths: dict[str, None] = {}
    for span in spans:
        retrieved = _loads(_attribute(span, "gen_ai.retrieval.documents"))
        for document in retrieved if isinstance(retrieved, list) else []:
            chunk_id = document.get("id") if isinstance(document, dict) else None
            if isinstance(chunk_id, str):
                paths[chunk_id.split("#", 1)[0]] = None
    return tuple(paths)


def _citations(value: Any) -> tuple[Citation, ...] | None:
    try:
        if isinstance(value, str):
            return _CITATIONS.validate_json(value)
        return _CITATIONS.validate_python(value) if isinstance(value, list) else None
    except ValidationError:
        return None


def _error(span: Mapping[str, Any]) -> str | None:
    if span.get("level") != "ERROR":
        return None
    # A span of another program could hold a full message, with a URL in it.
    message = span.get("statusMessage") or ""
    return message if _TYPE_NAME.fullmatch(message) else "unknown"


def _metadata(span: Mapping[str, Any], name: str) -> Any:
    metadata = span.get("metadata")
    return metadata.get(f"attributes.{name}") if isinstance(metadata, Mapping) else None


def _attribute(span: Mapping[str, Any], name: str) -> str | None:
    value = _metadata(span, name)
    return value if isinstance(value, str) else None


def _text(messages: Any, role: str) -> str:
    parts = _parts(messages, role)
    return "\n".join(p["content"] for p in parts if isinstance(p.get("content"), str))


def _parts(messages: Any, role: str) -> list[dict[str, Any]]:
    loaded = _loads(messages)
    return [
        part
        for message in (loaded if isinstance(loaded, list) else [])
        if isinstance(message, dict)
        and message.get("role") == role
        and isinstance(message.get("parts"), list)
        for part in message["parts"]
        if isinstance(part, dict)
    ]


def _loads(text: Any) -> Any:
    try:
        return json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return None
