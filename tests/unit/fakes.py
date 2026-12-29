"""In-memory stand-ins for LlmClient and VectorIndex, shared by the unit tests."""

import json
from collections.abc import Iterable, Sequence
from typing import Any

from adapters.azure.llm_client import CallLimitExceeded
from core.index import IndexStats
from core.models import IndexedChunk, SearchHit, SearchMode, ToolCall, ToolReply
from core.shield import ShieldVerdict
from core.usage import Usage


class FakeIndex:
    def __init__(self) -> None:
        self.chunks: dict[str, IndexedChunk] = {}
        self.recreated = False
        self.dropped = False
        self.rerank_error: Exception | None = None

    def ensure_index(self, recreate: bool = False) -> None:
        if recreate:
            self.chunks.clear()
            self.recreated = True

    def drop_index(self) -> None:
        self.chunks.clear()
        self.dropped = True

    def upsert(self, chunks: Sequence[IndexedChunk]) -> None:
        for c in chunks:
            self.chunks[c.chunk.chunk_id] = c

    def delete(self, chunk_ids: Iterable[str]) -> None:
        for cid in chunk_ids:
            self.chunks.pop(cid, None)

    def list_chunk_ids(self) -> set[str]:
        return set(self.chunks)

    def search(self, text: str, vector: list[float], k: int, mode: SearchMode) -> list[SearchHit]:
        hits = []
        for rank, c in enumerate(list(self.chunks.values())[:k]):
            ch = c.chunk
            hits.append(
                SearchHit(
                    ch.chunk_id,
                    ch.document_id,
                    ch.heading_path,
                    ch.content,
                    1.0 / (rank + 1),
                    ch.context,
                )
            )
        return hits

    def search_reranked(self, text: str, vector: list[float], k: int) -> list[SearchHit]:
        """The plain results in reverse, so a test can tell the two apart."""
        if self.rerank_error is not None:
            raise self.rerank_error
        return self.search(text, vector, len(self.chunks), "hybrid")[::-1][:k]

    def stats(self) -> IndexStats:
        return IndexStats(len(self.chunks), 0, 0)


class FakeLlm:
    def __init__(self, max_calls: int, chat: list | None = None, dimensions: int = 3) -> None:
        self.max_calls = max_calls
        self.chat = list(chat or [])
        self.dimensions = dimensions
        self.calls = 0
        self.usage: dict[str, Usage] = {}
        self.embedded: list[list[str]] = []
        self.chat_deployment = "strong"
        self.asked_deployments: list[str] = []
        self.last_messages: list[dict[str, str]] | None = None
        self.tool_calls_seen: list[tuple[list[dict[str, Any]], list[dict[str, Any]] | None]] = []

    def _count(self) -> None:
        if self.calls >= self.max_calls:
            raise CallLimitExceeded(f"call limit of {self.max_calls} reached")
        self.calls += 1
        # Every fake call reads 100 tokens and writes 10, so a test can add them up.
        self.usage = {"fake": self.usage.get("fake", Usage()) + Usage(1, 100, 0, 10)}

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._count()
        self.embedded.append(list(texts))
        return [[0.0] * self.dimensions for _ in texts]

    def chat_structured(self, messages, response_model, prompt_chars=None, deployment=None):
        self._count()
        self.asked_deployments.append(deployment or self.chat_deployment)
        self.last_messages = messages
        result = self.chat.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def chat_text(self, messages, temperature=None):
        self._count()
        self.last_messages = messages
        result = self.chat.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result

    def chat_with_tools(self, messages, tools, response_model, prompt_chars=None):
        self._count()
        self.tool_calls_seen.append((list(messages), tools))
        result = self.chat.pop(0)
        if isinstance(result, BaseException):
            raise result
        return result


def tool_reply(*calls: tuple[str, str, dict], tokens: int = 100) -> ToolReply:
    """Each call is (call id, tool name, arguments)."""
    tool_calls = tuple(ToolCall(cid, name, json.dumps(args)) for cid, name, args in calls)
    message = {
        "role": "assistant",
        "content": None,
        "tool_calls": [
            {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": c.arguments}}
            for c in tool_calls
        ],
    }
    return ToolReply(tool_calls=tool_calls, parsed=None, total_tokens=tokens, message=message)


def answer_reply(model_answer, tokens: int = 100) -> ToolReply:
    message = {"role": "assistant", "content": model_answer.model_dump_json()}
    return ToolReply(tool_calls=(), parsed=model_answer, total_tokens=tokens, message=message)


class FakeShield:
    """Flags every text that holds "ATTACK". An `error` is raised instead, with its flags."""

    def __init__(self, error: Exception | None = None) -> None:
        self.error = error
        self.seen: list[tuple[str | None, list[str]]] = []
        self.closed = False

    def check(self, question: str | None, documents: Sequence[str]) -> ShieldVerdict:
        self.seen.append((question, list(documents)))
        if self.error is not None:
            raise self.error
        return ShieldVerdict("ATTACK" in (question or ""), tuple("ATTACK" in d for d in documents))

    def close(self) -> None:
        self.closed = True
