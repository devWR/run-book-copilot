"""In-memory stand-ins for LlmClient and VectorIndex, shared by the unit tests."""

from collections.abc import Iterable, Sequence

from adapters.azure.llm_client import CallLimitExceeded
from core.index import IndexStats
from core.models import IndexedChunk, SearchHit, SearchMode


class FakeIndex:
    def __init__(self) -> None:
        self.chunks: dict[str, IndexedChunk] = {}
        self.recreated = False
        self.dropped = False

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

    def stats(self) -> IndexStats:
        return IndexStats(len(self.chunks), 0, 0)


class FakeLlm:
    def __init__(self, max_calls: int, chat: list | None = None, dimensions: int = 3) -> None:
        self.max_calls = max_calls
        self.chat = list(chat or [])
        self.dimensions = dimensions
        self.calls = 0
        self.embedded: list[list[str]] = []
        self.last_messages: list[dict[str, str]] | None = None

    def _count(self) -> None:
        if self.calls >= self.max_calls:
            raise CallLimitExceeded(f"call limit of {self.max_calls} reached")
        self.calls += 1

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._count()
        self.embedded.append(list(texts))
        return [[0.0] * self.dimensions for _ in texts]

    def chat_structured(self, messages, response_model):
        self._count()
        self.last_messages = messages
        result = self.chat.pop(0)
        if isinstance(result, Exception):
            raise result
        return result
