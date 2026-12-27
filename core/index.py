from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from core.models import IndexedChunk, SearchHit, SearchMode


@dataclass(frozen=True)
class IndexStats:
    document_count: int
    storage_bytes: int
    vector_bytes: int


class VectorIndex(Protocol):
    def ensure_index(self, recreate: bool = False) -> None: ...

    def upsert(self, chunks: Sequence[IndexedChunk]) -> None: ...

    def delete(self, chunk_ids: Iterable[str]) -> None: ...

    def list_chunk_ids(self) -> set[str]: ...

    def search(
        self, text: str, vector: list[float], k: int, mode: SearchMode
    ) -> list[SearchHit]: ...

    def stats(self) -> IndexStats: ...
