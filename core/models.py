from dataclasses import dataclass
from typing import Literal

SearchMode = Literal["vector", "hybrid"]


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    document_id: str
    number: int
    heading_path: str
    content: str

    @property
    def embed_text(self) -> str:
        # The heading path carries context that a short section body lacks.
        if not self.heading_path:
            return self.content
        return f"{self.heading_path}\n\n{self.content}"


@dataclass(frozen=True)
class IndexedChunk:
    chunk: Chunk
    vector: list[float]


@dataclass(frozen=True)
class SearchHit:
    chunk_id: str
    document_id: str
    heading_path: str
    content: str
    score: float
