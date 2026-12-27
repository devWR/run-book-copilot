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
    # Document-level line (owner, last reviewed) shown with every chunk of the document.
    context: str = ""

    @property
    def embed_text(self) -> str:
        # Heading path and context carry meaning a short section body lacks on its own.
        return "\n\n".join(p for p in (self.heading_path, self.context, self.content) if p)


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
    context: str = ""
