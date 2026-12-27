from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from core.index import VectorIndex
from core.models import Chunk, IndexedChunk
from core.settings import ChunkingSettings
from ingestion.chunker import chunk_document


class Embedder(Protocol):
    @property
    def calls(self) -> int: ...

    def embed(self, texts: list[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class IngestReport:
    documents: int
    chunks: int
    upserted: int
    deleted: int
    llm_calls: int


def _read_corpus(corpus_dir: Path) -> list[tuple[str, str]]:
    # An empty read would mark every indexed chunk stale and wipe the index.
    if not corpus_dir.is_dir():
        raise ValueError(f"corpus directory {corpus_dir} does not exist")
    docs = []
    for path in sorted(corpus_dir.rglob("*.md")):
        document_id = path.relative_to(corpus_dir).as_posix()
        try:
            docs.append((document_id, path.read_text(encoding="utf-8")))
        except UnicodeDecodeError as e:
            raise ValueError(f"{document_id} is not valid UTF-8") from e
    if not docs:
        raise ValueError(f"no markdown files found in {corpus_dir}")
    return docs


def ingest(
    corpus_dir: Path,
    llm: Embedder,
    index: VectorIndex,
    chunking: ChunkingSettings,
    batch_size: int,
) -> IngestReport:
    docs = _read_corpus(corpus_dir)
    chunks: list[Chunk] = []
    for document_id, text in docs:
        chunks.extend(chunk_document(document_id, text, chunking.max_chars, chunking.overlap_chars))

    indexed: list[IndexedChunk] = []
    for i in range(0, len(chunks), batch_size):
        batch = chunks[i : i + batch_size]
        vectors = llm.embed([c.embed_text for c in batch])
        indexed.extend(IndexedChunk(c, v) for c, v in zip(batch, vectors, strict=True))

    # Upload before deleting: a failure in between leaves extra chunks for one run, never gaps.
    index.upsert(indexed)
    new_ids = {c.chunk_id for c in chunks}
    stale = index.list_chunk_ids() - new_ids
    index.delete(stale)

    return IngestReport(
        documents=len(docs),
        chunks=len(chunks),
        upserted=len(indexed),
        deleted=len(stale),
        llm_calls=llm.calls,
    )
