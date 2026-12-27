from pathlib import Path

import pytest

from adapters.azure.llm_client import CallLimitExceeded
from core.models import Chunk, IndexedChunk
from core.settings import ChunkingSettings
from fakes import FakeIndex, FakeLlm
from ingestion.pipeline import ingest

CHUNKING = ChunkingSettings(max_chars=2000, overlap_chars=200)


def _write(root: Path, rel: str, text: str) -> None:
    p = root / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


@pytest.fixture
def tmp_corpus(tmp_path: Path) -> Path:
    _write(tmp_path, "runbooks/a.md", "# A\n\nAlpha body.\n\n## Fix\n\nRestart it.\n")
    _write(tmp_path, "services/b.md", "# B\n\nBeta body.\n")
    _write(tmp_path, "notes.txt", "not markdown")
    return tmp_path


@pytest.fixture
def corpus_40(tmp_path: Path) -> Path:
    body = "\n\n".join(f"## S{i}\n\nSection {i} body." for i in range(40))
    _write(tmp_path, "big.md", f"# Big\n\n{body}\n")
    return tmp_path


def test_second_run_same_files_no_duplicates(tmp_corpus):
    idx = FakeIndex()
    r1 = ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    ids1 = idx.list_chunk_ids()
    r2 = ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    assert idx.list_chunk_ids() == ids1
    assert r2.deleted == 0 and r2.chunks == r1.chunks == 3 and r1.documents == 2


def test_edited_section_replaces_old_chunk(tmp_corpus):
    idx = FakeIndex()
    ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    old_id = next(c for c in idx.list_chunk_ids() if c.startswith("runbooks/a.md#1#"))
    _write(tmp_corpus, "runbooks/a.md", "# A\n\nAlpha body.\n\n## Fix\n\nRestart the pod.\n")
    r = ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    assert old_id not in idx.list_chunk_ids() and r.deleted == 1
    assert len(idx.list_chunk_ids()) == 3


def test_removed_document_chunks_deleted(tmp_corpus):
    idx = FakeIndex()
    ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    (tmp_corpus / "runbooks/a.md").unlink()
    r = ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    assert not any(cid.startswith("runbooks/a.md#") for cid in idx.list_chunk_ids())
    assert r.deleted == 2


def test_document_id_is_relative_posix_path(tmp_corpus):
    idx = FakeIndex()
    ingest(tmp_corpus, FakeLlm(max_calls=50), idx, CHUNKING, 16)
    assert any(cid.startswith("runbooks/a.md#0#") for cid in idx.list_chunk_ids())
    assert not any("notes.txt" in cid for cid in idx.list_chunk_ids())


def test_embeds_heading_path_with_content(tmp_corpus):
    llm = FakeLlm(max_calls=50)
    ingest(tmp_corpus, llm, FakeIndex(), CHUNKING, 16)
    assert "A > Fix\n\nRestart it." in llm.embedded[0]


def test_batches_embed_calls(corpus_40):
    llm = FakeLlm(max_calls=50)
    r = ingest(corpus_40, llm, FakeIndex(), CHUNKING, 16)
    assert r.chunks == 40 and r.llm_calls == 3 and r.upserted == 40


def test_limit_stops_run_without_deleting(corpus_40):
    idx = FakeIndex()
    stale = IndexedChunk(Chunk("old.md#0#aaaaaaaaaaaa", "old.md", 0, "", "x"), [0.0] * 3)
    idx.upsert([stale])
    with pytest.raises(CallLimitExceeded):
        ingest(corpus_40, FakeLlm(max_calls=1), idx, CHUNKING, 16)
    assert stale.chunk.chunk_id in idx.list_chunk_ids()


def test_non_utf8_file_names_the_path(tmp_path):
    (tmp_path / "bad.md").write_bytes(b"# T\n\n\xff\xfe broken")
    with pytest.raises(ValueError, match="bad.md"):
        ingest(tmp_path, FakeLlm(max_calls=5), FakeIndex(), CHUNKING, 16)


def test_missing_corpus_dir_refuses_to_run(tmp_path):
    idx = FakeIndex()
    idx.upsert([IndexedChunk(Chunk("a.md#0#aaaaaaaaaaaa", "a.md", 0, "", "x"), [0.0])])
    with pytest.raises(ValueError, match="does not exist"):
        ingest(tmp_path / "nope", FakeLlm(max_calls=5), idx, CHUNKING, 16)
    assert idx.list_chunk_ids() == {"a.md#0#aaaaaaaaaaaa"}


def test_corpus_without_markdown_refuses_to_run(tmp_path):
    (tmp_path / "notes.txt").write_text("x")
    with pytest.raises(ValueError, match="no markdown"):
        ingest(tmp_path, FakeLlm(max_calls=5), FakeIndex(), CHUNKING, 16)
