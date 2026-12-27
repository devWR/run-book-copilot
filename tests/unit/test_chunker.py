from ingestion.chunker import chunk_document

DOC = """# Orders latency

Intro text.

## Diagnosis

Check spans.

### Database

```bash
# this is a bash comment, not a heading
psql -c 'select 1'
```

## Empty

### Child

Child body.
"""


def test_heading_paths():
    chunks = chunk_document("runbooks/orders-latency.md", DOC, 2000, 200)
    assert [c.heading_path for c in chunks] == [
        "Orders latency",
        "Orders latency > Diagnosis",
        "Orders latency > Diagnosis > Database",
        "Orders latency > Empty > Child",
    ]


def test_code_fence_hash_is_not_a_heading():
    chunks = chunk_document("d.md", DOC, 2000, 200)
    db = chunks[2]
    assert "# this is a bash comment" in db.content
    assert "psql" in db.content


def test_content_excludes_heading_line():
    chunks = chunk_document("d.md", DOC, 2000, 200)
    assert chunks[1].content == "Check spans."


def test_preamble_has_empty_path():
    chunks = chunk_document("d.md", "Lead text.\n\n# Title\n\nBody.", 2000, 200)
    assert chunks[0].heading_path == "" and chunks[0].content == "Lead text."
    assert chunks[1].heading_path == "Title"


def test_ids_are_stable_and_numbered():
    a = chunk_document("d.md", DOC, 2000, 200)
    b = chunk_document("d.md", DOC, 2000, 200)
    assert [c.chunk_id for c in a] == [c.chunk_id for c in b]
    assert [c.number for c in a] == [0, 1, 2, 3]
    assert a[0].chunk_id.startswith("d.md#0#") and len(a[0].chunk_id.split("#")[2]) == 12
    assert all(c.document_id == "d.md" for c in a)


def test_content_change_changes_only_that_id():
    a = chunk_document("d.md", DOC, 2000, 200)
    b = chunk_document("d.md", DOC.replace("Check spans.", "Check traces."), 2000, 200)
    assert a[1].chunk_id != b[1].chunk_id
    assert a[0].chunk_id == b[0].chunk_id


def test_long_section_split_with_overlap():
    body = "\n\n".join(f"Paragraph {i} " + "word " * 60 for i in range(10))
    chunks = chunk_document("d.md", f"# T\n\n{body}", 500, 100)
    assert len(chunks) > 1
    assert all(len(c.content) <= 500 for c in chunks)
    assert all(c.heading_path == "T" for c in chunks)
    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert nxt.content[:40].strip() in prev.content
    for i in range(10):
        assert any(f"Paragraph {i} " in c.content for c in chunks)


def test_single_huge_paragraph_is_hard_cut():
    chunks = chunk_document("d.md", "# T\n\n" + "x" * 1300, 500, 100)
    assert all(len(c.content) <= 500 for c in chunks) and len(chunks) >= 3
    assert sum(c.content.count("x") for c in chunks) >= 1300
