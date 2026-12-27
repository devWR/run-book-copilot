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


def test_front_matter_stripped_and_title_used_when_no_h1():
    md = "---\ntitle: Debug Services\nreviewers:\n- someone\n---\n\n## Overview\n\nBody text.\n"
    chunks = chunk_document("d.md", md, 2000, 200)
    assert [c.heading_path for c in chunks] == ["Debug Services > Overview"]
    assert all("reviewers" not in c.content and "---" not in c.content for c in chunks)


def test_front_matter_never_becomes_a_heading():
    md = "---\ntitle: Ignored\ndescription: some words\n---\n\n# Real title\n\nBody.\n"
    chunks = chunk_document("d.md", md, 2000, 200)
    assert [c.heading_path for c in chunks] == ["Real title"]
    assert [c.content for c in chunks] == ["Body."]


def test_chunks_without_letters_or_digits_are_dropped():
    chunks = chunk_document("d.md", "# T\n\n---\n\n## A\n\nText.", 2000, 200)
    assert [c.heading_path for c in chunks] == ["T > A"]
    assert [c.number for c in chunks] == [0]


def test_split_never_cuts_inside_a_code_fence():
    # Blank lines inside the fence are what made the old paragraph splitter cut code blocks.
    lines = [f"    key{i}: value{i}" + ("\n" if i % 10 == 9 else "") for i in range(40)]
    code = "```yaml\n" + "\n".join(lines) + "\n```"
    body = "word " * 300 + "\n\n" + code + "\n\n" + "tail " * 100
    chunks = chunk_document("d.md", f"# T\n\n{body}", 2000, 200)
    assert len(chunks) > 1
    fenced = [c for c in chunks if "```yaml" in c.content]
    assert len(fenced) == 1 and fenced[0].content.count("```") == 2
    assert "    key0: value0" in fenced[0].content
    assert "\n    key10: value10" in fenced[0].content


def test_metadata_line_becomes_context_for_every_chunk():
    md = (
        "# Old fix\n\nOwner: Team X. Last reviewed: 2022-01-01.\n\n## Fix\n\nRaise the pool to 200."
    )
    chunks = chunk_document("d.md", md, 2000, 200)
    assert [c.heading_path for c in chunks] == ["Old fix > Fix"]
    assert chunks[0].context == "Owner: Team X. Last reviewed: 2022-01-01."
    assert "Last reviewed: 2022-01-01." in chunks[0].embed_text
    assert "Raise the pool to 200." in chunks[0].embed_text


def test_metadata_removed_from_content_but_rest_of_section_kept():
    md = "# Runbook\n\nOwner: Team X. Last reviewed: 2026-11-01.\n\nUse this when slow.\n"
    [chunk] = chunk_document("d.md", md, 2000, 200)
    assert chunk.content == "Use this when slow." and chunk.context.startswith("Owner: Team X.")


def test_context_change_changes_chunk_id():
    a = chunk_document("d.md", "# R\n\nLast reviewed: 2026-01-01.\n\n## S\n\nBody.", 2000, 200)
    b = chunk_document("d.md", "# R\n\nLast reviewed: 2026-02-01.\n\n## S\n\nBody.", 2000, 200)
    assert a[0].chunk_id != b[0].chunk_id
