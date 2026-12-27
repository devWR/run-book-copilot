import hashlib
import re

from markdown_it import MarkdownIt

from core.models import Chunk

_PATH_SEPARATOR = " > "
_PARAGRAPH_BREAK = "\n\n"
_md = MarkdownIt("commonmark")


def make_chunk_id(document_id: str, number: int, heading_path: str, content: str) -> str:
    digest = hashlib.sha256((heading_path + "\n" + content).encode("utf-8")).hexdigest()[:12]
    return f"{document_id}#{number}#{digest}"


def chunk_document(
    document_id: str, markdown: str, max_chars: int, overlap_chars: int
) -> list[Chunk]:
    sections = _sections(markdown)
    chunks: list[Chunk] = []
    for heading_path, body in sections:
        for piece in _split(body, max_chars, overlap_chars):
            number = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(document_id, number, heading_path, piece),
                    document_id=document_id,
                    number=number,
                    heading_path=heading_path,
                    content=piece,
                )
            )
    return chunks


def _sections(markdown: str) -> list[tuple[str, str]]:
    # The parser, not a regex, finds headings, so "# comment" lines in fenced code stay body text.
    tokens = _md.parse(markdown)
    lines = markdown.split("\n")
    headings: list[tuple[int, int, int, str]] = []  # (level, start, end, text)
    for i, tok in enumerate(tokens):
        if tok.type == "heading_open" and tok.map:
            text = tokens[i + 1].content.strip()
            headings.append((int(tok.tag[1:]), tok.map[0], tok.map[1], text))

    sections: list[tuple[str, str]] = []
    first_start = headings[0][1] if headings else len(lines)
    preamble = "\n".join(lines[:first_start]).strip()
    if preamble:
        sections.append(("", preamble))

    stack: list[tuple[int, str]] = []
    for idx, (level, _start, end, text) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, text))
        next_start = headings[idx + 1][1] if idx + 1 < len(headings) else len(lines)
        body = "\n".join(lines[end:next_start]).strip()
        if body:
            sections.append((_PATH_SEPARATOR.join(t for _, t in stack), body))
    return sections


def _split(body: str, max_chars: int, overlap_chars: int) -> list[str]:
    if len(body) <= max_chars:
        return [body]

    # Leaves room for the overlap prefix and its separator, so no piece exceeds max_chars.
    segment_size = max_chars - overlap_chars - len(_PARAGRAPH_BREAK)
    segments: list[str] = []
    for para in re.split(r"\n\s*\n", body):
        para = para.strip()
        if not para:
            continue
        segments.extend(para[i : i + segment_size] for i in range(0, len(para), segment_size))

    pieces: list[str] = []
    current = ""
    for seg in segments:
        candidate = f"{current}{_PARAGRAPH_BREAK}{seg}" if current else seg
        if len(candidate) <= max_chars:
            current = candidate
            continue
        pieces.append(current)
        tail = _overlap_tail(current, overlap_chars)
        current = f"{tail}{_PARAGRAPH_BREAK}{seg}" if tail else seg
    if current:
        pieces.append(current)
    return pieces


def _overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0:
        return ""
    tail = text[-overlap_chars:]
    match = re.search(r"\s", tail)
    if match:
        tail = tail[match.start() :]
    return tail.strip()
