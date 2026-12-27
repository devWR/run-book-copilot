import hashlib
import re

from markdown_it import MarkdownIt

from core.models import Chunk

_PATH_SEPARATOR = " > "
_BLOCK_BREAK = "\n\n"
_md = MarkdownIt("commonmark")

_FRONT_MATTER = re.compile(r"\A---[ \t]*\n(.*?)\n(?:---|\.\.\.)[ \t]*(?:\n|\Z)", re.DOTALL)
_TITLE = re.compile(r"^title:\s*(.+?)\s*$", re.MULTILINE)
_METADATA = re.compile(r"\bLast reviewed:", re.IGNORECASE)
_METADATA_MAX_CHARS = 300


def make_chunk_id(
    document_id: str, number: int, heading_path: str, content: str, context: str = ""
) -> str:
    source = f"{context}\n{heading_path}\n{content}".encode()
    return f"{document_id}#{number}#{hashlib.sha256(source).hexdigest()[:12]}"


def chunk_document(
    document_id: str, markdown: str, max_chars: int, overlap_chars: int
) -> list[Chunk]:
    title, body = _split_front_matter(markdown)
    sections, context = _sections(body, title)
    chunks: list[Chunk] = []
    for heading_path, units in sections:
        for piece in _pack(units, max_chars, overlap_chars):
            if not any(ch.isalnum() for ch in piece):
                continue
            number = len(chunks)
            chunks.append(
                Chunk(
                    chunk_id=make_chunk_id(document_id, number, heading_path, piece, context),
                    document_id=document_id,
                    number=number,
                    heading_path=heading_path,
                    content=piece,
                    context=context,
                )
            )
    return chunks


def _split_front_matter(markdown: str) -> tuple[str, str]:
    # Left in, YAML front matter parses as text, and its closing "---" turns it into a heading.
    match = _FRONT_MATTER.match(markdown)
    if not match:
        return "", markdown
    title = _TITLE.search(match.group(1))
    return (title.group(1).strip().strip("\"'") if title else ""), markdown[match.end() :]


def _sections(markdown: str, title: str) -> tuple[list[tuple[str, list[str]]], str]:
    # The parser, not a regex, finds headings and blocks, so fenced code stays intact.
    tokens = _md.parse(markdown)
    lines = markdown.split("\n")

    def text(start: int, end: int) -> str:
        return "\n".join(lines[start:end]).strip("\n").rstrip()

    headings: list[tuple[int, int, int, str]] = []  # (level, start, end, text)
    blocks: list[tuple[int, int, str]] = []  # (start, end, token type)
    for i, tok in enumerate(tokens):
        if tok.level != 0 or not tok.map or tok.nesting < 0:
            continue
        if tok.type == "heading_open":
            headings.append(
                (int(tok.tag[1:]), tok.map[0], tok.map[1], tokens[i + 1].content.strip())
            )
        else:
            blocks.append((tok.map[0], tok.map[1], tok.type))

    context = ""
    if blocks:
        start, end, kind = blocks[0]
        first = text(start, end)
        if (
            kind == "paragraph_open"
            and _METADATA.search(first)
            and len(first) <= _METADATA_MAX_CHARS
        ):
            context = " ".join(first.split())
            blocks = blocks[1:]

    root = [title] if title and not any(level == 1 for level, *_ in headings) else []
    boundaries = [h[1] for h in headings] + [len(lines)]

    def units_between(start: int, end: int) -> list[str]:
        return [u for b0, b1, _ in blocks if start <= b0 and b1 <= end if (u := text(b0, b1))]

    sections: list[tuple[str, list[str]]] = []
    preamble = units_between(0, boundaries[0])
    if preamble:
        sections.append((_PATH_SEPARATOR.join(root), preamble))

    stack: list[tuple[int, str]] = []
    for idx, (level, _start, end, heading) in enumerate(headings):
        while stack and stack[-1][0] >= level:
            stack.pop()
        stack.append((level, heading))
        units = units_between(end, boundaries[idx + 1])
        if units:
            sections.append((_PATH_SEPARATOR.join(root + [t for _, t in stack]), units))
    return sections, context


def _pack(units: list[str], max_chars: int, overlap_chars: int) -> list[str]:
    whole = _BLOCK_BREAK.join(units)
    if len(whole) <= max_chars:
        return [whole]

    # Leaves room for the overlap prefix and its separator, so no piece exceeds max_chars.
    segment_size = max_chars - overlap_chars - len(_BLOCK_BREAK)
    segments: list[str] = []
    for unit in units:
        segments.extend([unit] if len(unit) <= segment_size else _cut(unit, segment_size))

    pieces: list[str] = []
    current = ""
    for seg in segments:
        candidate = f"{current}{_BLOCK_BREAK}{seg}" if current else seg
        if len(candidate) <= max_chars:
            current = candidate
            continue
        pieces.append(current)
        tail = _overlap_tail(current, overlap_chars)
        current = f"{tail}{_BLOCK_BREAK}{seg}" if tail else seg
    if current:
        pieces.append(current)
    return pieces


def _cut(unit: str, size: int) -> list[str]:
    # An oversized block is cut at line breaks first, so code keeps whole lines and indentation.
    parts: list[str] = []
    current = ""
    for line in unit.split("\n"):
        while len(line) > size:
            cut = line.rfind(" ", 0, size)
            cut = cut if cut > 0 else size
            if current:
                parts.append(current)
                current = ""
            parts.append(line[:cut])
            line = line[cut:].lstrip(" ")
        candidate = f"{current}\n{line}" if current else line
        if len(candidate) <= size:
            current = candidate
        else:
            parts.append(current)
            current = line
    if current:
        parts.append(current)
    return parts


def _overlap_tail(text: str, overlap_chars: int) -> str:
    if overlap_chars <= 0:
        return ""
    tail = text[-overlap_chars:]
    match = re.search(r"\s", tail)
    if match:
        tail = tail[match.start() :]
    return tail.strip()
