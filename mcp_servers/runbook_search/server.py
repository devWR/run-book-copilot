import functools
import logging
import re
from collections.abc import Callable
from typing import Any, Protocol

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from core.index import VectorIndex
from core.models import SearchHit, SearchMode

# A prompt is not a limit: the cap on result size lives here.
MAX_TOP_K = 8
MAX_QUERY_CHARS = 1000
# Matches the telemetry default. Kept a constant: runbook chunks are already bounded by top_k.
MAX_RESULT_CHARS = 8000

# Room for the clamp note and the left-out note, so the total stays under the cap.
_NOTE_ROOM = 100

_log = logging.getLogger(__name__)

# Every line break of `str.splitlines`, because a reader may see one where a pattern does not.
_FORGED_HEADER = re.compile(r"(?:\A|(?<=[\n\r\v\f\x1c-\x1e\x85\u2028\u2029]))(?=chunk_id:)")
_WHITESPACE = re.compile(r"\s+")


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _body(text: str) -> str:
    """Readers split a result at the header lines, so only a real chunk may start with one."""
    return _FORGED_HEADER.sub(" ", text)


def _format_hit(hit: SearchHit) -> str:
    lines = [
        # Readers take an id up to the first space, so one with a space would not be a header.
        f"chunk_id: {_WHITESPACE.sub('_', hit.chunk_id)}",
        f"heading_path: {' '.join(hit.heading_path.splitlines())}",
    ]
    if hit.context:
        lines.append(_body(hit.context))
    lines += [f"score: {hit.score}", "content:", _body(hit.content)]
    return "\n".join(lines)


def _fit(blocks: list[str]) -> str:
    """Drop whole trailing chunks so every chunk id that is shown stays complete and citable."""
    kept: list[str] = []
    used = 0
    for block in blocks:
        cost = len(block) + (2 if kept else 0)
        if used + cost > MAX_RESULT_CHARS - _NOTE_ROOM:
            break
        kept.append(block)
        used += cost
    if not kept:
        room = MAX_RESULT_CHARS - _NOTE_ROOM
        kept = [f"{blocks[0][:room]}\n[chunk cut at {room} characters]"]
    text = "\n\n".join(kept)
    left = len(blocks) - len(kept)
    return text + f"\n\n[{left} more chunks left out]" if left else text


def create_server(
    index: VectorIndex,
    llm_factory: Callable[[], Embedder],
    mode: SearchMode,
    default_top_k: int,
) -> MCPServer:
    server = MCPServer("runbook_search")

    def guarded(fn: Callable[..., str]) -> Callable[..., str]:
        @functools.wraps(fn)
        def wrapper(*args: Any, **kwargs: Any) -> str:
            try:
                return fn(*args, **kwargs)
            except ToolError:
                raise
            except Exception as exc:
                # Azure exception text can carry the endpoint URL, so only the type is shown.
                name = type(exc).__name__
                _log.error("runbook search failed: %s", name)
                raise ToolError(f"runbook search failed: {name}") from None

        return wrapper

    @server.tool()
    @guarded
    def search_runbooks(query: str, top_k: int | None = None) -> str:
        """Search runbooks and service docs. Returns chunks with chunk ids to cite."""
        if not query.strip():
            raise ToolError("query must not be blank")
        wanted = default_top_k if top_k is None else top_k
        if wanted < 1:
            raise ToolError("top_k must be at least 1")
        if len(query) > MAX_QUERY_CHARS:
            raise ToolError(f"query is {len(query)} characters, the maximum is {MAX_QUERY_CHARS}")
        k = min(wanted, MAX_TOP_K)
        # A configured default above the ceiling is the operator's choice, not the caller's.
        note = f"top_k clamped to {MAX_TOP_K}\n" if top_k is not None and top_k > MAX_TOP_K else ""
        vector = llm_factory().embed([query])[0]
        hits = index.search(query, vector, k, mode)
        if not hits:
            return "no matching chunks found"
        return note + _fit([_format_hit(h) for h in hits])

    return server
