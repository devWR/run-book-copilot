import functools
import logging
from collections.abc import Callable
from typing import Any, Protocol

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError

from core.index import VectorIndex
from core.models import SearchHit, SearchMode

# A prompt is not a limit: the cap on result size lives here.
MAX_TOP_K = 8

_log = logging.getLogger(__name__)


class Embedder(Protocol):
    def embed(self, texts: list[str]) -> list[list[float]]: ...


def _format_hit(hit: SearchHit) -> str:
    lines = [f"chunk_id: {hit.chunk_id}", f"heading_path: {hit.heading_path}"]
    if hit.context:
        lines.append(hit.context)
    lines += [f"score: {hit.score}", "content:", hit.content]
    return "\n".join(lines)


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
        k = min(wanted, MAX_TOP_K)
        vector = llm_factory().embed([query])[0]
        hits = index.search(query, vector, k, mode)
        if not hits:
            return "no matching chunks found"
        return "\n\n".join(_format_hit(h) for h in hits)

    return server
