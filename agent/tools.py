from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import anyio


class ToolConflict(RuntimeError):
    pass


@dataclass(frozen=True)
class ToolOutcome:
    text: str
    is_error: bool


class ToolBox(Protocol):
    specs: list[dict[str, Any]]

    def server_of(self, tool: str) -> str | None: ...

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolOutcome: ...


class ToolRegistry:
    """Merges the tools of several MCP sessions into one list and routes each call back."""

    def __init__(
        self, servers: Mapping[str, tuple[Any, list[Any]]], tool_timeout_s: float = 30.0
    ) -> None:
        self._timeout = tool_timeout_s
        self._owner: dict[str, tuple[str, Any]] = {}
        self.specs: list[dict[str, Any]] = []
        for server, (session, tools) in servers.items():
            for t in tools:
                if t.name in self._owner:
                    raise ToolConflict(
                        f"tool {t.name!r} is offered by both {self._owner[t.name][0]} and {server}"
                    )
                self._owner[t.name] = (server, session)
                self.specs.append(
                    {
                        "type": "function",
                        "function": {
                            "name": t.name,
                            "description": t.description or "",
                            "parameters": t.input_schema,
                        },
                    }
                )

    def server_of(self, tool: str) -> str | None:
        owner = self._owner.get(tool)
        return owner[0] if owner else None

    async def call(self, name: str, arguments: dict[str, Any]) -> ToolOutcome:
        owner = self._owner.get(name)
        if owner is None:
            return ToolOutcome(f"unknown tool {name!r}", True)
        try:
            # A server that never answers would hold the run, and a fault, open for good.
            with anyio.fail_after(self._timeout):
                result = await owner[1].call_tool(name, arguments)
        except Exception as exc:
            # The message of a transport error can carry a URL, so only the type is passed on.
            return ToolOutcome(f"tool call failed: {type(exc).__name__}", True)
        text = "\n".join(c.text for c in result.content if hasattr(c, "text"))
        return ToolOutcome(text, bool(result.is_error))
