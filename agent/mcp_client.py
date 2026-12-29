import re
from collections.abc import AsyncIterator, Mapping, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import anyio
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from agent.tools import ToolRegistry
from core.settings import McpServerSettings

ROOT = Path(__file__).resolve().parents[1]
_BASE_VARIABLES = ("PATH", "SYSTEMROOT", "PYTHONPATH")


class McpConnectError(RuntimeError):
    """The message names a server or a variable, never an endpoint."""


def stdio_params(server: McpServerSettings, env: Mapping[str, str]) -> StdioServerParameters:
    # A child gets only what its entry lists: the agent's own environment holds other secrets.
    child = {k: env[k] for k in _BASE_VARIABLES if k in env}
    child.update(server.env)
    for name in server.forward_env:
        if name not in env:
            raise McpConnectError(f"MCP server {server.name} needs the environment variable {name}")
        child[name] = env[name]
    child.update({k: env[k] for k in server.forward_env_optional if env.get(k)})
    assert server.command is not None
    return StdioServerParameters(
        command=server.command, args=list(server.args), env=child, cwd=str(ROOT)
    )


def http_headers(server: McpServerSettings, env: Mapping[str, str]) -> dict[str, str]:
    if server.auth != "bearer":
        return {}
    variable = f"MCP_{re.sub(r'[^A-Za-z0-9]', '_', server.name).upper()}_TOKEN"
    token = env.get(variable)
    if not token:
        raise McpConnectError(f"MCP server {server.name} needs the environment variable {variable}")
    return {"Authorization": f"Bearer {token}"}


def _leaf_name(exc: BaseException) -> str:
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return type(exc).__name__


@asynccontextmanager
async def open_toolbox(
    servers: Sequence[McpServerSettings],
    env: Mapping[str, str],
    connect_timeout_s: float,
    tool_timeout_s: float = 30.0,
) -> AsyncIterator[ToolRegistry]:
    # Closed by hand, not with `async with`: a transport's task group wraps an exception that
    # passes through it in an ExceptionGroup, and callers need the plain error.
    stack = AsyncExitStack()
    try:
        connected = {}
        for server in servers:
            try:
                # A timeout scope must not wrap the enter calls: the transports start task groups
                # that outlive the scope, and anyio rejects that nesting.
                if server.transport == "stdio":
                    streams = await stack.enter_async_context(
                        stdio_client(stdio_params(server, env))
                    )
                else:
                    assert server.url is not None
                    client = create_mcp_http_client(headers=http_headers(server, env))
                    await stack.enter_async_context(client)
                    streams = await stack.enter_async_context(
                        streamable_http_client(server.url, http_client=client)
                    )
                session = await stack.enter_async_context(ClientSession(streams[0], streams[1]))
                with anyio.fail_after(connect_timeout_s):
                    await session.initialize()
                    tools = (await session.list_tools()).tools
            except McpConnectError:
                raise
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as exc:
                # A transport reports its real error only when its task group exits, and until
                # then this task just sees a cancellation. Closing the stack surfaces the error.
                cause: BaseException = exc
                try:
                    await stack.aclose()
                except Exception as closed:
                    cause = closed
                raise McpConnectError(
                    f"could not connect to MCP server {server.name}: {_leaf_name(cause)}"
                ) from None
            connected[server.name] = (session, tools)
        registry = ToolRegistry(connected, tool_timeout_s)
    except BaseException:
        try:
            await stack.aclose()
        except Exception:
            # The transport's own close error (an ExceptionGroup) must not replace the error
            # that is already on its way out.
            pass
        raise
    try:
        yield registry
    finally:
        await stack.aclose()
