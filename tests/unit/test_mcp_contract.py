import json
import queue
import socket
import subprocess
import sys
import threading
from contextlib import asynccontextmanager

import anyio
import httpx
import pytest
from mcp import ClientSession, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client
from mcp_stubs import AZURE_ENV, ROOT, minimal_env, start_http

STUB_SERVER = str(ROOT / "tests" / "unit" / "stub_runbook_server.py")
TELEMETRY = [sys.executable, "-m", "mcp_servers.telemetry"]
RUNBOOK = [sys.executable, STUB_SERVER]
TELEMETRY_TOOLS = {"list_services", "query_metrics", "search_logs", "find_traces", "get_trace"}


@asynccontextmanager
async def session_for(transport: str, children, cmd: list[str], env: dict[str, str], errlog=None):
    if transport == "stdio":
        params = StdioServerParameters(command=cmd[0], args=cmd[1:], env=env, cwd=str(ROOT))
        ctx = stdio_client(params, errlog=errlog) if errlog else stdio_client(params)
    else:
        port = start_http(children, cmd, env)
        ctx = streamable_http_client(f"http://127.0.0.1:{port}/mcp")
    async with ctx as streams:
        async with ClientSession(streams[0], streams[1]) as session:
            await session.initialize()
            yield session


def text_of(result) -> str:
    return "\n".join(c.text for c in result.content if hasattr(c, "text"))


@pytest.mark.parametrize("transport", ["stdio", "http"])
def test_telemetry_contract(transport, backends, children):
    env = minimal_env(backends.env())

    async def scenario():
        with anyio.fail_after(20):
            async with session_for(transport, children, TELEMETRY, env) as s:
                tools = {t.name: t for t in (await s.list_tools()).tools}
                assert set(tools) == TELEMETRY_TOOLS
                assert "query" in tools["query_metrics"].input_schema["required"]
                ok = await s.call_tool("list_services", {})
                assert not ok.is_error
                assert "orders" in text_of(ok)
                refused = await s.call_tool(
                    "query_metrics", {"query": "up", "lookback_minutes": 61}
                )
                assert refused.is_error

    anyio.run(scenario)


@pytest.mark.parametrize("transport", ["stdio", "http"])
def test_runbook_search_contract(transport, children):
    env = minimal_env()

    async def scenario():
        with anyio.fail_after(20):
            async with session_for(transport, children, RUNBOOK, env) as s:
                tools = {t.name: t for t in (await s.list_tools()).tools}
                assert set(tools) == {"search_runbooks"}
                assert "query" in tools["search_runbooks"].input_schema["required"]
                ok = await s.call_tool("search_runbooks", {"query": "orders"})
                assert not ok.is_error
                assert "chunk_id: doc#0" in text_of(ok)
                refused = await s.call_tool("search_runbooks", {"query": "orders", "top_k": 0})
                assert refused.is_error

    anyio.run(scenario)


def test_stdio_stdout_is_protocol_only(backends, children):
    proc = subprocess.Popen(
        TELEMETRY,
        env=minimal_env(backends.env()),
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    children.append(proc)
    lines: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: [lines.put(ln) for ln in proc.stdout], daemon=True).start()
    messages = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "t", "version": "0"},
            },
        },
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list"},
    ]
    for m in messages:
        proc.stdin.write(json.dumps(m) + "\n")
    proc.stdin.flush()
    # A stray print would land on stdout before or between these responses.
    got = [lines.get(timeout=10) for _ in range(2)]
    proc.stdin.close()
    proc.wait(timeout=10)
    while not lines.empty():
        got.append(lines.get_nowait())
    for line in got:
        assert json.loads(line)["jsonrpc"] == "2.0", line
    assert "starting MCP server on stdio transport" in proc.stderr.read()


def test_telemetry_starts_with_near_empty_environment(backends, children):
    env = minimal_env(backends.env())
    env["AZURE_SEARCH_API_KEY"] = "should-not-be-read"

    async def scenario():
        with anyio.fail_after(20):
            async with session_for("stdio", children, TELEMETRY, env) as s:
                assert {t.name for t in (await s.list_tools()).tools} == TELEMETRY_TOOLS

    anyio.run(scenario)


def test_runbook_search_real_entry_point_starts_with_only_its_four_variables(children):
    runbook = [sys.executable, "-m", "mcp_servers.runbook_search"]

    async def scenario():
        with anyio.fail_after(20):
            async with session_for("stdio", children, runbook, minimal_env(AZURE_ENV)) as s:
                assert {t.name for t in (await s.list_tools()).tools} == {"search_runbooks"}

    anyio.run(scenario)

    for missing in AZURE_ENV:
        env = minimal_env({k: v for k, v in AZURE_ENV.items() if k != missing})
        done = subprocess.run(
            runbook, env=env, cwd=ROOT, capture_output=True, text=True, timeout=20, input=""
        )
        assert done.returncode != 0
        assert done.stdout == ""
        assert missing in done.stderr


def non_loopback_ip() -> str | None:
    """A local IPv4 address that a wildcard listener would be reachable on, proven by a control."""
    with socket.socket() as control:
        control.bind(("0.0.0.0", 0))
        control.listen()
        port = control.getsockname()[1]
        for target in ("10.255.255.255", "192.168.255.255", "172.16.255.255", "8.8.8.8"):
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe:
                try:
                    probe.connect((target, 1))
                except OSError:
                    continue
                ip = probe.getsockname()[0]
            if ip.startswith("127.") or ip == "0.0.0.0":
                continue
            try:
                socket.create_connection((ip, port), timeout=1).close()
            except OSError:
                continue
            return ip
    return None


def test_http_server_binds_loopback_by_default(backends, children):
    other = non_loopback_ip()
    if other is None:
        pytest.skip("no non-loopback IPv4 address on this host")
    port = start_http(children, TELEMETRY, minimal_env(backends.env()))
    assert httpx.get(f"http://127.0.0.1:{port}/mcp", timeout=5).status_code < 500
    # Some firewalls drop packets to a closed port instead of refusing, so a timeout counts too.
    with pytest.raises((httpx.ConnectError, httpx.ConnectTimeout)):
        httpx.get(f"http://{other}:{port}/mcp", timeout=2)
