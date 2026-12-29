import os
import sys
from pathlib import Path

import anyio
import pytest

from agent.mcp_client import McpConnectError, http_headers, open_toolbox, stdio_params
from core.settings import McpServerSettings

ROOT = Path(__file__).resolve().parents[2]
STUB = str(ROOT / "tests" / "unit" / "stub_runbook_server.py")


def stdio(name="s", **kw):
    return McpServerSettings(
        name=name, transport="stdio", command=kw.pop("command", "python"), **kw
    )


def test_missing_forwarded_variable_names_the_variable():
    server = stdio("runbook_search", forward_env=("AZURE_SEARCH_API_KEY",))
    with pytest.raises(McpConnectError, match="AZURE_SEARCH_API_KEY"):
        stdio_params(server, {"PATH": "/bin"})


def test_stdio_child_gets_only_listed_variables():
    server = stdio(env={"LITERAL": "1"}, forward_env=("WANTED",))
    env = {"PATH": "/bin", "WANTED": "w", "SECRET_X": "nope", "AZURE_OPENAI_API_KEY": "k"}
    params = stdio_params(server, env)
    assert params.env == {"PATH": "/bin", "LITERAL": "1", "WANTED": "w"}


def test_optional_variables_are_passed_on_only_when_set():
    server = stdio(forward_env_optional=("PRESENT", "EMPTY", "MISSING"))
    params = stdio_params(server, {"PRESENT": "p", "EMPTY": "", "OTHER": "nope"})
    assert params.env == {"PRESENT": "p"}


def test_bearer_without_token_variable_names_it():
    server = McpServerSettings(
        name="my-server", transport="http", url="http://x/mcp", auth="bearer"
    )
    with pytest.raises(McpConnectError, match="MCP_MY_SERVER_TOKEN"):
        http_headers(server, {})


def test_bearer_header_built_from_the_token_variable():
    server = McpServerSettings(
        name="my-server", transport="http", url="http://x/mcp", auth="bearer"
    )
    assert http_headers(server, {"MCP_MY_SERVER_TOKEN": "t0k"}) == {"Authorization": "Bearer t0k"}
    open_server = McpServerSettings(name="o", transport="http", url="http://x/mcp")
    assert http_headers(open_server, {}) == {}


def test_nonexistent_command_raises_mcp_connect_error_without_hanging():
    async def scenario():
        with anyio.fail_after(15):
            async with open_toolbox([stdio("ghost", command="definitely-not-a-command")], {}, 5):
                pass

    with pytest.raises(McpConnectError, match="ghost"):
        anyio.run(scenario)


def _pythonpath_env():
    env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "tests" / "unit")])
    return env


def test_stub_server_tools_are_merged_and_callable():
    good = stdio("stub", command=sys.executable, args=(STUB,), forward_env=("PYTHONPATH",))

    async def scenario():
        with anyio.fail_after(30):
            async with open_toolbox([good], _pythonpath_env(), 20) as box:
                assert box.server_of("search_runbooks") == "stub"
                outcome = await box.call("search_runbooks", {"query": "orders"})
                assert not outcome.is_error and "chunk_id" in outcome.text

    anyio.run(scenario)


def test_one_failing_server_closes_the_ones_already_open():
    good = stdio("stub", command=sys.executable, args=(STUB,), forward_env=("PYTHONPATH",))
    bad = stdio("ghost", command="definitely-not-a-command")

    async def scenario():
        with anyio.fail_after(30):
            async with open_toolbox([good, bad], _pythonpath_env(), 20):
                pass

    with pytest.raises(McpConnectError, match="ghost"):
        anyio.run(scenario)


def test_repo_servers_start_from_a_plain_shell_environment(full_env):
    # A normal shell has PATH and the Azure variables but no PYTHONPATH.
    from core.settings import load_settings

    settings = load_settings(Path("config/settings.toml"), full_env)
    plain = {"PATH": "/usr/bin", **full_env}
    for server in settings.mcp_servers:
        assert stdio_params(server, plain).cwd == str(ROOT)


def test_repo_servers_get_the_tracing_variables_when_set(full_env):
    from core.settings import load_settings

    tracing = {
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "http://127.0.0.1:9/v1/traces",
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "x-a=1",
        "DEPLOYMENT_ENVIRONMENT": "test",
        "SERVICE_VERSION": "v1",
    }
    settings = load_settings(Path("config/settings.toml"), full_env)
    assert len(settings.mcp_servers) == 2
    for server in settings.mcp_servers:
        assert tracing.items() <= stdio_params(server, {**full_env, **tracing}).env.items()


def test_refused_http_connection_is_a_plain_error_naming_the_server():
    from mcp_stubs import free_port

    server = McpServerSettings(
        name="remote", transport="http", url=f"http://127.0.0.1:{free_port()}/mcp"
    )

    async def scenario():
        with anyio.fail_after(20):
            async with open_toolbox([server], {}, 5):
                pass

    with pytest.raises(McpConnectError, match="remote"):
        anyio.run(scenario)


def test_repo_servers_never_get_the_shield_variables(full_env):
    from core.settings import load_settings

    names = ("CONTENT_SAFETY_ENDPOINT", "CONTENT_SAFETY_API_KEY")
    env = {**full_env, **dict.fromkeys(names, "https://cs.example.com")}
    for server in load_settings(Path("config/settings.toml"), full_env).mcp_servers:
        child = stdio_params(server, env).env
        assert not set(names) & set(child) and "https://cs.example.com" not in child.values()
