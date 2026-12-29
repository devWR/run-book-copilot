"""Traces that continue in real server processes, sent to a loopback collector."""

import json
import socket
import subprocess
import sys

import anyio
from mcp.client.stdio import PROCESS_TERMINATION_TIMEOUT
from mcp_stubs import AZURE_ENV, ROOT, StubBackends, minimal_env, start_http
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from otlp_collector import Collector, ReceivedSpan

from agent.mcp_client import open_toolbox
from core.settings import McpServerSettings, load_settings
from core.tracing import ExperimentItem, configure_tracing, experiment_item, question_span

SECRET = "sk-lf-very-secret"
ITEM = ExperimentItem("exp-1", "run", "ds-1", "item-1")
EXPERIMENT_NAMES = (
    "langfuse.experiment.id",
    "langfuse.experiment.name",
    "langfuse.experiment.dataset.id",
    "langfuse.experiment.item.id",
    "langfuse.experiment.item.root_observation_id",
)
# These children reach only loopback stubs, so a proxy of the machine must not get their requests.
NO_PROXY = {"NO_PROXY": "127.0.0.1"}


def tracing_env(url: str) -> dict[str, str]:
    return {
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": url,
        "OTEL_EXPORTER_OTLP_TRACES_HEADERS": f"Authorization=Bearer%20{SECRET}",
        "DEPLOYMENT_ENVIRONMENT": "test",
        "SERVICE_VERSION": "v-test",
    }


def azure_env(backends: StubBackends) -> dict[str, str]:
    # The stub refuses the embedding, so the real server runs without reaching Azure.
    return {**AZURE_ENV, "AZURE_OPENAI_ENDPOINT": backends.url}


def configured_servers(backends: StubBackends, env: dict[str, str]) -> list[McpServerSettings]:
    """The servers as the agent and the evals start them, but with stub backends."""
    settings = load_settings(ROOT / "config" / "settings.toml", env)
    own = {"telemetry": backends.env()}
    return [
        s.model_copy(update={"command": sys.executable, "env": {**own.get(s.name, {}), **NO_PROXY}})
        for s in settings.mcp_servers
    ]


def check_trace(
    received: list[ReceivedSpan],
    client: InMemorySpanExporter,
    expected: dict[str, tuple[str, str]],
    item: ExperimentItem | None = None,
) -> None:
    """`expected` maps each server span to its service and its parent span."""
    assert {s.name: s.service for s in received} == {k: v[0] for k, v in expected.items()}
    assert len(received) == len(expected)
    sent = {s.name: s for s in client.get_finished_spans()}
    root = sent["invoke_agent"]
    ids = {f"{s.context.span_id:016x}": s.name for s in sent.values()}
    ids |= {s.span_id: s.name for s in received}
    assert {s.name: ids[s.parent_id] for s in received} == {k: v[1] for k, v in expected.items()}
    for s in received:
        assert s.trace_id == f"{root.context.trace_id:032x}"
        assert s.attributes["session.id"] == root.attributes["session.id"]
        assert s.attributes["langfuse.version"] == "v-test"
        assert s.attributes["deployment.environment.name"] == "test"
        assert s.attributes["langfuse.trace.name"] == "invoke_agent"
        if item is not None:
            assert [s.attributes[n] for n in EXPERIMENT_NAMES] == [
                item.experiment_id,
                item.experiment_name,
                item.dataset_id,
                item.item_id,
                f"{root.context.span_id:016x}",
            ]


def test_stdio_servers_trace_only_calls_from_a_traced_client(
    fresh_tracing: None, collector: Collector, backends: StubBackends
) -> None:
    env = {**minimal_env(azure_env(backends)), **tracing_env(collector.url)}
    client = InMemorySpanExporter()

    async def scenario() -> None:
        with anyio.fail_after(40):
            async with open_toolbox(configured_servers(backends, env), env, 20) as box:
                # Eval commands do this: the servers get the endpoint, the client has tracing off.
                assert not (await box.call("list_services", {})).is_error
                assert (await box.call("search_runbooks", {"query": "x"})).is_error

                assert configure_tracing("agent", {}, exporter=client)
                with experiment_item(ITEM), question_span("invoke_agent", "agent", "why?"):
                    for tool, query in [
                        ("query_metrics", "up"),
                        ("search_logs", '{a="b"}'),
                        ("find_traces", "{}"),
                    ]:
                        assert not (await box.call(tool, {"query": query})).is_error
                    assert (await box.call("search_runbooks", {"query": "x"})).is_error

    anyio.run(scenario)

    # The servers have exited, so nothing can arrive later.
    telemetry, runbook = "mcp-telemetry", "mcp-runbook-search"
    embeddings = f"embeddings {embedding_deployment(env)}"
    check_trace(
        collector.spans(),
        client,
        {
            "tools/call query_metrics": (telemetry, "MCP send tools/call query_metrics"),
            "GET prometheus": (telemetry, "tools/call query_metrics"),
            "tools/call search_logs": (telemetry, "MCP send tools/call search_logs"),
            "GET loki": (telemetry, "tools/call search_logs"),
            "tools/call find_traces": (telemetry, "MCP send tools/call find_traces"),
            "GET tempo": (telemetry, "tools/call find_traces"),
            "tools/call search_runbooks": (runbook, "MCP send tools/call search_runbooks"),
            embeddings: (runbook, "tools/call search_runbooks"),
        },
        ITEM,
    )
    assert {headers["authorization"] for _, headers, _ in collector.requests} == {
        f"Bearer {SECRET}"
    }


def embedding_deployment(env: dict[str, str]) -> str:
    return load_settings(ROOT / "config" / "settings.toml", env).azure_openai.embedding_deployment


def test_http_server_traces_only_calls_from_a_traced_client(
    fresh_tracing: None, collector: Collector, backends: StubBackends, children: list
) -> None:
    env = minimal_env({**backends.env(), **NO_PROXY, **tracing_env(collector.url)})
    port = start_http(children, [sys.executable, "-m", "mcp_servers.telemetry"], env)
    server = McpServerSettings(
        name="telemetry", transport="http", url=f"http://127.0.0.1:{port}/mcp"
    )
    client = InMemorySpanExporter()

    async def scenario() -> None:
        with anyio.fail_after(20):
            async with open_toolbox([server], {}, 10) as box:
                assert not (await box.call("list_services", {})).is_error
                assert configure_tracing("agent", {}, exporter=client)
                with question_span("invoke_agent", "agent", "why?"):
                    assert not (await box.call("query_metrics", {"query": "up"})).is_error

    anyio.run(scenario)

    # Spans leave in the order they end, so a span of the untraced call would be here too.
    call = "tools/call query_metrics"
    assert collector.wait_for(lambda spans: call in [s.name for s in spans], timeout_s=10)
    check_trace(
        collector.spans(),
        client,
        {
            call: ("mcp-telemetry", f"MCP send {call}"),
            "GET prometheus": ("mcp-telemetry", call),
        },
    )


def start_stdio(children: list, module: str, env: dict[str, str]) -> subprocess.Popen:
    process = subprocess.Popen(
        [sys.executable, "-m", module],
        env=env,
        cwd=ROOT,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    children.append(process)
    return process


def traced_call(process: subprocess.Popen, tool: str) -> None:
    client = {"protocolVersion": "2025-06-18", "capabilities": {}}
    client["clientInfo"] = {"name": "t", "version": "0"}
    meta = {"traceparent": f"00-{'a' * 32}-{'b' * 16}-01"}
    call = {"name": tool, "arguments": {"query": "up"}, "_meta": meta}
    for message in [
        {"id": 1, "method": "initialize", "params": client},
        {"method": "notifications/initialized"},
        {"id": 2, "method": "tools/call", "params": call},
    ]:
        process.stdin.write(json.dumps({"jsonrpc": "2.0", **message}) + "\n")
    process.stdin.flush()
    assert [json.loads(process.stdout.readline())["id"] for _ in range(2)] == [1, 2]


def test_stdio_servers_exit_in_time_when_the_collector_never_replies(
    backends: StubBackends, children: list
) -> None:
    # Connections wait in the backlog until the test accepts them, and nothing answers.
    with socket.create_server(("127.0.0.1", 0)) as silent:
        silent.settimeout(5)
        url = f"http://127.0.0.1:{silent.getsockname()[1]}/v1/traces"
        env = minimal_env({**NO_PROXY, **tracing_env(url)})
        for module, own, tool in [
            ("mcp_servers.telemetry", backends.env(), "query_metrics"),
            ("mcp_servers.runbook_search", azure_env(backends), "search_runbooks"),
        ]:
            process = start_stdio(children, module, {**env, **own})
            traced_call(process, tool)
            process.stdin.close()
            # The client kills a server that takes longer.
            assert process.wait(timeout=PROCESS_TERMINATION_TIMEOUT) == 0
            silent.accept()[0].close()
            assert process.stdout.read() == ""
            assert SECRET not in process.stderr.read()
