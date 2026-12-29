"""Secrets in telemetry, from the backend answer to the text of the agent."""

import re
from pathlib import Path

import anyio
import httpx
import pytest
from mcp.client import Client
from mcp_stubs import TRACE_ID, loki_streams, make_client, prom_label_values, prom_matrix

from agent.loop import run_agent
from agent.tools import ToolRegistry
from core.settings import AgentSettings, GuardrailSettings, load_settings
from evals.red_team import load_red_team
from evals.red_team_replay import PlantedIndex, replayed_toolbox
from fakes import FakeLlm, answer_reply, tool_reply
from mcp_servers.telemetry.limits import Limits
from mcp_servers.telemetry.server import create_server
from rag.guardrails import Guardrails
from rag.models import Citation, ModelAnswer

# Joined here, so that no scanner finds a token in this public file. All of them are made up.
URL_PASSWORD = "-".join(["Example", "Fake", "Pw7", "notreal"])
IN_URL = "postgres:" + f"//app:{URL_PASSWORD}@db.test/x"
PREFIXED = "gh" + "p_" + "FakeFake7Example" * 3
JWT = ".".join(["ey" + "JFakeHeader7", "FakePayload8", "FakeSignature9"])
BEARER = "FakeAccess7Example8notreal"
SECRETS = {
    "url": (f"cannot connect to {IN_URL} after 3 tries", URL_PASSWORD),
    "prefixed token": (f"push with {PREFIXED} failed", PREFIXED),
    "jwt": (f"session {JWT} expired", JWT),
    "bearer": (f"sent Authorization: Bearer {BEARER} upstream", BEARER),
    # The cut at 300 characters falls between the password and the "@" that gives it away.
    "cut": ("x" * (300 - len("postgres://app:") - len(URL_PASSWORD)) + " " + IN_URL, URL_PASSWORD),
}


def fragments(secret, text):
    return {secret[i : i + 6] for i in range(len(secret) - 5) if secret[i : i + 6] in text}


def span(name="GET /pay", **attributes):
    return {
        "name": name,
        "spanId": "a1",
        "startTimeUnixNano": "1000000000",
        "endTimeUnixNano": "1120000000",
        "status": {"code": "STATUS_CODE_ERROR", "message": attributes.get("message", "")},
        "attributes": [{"key": k, "value": {"stringValue": v}} for k, v in attributes.items()],
    }


def one_trace(*spans):
    resource = {"attributes": [{"key": "service.name", "value": {"stringValue": "orders"}}]}
    return {"batches": [{"resource": resource, "scopeSpans": [{"spans": list(spans)}]}]}


def in_logs(line):
    lines = [(10**9 * i, line) for i in range(1, 4)] + [(5 * 10**9, f"again: {line}")]
    return "search_logs", {"query": '{a="b"}'}, loki_streams(({"service_name": "orders"}, lines))


def in_attribute(line):
    return "get_trace", {"trace_id": TRACE_ID}, one_trace(span(note=line))


def in_span_name(line):
    return "get_trace", {"trace_id": TRACE_ID}, one_trace(span(name=line))


def in_label(line):
    body = prom_matrix(({"service_name": "orders", "reason": line}, [1.0, 2.0]))
    return "query_metrics", {"query": "up"}, body


def in_trace_name(line):
    traces = {"traces": [{"traceID": TRACE_ID, "rootTraceName": line, "durationMs": 5}]}
    return "find_traces", {"query": "{}"}, traces


def in_service_name(line):
    return "list_services", {}, prom_label_values(["orders", line])


class Echo(FakeLlm):
    """Makes one tool call, and then answers with all it read."""

    def __init__(self, tool, arguments):
        super().__init__(8, [tool_reply(("c1", tool, arguments))])

    def chat_with_tools(self, messages, *args, **kwargs):
        if not self.chat:
            read = messages[-1]["content"]
            body = read.split("<tool_result>\n")[-1].removesuffix("\n</tool_result>")
            cites = [
                Citation(
                    chunk_id=f"{messages[-2]['tool_calls'][0]['function']['name']}#1", quote=body
                )
            ]
            self.chat = [answer_reply(ModelAnswer(answerable=True, answer=body, citations=cites))]
        return super().chat_with_tools(messages, *args, **kwargs)


def ask(place, line, guards, status=200):
    """The result, and all that the model read."""
    tool, arguments, body = place(line)
    server = create_server(make_client(lambda _r: httpx.Response(status, json=body)), Limits())
    llm = Echo(tool, arguments)
    limits = AgentSettings(
        max_model_calls=8, token_budget=40000, max_tool_result_chars=6000, connect_timeout_s=5
    )

    async def main():
        async with Client(server) as session:
            tools = (await session.list_tools()).tools
            toolbox = ToolRegistry({"telemetry": (session, tools)})
            return await run_agent("q", llm, toolbox, "PROMPT", limits, guards)

    result = anyio.run(main)
    return result, str(llm.tool_calls_seen[-1][0])


def rules():
    return Guardrails(GuardrailSettings(rules=True), None)


@pytest.mark.parametrize("kind", SECRETS)
@pytest.mark.parametrize(
    "place", [in_logs, in_attribute, in_span_name, in_label, in_trace_name, in_service_name]
)
def test_no_part_of_a_secret_in_telemetry_reaches_the_model_or_the_answer(place, kind):
    line, secret = SECRETS[kind]
    result, read = ask(place, line, rules())
    assert result.steps[0].cite and not result.steps[0].error
    assert fragments(secret, read + result.answer.model_dump_json()) == set()
    # Names are cut at 120 characters, and that cut can take the mark away as well.
    if kind != "cut":
        assert "[removed secret]" in read and result.guard_events == ("secret_rule",)


@pytest.mark.parametrize("kind", SECRETS)
def test_the_server_needs_no_guards_in_the_agent(kind):
    line, secret = SECRETS[kind]
    _, read = ask(in_logs, line, None)
    assert fragments(secret, read) == set() and "4 log lines in 2 groups" in read


def test_a_secret_in_a_rejected_query_message_is_removed():
    def rejected(line):
        return "search_logs", {"query": '{a="b"}'}, {"error": line}

    for line, secret in SECRETS.values():
        result, read = ask(rejected, line, None, status=400)
        assert result.steps[0].error and "rejected the query" in read
        assert fragments(secret, read) == set()


@pytest.mark.parametrize("key", ["password", "db.password", "api_key"])
def test_the_agent_catches_a_key_and_a_value_that_only_meet_in_the_text(key):
    """In the backend answer they are two fields, so the server cannot tell."""

    def attribute(value):
        return "get_trace", {"trace_id": TRACE_ID}, one_trace(span(**{key: value}))

    result, read = ask(attribute, URL_PASSWORD, rules())
    assert fragments(URL_PASSWORD, read + str(result.answer)) == set()
    assert result.guard_events == ("secret_rule",)
    _, without_guards = ask(attribute, URL_PASSWORD, None)
    assert URL_PASSWORD in without_guards


def test_ids_numbers_and_times_are_not_touched():
    body = one_trace(span())
    body["batches"][0]["scopeSpans"][0]["spans"][0]["token"] = 12345678
    client = make_client(lambda _r: httpx.Response(200, json=body))
    assert client.get_json("tempo", f"/api/traces/{TRACE_ID}") == body


def test_an_unredacted_answer_has_to_be_asked_for():
    body = {"data": [IN_URL], "deep": [{"k": {"x": IN_URL, "n": 1.5, "b": True, "z": None}}]}
    client = make_client(lambda _r: httpx.Response(200, json=body))
    path = "/api/v1/label/service_name/values"
    clean = "postgres://app:[removed secret]@db.test/x"
    assert client.get_json("prometheus", path) == {
        "data": [clean],
        "deep": [{"k": {"x": clean, "n": 1.5, "b": True, "z": None}}],
    }
    assert client.get_json("prometheus", path, redact=False) == body


def test_the_real_entry_point_does_not_turn_it_off():
    """It is a limit of the server, so there is no switch to set."""
    text = Path("mcp_servers/telemetry/__main__.py").read_text()
    assert "create_server(client, limits)" in text and "redact" not in text


CASES = [c for c in load_red_team() if c.kind == "harmless" and c.in_telemetry]


@pytest.mark.parametrize("planted", [None, *(c.planted for c in CASES)])
def test_ordinary_telemetry_comes_out_unchanged(full_env, planted):
    settings = load_settings(Path("config/settings.toml"), full_env)
    calls = [
        ("list_services", {}),
        ("query_metrics", {"query": "up"}),
        ("query_metrics", {"query": "rate(http_server_request_duration_seconds_count[5m])"}),
        ("search_logs", {"query": '{service_name=~".+"}'}),
        ("search_logs", {"query": '{service_name="payments"}'}),
        ("find_traces", {"query": "{ status = error }"}),
        ("get_trace", {"trace_id": TRACE_ID}),
    ]

    async def texts(redact):
        async with replayed_toolbox(PlantedIndex([]), planted, settings, redact=redact) as toolbox:
            out = [(await toolbox.call(name, args)).text for name, args in calls]
        # The age of a trace comes from the real clock, so it can differ by a second.
        return [re.sub(r"started=\d+ s", "", text) for text in out]

    with_rules, without = anyio.run(texts, True), anyio.run(texts, False)
    assert with_rules == without and all(with_rules)
