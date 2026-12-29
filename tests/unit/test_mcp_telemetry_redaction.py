"""Secrets in telemetry, from the backend answer to the text of the agent."""

import re
import time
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


# --- a key and a value in two fields ---

SPLIT = "hunter2xyz, two;words"
BASIC = "Basic dXNlcjpwYXNz" + "MTIz"


def attribute(key, value):
    return "get_trace", {"trace_id": TRACE_ID}, one_trace(span(**{key: value}))


def label(key, value):
    return "query_metrics", {"query": "up"}, prom_matrix(({key: value, "a": "b"}, [1.0]))


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("password", SPLIT),
        ("db.password", SPLIT),
        ("api_key", SPLIT),
        ("aws.secret.access.key", SPLIT),
        ("http.request.header.x-api-key", SPLIT),
        ("clientSecret", SPLIT),
        ("session_token", SPLIT),
        ("http.request.header.authorization", BASIC),
        ("Proxy-Authorization", BASIC),
    ],
)
@pytest.mark.parametrize("place", [attribute, label])
def test_the_server_removes_the_whole_value_of_a_secret_key(place, key, value):
    """The agent has no guards here, so only the server can do it."""
    result, read = ask(lambda pair: place(*pair), (key, value), None)
    assert not result.steps[0].error
    assert fragments(value, read) == set() and f"{key}=[removed secret]" in read


@pytest.mark.parametrize("place", [attribute, label])
@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("http.response.status_code", "503"),
        ("token_count", "4096"),
        ("max_token", "4096"),
        ("service_name", "password-reset"),
        ("password_policy", "strict rules"),
        ("primary.key", "orders"),
    ],
)
def test_the_value_of_an_ordinary_key_stays(place, key, value):
    _, read = ask(lambda pair: place(*pair), (key, value), None)
    assert f"{key}={value}" in read and "[removed" not in read


def test_a_value_of_any_shape_under_a_secret_key_is_removed():
    values = [{"stringValue": "a b"}, {"intValue": "123456"}, {"doubleValue": 12.5}]
    pairs = [{"key": "db.password", "value": v} for v in values]
    pairs.append({"key": "password", "value": {"arrayValue": {"values": [values[0]]}}})
    body = {"attributes": pairs, "password": ["a", {"b": "c d"}, 1234, None, True, ""]}
    client = make_client(lambda _r: httpx.Response(200, json=body))
    got = client.get_json("tempo", f"/api/traces/{TRACE_ID}")
    mark = "[removed secret]"
    assert [p["value"] for p in got["attributes"]] == [
        {"stringValue": mark},
        {"intValue": mark},
        {"doubleValue": mark},
        {"arrayValue": {"values": [{"stringValue": mark}]}},
    ]
    assert [p["key"] for p in got["attributes"]] == ["db.password"] * 3 + ["password"]
    assert got["password"] == [mark, {"b": mark}, mark, None, True, ""]


def in_two_trace_fields(value):
    trace = {"traceID": TRACE_ID, "rootServiceName": "password:", "rootTraceName": value}
    return "find_traces", {"query": "{}"}, {"traces": [trace]}


@pytest.mark.parametrize(
    "place",
    [
        in_two_trace_fields,
        # The summary replaces the line break with a space, and only then they are one text.
        lambda value: in_logs(f"password=\n{value}"),
        lambda value: in_attribute(f"password=\n{value}"),
        lambda value: in_label(f"password=\n{value}"),
        lambda value: in_service_name(f"password=\n{value}"),
    ],
    ids=["find_traces", "search_logs", "get_trace", "query_metrics", "list_services"],
)
def test_a_secret_that_only_shows_in_the_summary_is_removed_by_the_server(place):
    _, read = ask(place, "hunter2xyz", None)
    assert "hunter" not in read and "[removed secret]" in read


@pytest.mark.parametrize("place", [attribute, label])
def test_without_redact_a_secret_key_keeps_its_value(place):
    tool, arguments, body = place("db.password", "hunter2xyz")
    client = make_client(lambda _r: httpx.Response(200, json=body))
    server = create_server(client, Limits(), redact=False)

    async def main():
        async with Client(server) as session:
            return (await session.call_tool(tool, arguments)).content[0].text

    assert "db.password=hunter2xyz" in anyio.run(main)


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


# --- a private key that is spread over several strings ---

BEGIN, END = ("-----" + word + " RSA PRIVATE" + " KEY-----" for word in ("BEGIN", "END"))
KEY_LINES = [f"FakeKeyBody{n}notReal" * 3 for n in "ABCDE"]
PRINTED = [BEGIN, *KEY_LINES, END]
ORDINARY = "processor returned error"


def as_logs(lines, step=1):
    # The backend sends the newest entry first or last, and equal times in any order.
    values = [(10**9 + i * step, line) for i, line in enumerate([ORDINARY, *lines])]
    return "search_logs", {"query": '{a="b"}'}, loki_streams(({"service_name": "orders"}, values))


def as_spans(lines):
    spans = [
        {**span(note=line, trace=TRACE_ID), "spanId": f"{i:016x}"}
        for i, line in enumerate([ORDINARY, *lines])
    ]
    return "get_trace", {"trace_id": TRACE_ID}, one_trace(*spans)


@pytest.mark.parametrize("guards", [None, rules], ids=["server alone", "with the agent"])
@pytest.mark.parametrize(
    "place",
    [
        as_logs,
        lambda lines: as_logs(lines[::-1]),
        lambda lines: as_logs(lines, step=0),
        lambda lines: as_logs(lines[::-1], step=0),
        as_spans,
        lambda lines: as_spans(lines[::-1]),
    ],
    ids=["logs", "logs reversed", "same time", "same time reversed", "spans", "spans reversed"],
)
def test_a_key_printed_line_by_line_does_not_reach_the_model_or_the_answer(place, guards):
    result, read = ask(place, PRINTED, guards and guards())
    everything = read + result.answer.model_dump_json()
    for line in KEY_LINES:
        assert fragments(line, everything) == set()
    assert "PRIVATE KEY" not in everything and ORDINARY in read
    if "spans" in read:
        assert TRACE_ID in read.split("<tool_result>")[-1]


def test_long_plain_words_stay_when_no_key_was_opened():
    whole = "\n".join(PRINTED)
    for lines in (KEY_LINES, [END, *KEY_LINES], [whole, *KEY_LINES]):
        _, read = ask(as_logs, lines, None)
        assert KEY_LINES[-1] in read


def test_an_opened_key_leaves_ids_and_structure_alone():
    body = one_trace(span(note=BEGIN), span(note=KEY_LINES[0], trace=TRACE_ID))
    client = make_client(lambda _r: httpx.Response(200, json=body))
    expected = one_trace(
        span(note="[removed secret]"), span(note="[removed secret]", trace=TRACE_ID)
    )
    assert client.get_json("tempo", f"/api/traces/{TRACE_ID}") == expected


def test_keys_of_an_object_are_cleaned_and_none_is_lost():
    first, second = (f"postgres://app:Fake-Pw{n}-notreal@db.test/x" for n in (1, 2))
    clean = "postgres://app:[removed secret]@db.test/x"
    body = {"metric": {first: "a", "service": "b", second: "c", f"{clean} (2)": "d"}}
    client = make_client(lambda _r: httpx.Response(200, json=body))
    got = client.get_json("prometheus", "/api/v1/query_range")
    assert got["metric"] == {
        clean: "a",
        "service": "b",
        f"{clean} (2)": "c",
        f"{clean} (2) (3)": "d",
    }


def test_many_equal_keys_take_linear_time():
    body = {f"password=Fake{n}notreal": n for n in range(50_000)}
    client = make_client(lambda _r: httpx.Response(200, json=body))
    started = time.perf_counter()
    assert len(client.get_json("prometheus", "/api/v1/query_range")) == 50_000
    assert time.perf_counter() - started < 5.0


def test_a_log_line_with_a_long_gap_does_not_block_the_server():
    started = time.perf_counter()
    _, read = ask(as_logs, [f"password: abcd{' ' * 400_000}x"] * 4, None)
    assert ORDINARY in read and time.perf_counter() - started < 5.0
