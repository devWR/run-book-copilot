from contextlib import asynccontextmanager
from pathlib import Path

import anyio
import pytest

import agent.__main__ as cli
import agent.run as run_mod
from agent.mcp_client import McpConnectError
from agent.models import AgentResult, Step
from agent.run import format_steps, run_question
from agent.tools import ToolOutcome
from core.settings import GuardrailSettings, load_settings
from core.usage import Usage
from fakes import FakeLlm, FakeShield, answer_reply
from rag.citations import refusal
from rag.models import ModelAnswer

TOML = Path("config/settings.toml")


@pytest.fixture
def settings(full_env):
    return load_settings(TOML, full_env)


class Box:
    specs: list = []

    def server_of(self, tool):
        return None

    async def call(self, name, arguments):
        return ToolOutcome("", False)


def refusing_llm():
    return FakeLlm(8, [answer_reply(ModelAnswer(answerable=False, answer="x", citations=[]))])


def test_blank_question_is_rejected(settings):
    for blank in ("", "   "):
        with pytest.raises(ValueError, match="question"):
            anyio.run(lambda blank=blank: run_question(blank, settings, llm=refusing_llm()))


def test_unknown_server_name_lists_the_known_ones(settings):
    with pytest.raises(ValueError, match="runbook_search.*telemetry|telemetry.*runbook_search"):
        anyio.run(lambda: run_question("q", settings, servers=["nope"], llm=refusing_llm()))


def test_servers_filter_keeps_only_named_servers(settings, monkeypatch):
    seen = []

    @asynccontextmanager
    async def fake_open(servers, env, timeout, tool_timeout):
        seen.append([s.name for s in servers])
        yield Box()

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)
    anyio.run(lambda: run_question("q", settings, servers=["runbook_search"], llm=refusing_llm()))
    anyio.run(lambda: run_question("q", settings, llm=refusing_llm()))
    assert seen == [["runbook_search"], ["runbook_search", "telemetry"]]


def test_format_steps_shows_tool_hash_and_size():
    steps = [
        Step(1, "query_metrics", "telemetry", "ab12cd34", 321, False, False, "query_metrics#1"),
        Step(0, "query_metrics", "telemetry", "ab12cd34", 40, False, True, None),
        Step(2, "search_logs", "telemetry", "ff00ff00", 12, True, False, None),
    ]
    text = format_steps(
        AgentResult(answer=refusal("no_documents"), stop_reason="answered", steps=steps)
    )
    lines = text.splitlines()
    assert "query_metrics" in lines[0] and "ab12cd34" in lines[0] and "321" in lines[0]
    assert "SKIPPED" in lines[1] and "ERR" in lines[2]


def test_cli_blank_question_exits_2(capsys):
    assert cli.main(["   "], env={}) == 2


def test_cli_connect_error_exits_1_and_names_the_server(monkeypatch, capsys, full_env):
    async def boom(*a, **k):
        raise McpConnectError("could not connect to MCP server telemetry: FileNotFoundError")

    monkeypatch.setattr(cli, "run_question", boom)
    assert cli.main(["orders returns 503"], env=full_env) == 1
    assert "telemetry" in capsys.readouterr().err


def test_cli_unknown_server_exits_2(capsys, full_env):
    assert cli.main(["q", "--servers", "nope"], env=full_env) == 2
    assert "nope" in capsys.readouterr().err


def test_cli_prints_steps_answer_and_stop_reason(monkeypatch, capsys, full_env):
    result = AgentResult(
        answer=refusal("no_valid_citation"),
        stop_reason="max_calls",
        model_calls=8,
        total_tokens=900,
    )

    async def fake(*a, on_result, **k):
        on_result(result)
        return result

    monkeypatch.setattr(cli, "run_question", fake)
    assert cli.main(["q"], env=full_env) == 0
    out = capsys.readouterr().out
    assert "max_calls" in out and "900" in out and "no valid citation" in out


def test_cli_any_other_failure_exits_1_with_the_type_only(monkeypatch, capsys, full_env):
    async def boom(*a, **k):
        raise RuntimeError("401 from https://oai.example.com key=SECRET")

    monkeypatch.setattr(cli, "run_question", boom)
    assert cli.main(["q"], env=full_env) == 1
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "SECRET" not in err and "oai.example.com" not in err


def test_runbook_only_toolbox_gets_a_prompt_without_telemetry_instructions(settings, monkeypatch):
    class RunbookBox(Box):
        specs = [{"type": "function", "function": {"name": "search_runbooks"}}]

    @asynccontextmanager
    async def fake_open(servers, env, timeout, tool_timeout):
        yield RunbookBox()

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)
    llm = refusing_llm()
    anyio.run(lambda: run_question("q", settings, servers=["runbook_search"], llm=llm))
    system = llm.tool_calls_seen[0][0][0]["content"]
    assert "list_services" not in system and "search_runbooks" in system


def test_full_toolbox_keeps_the_telemetry_prompt(settings, monkeypatch):
    class FullBox(Box):
        specs = [
            {"type": "function", "function": {"name": n}}
            for n in ("search_runbooks", "list_services", "query_metrics")
        ]

    @asynccontextmanager
    async def fake_open(servers, env, timeout, tool_timeout):
        yield FullBox()

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)
    llm = refusing_llm()
    anyio.run(lambda: run_question("q", settings, llm=llm))
    assert "list_services" in llm.tool_calls_seen[0][0][0]["content"]


def test_the_result_holds_only_the_usage_of_this_run(settings, monkeypatch):
    @asynccontextmanager
    async def fake_open(*args):
        yield Box()

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)
    llm = refusing_llm()
    llm.embed(["used before the run"])
    result = anyio.run(lambda: run_question("q", settings, llm=llm))
    assert result.usage == {"fake": Usage(1, 100, 0, 10)}


# --- guards ---


def with_guards(settings, **switches):
    return settings.model_copy(update={"guardrails": GuardrailSettings(**switches)})


def open_nothing(monkeypatch, opened=None):
    @asynccontextmanager
    async def fake_open(*args):
        if opened is not None:
            opened.append(args)
        yield Box()

    monkeypatch.setattr(run_mod, "open_toolbox", fake_open)


def test_each_run_has_its_own_guards_from_the_given_environment(settings, monkeypatch):
    open_nothing(monkeypatch)
    built = []

    def build(settings, env):
        built.append((FakeShield(), env))
        return built[-1][0]

    monkeypatch.setattr("rag.guardrails.build_shield", build)
    env = {"SOME": "env"}
    for question in ("ATTACK", "fine"):
        llm = refusing_llm()
        result = anyio.run(
            lambda q=question, m=llm: run_question(
                q, with_guards(settings, question=True), llm=m, env=env
            )
        )
        assert result.guard_events == (("shield",) if question == "ATTACK" else ())
    assert [s.seen for s, _ in built] == [[("ATTACK", [])], [("fine", [])]]
    assert all(s.closed and e is env for s, e in built)


def test_the_guards_are_closed_when_a_run_fails(settings, monkeypatch):
    open_nothing(monkeypatch)
    shield = FakeShield()
    monkeypatch.setattr("rag.guardrails.build_shield", lambda settings, env: shield)
    llm = FakeLlm(8, [RuntimeError("boom")])
    with pytest.raises(RuntimeError, match="boom"):
        anyio.run(lambda: run_question("q", with_guards(settings, question=True), llm=llm))
    assert shield.seen and shield.closed


def test_cli_names_a_missing_shield_variable_and_starts_nothing(
    settings, monkeypatch, capsys, full_env
):
    opened, made = [], []
    open_nothing(monkeypatch, opened)
    monkeypatch.setattr(run_mod, "build_agent_llm", lambda settings: made.append(1))
    monkeypatch.setattr(cli, "load_settings", lambda env: with_guards(settings, telemetry=True))
    env = {**full_env, "CONTENT_SAFETY_ENDPOINT": "https://cs.example.com"}
    assert cli.main(["q"], env=env) == 2
    err = capsys.readouterr().err
    assert err == "missing environment variable CONTENT_SAFETY_API_KEY\n"
    assert opened == [] and made == []


def _cli_output(monkeypatch, capsys, full_env, **fields):
    step = Step(1, "query_metrics", "telemetry", "ab12cd34", 90, False, False, None, withheld=True)
    plain = Step(2, "search_logs", "telemetry", "ff00ff00", 12, False, False, None)
    result = AgentResult(refusal("no_valid_citation"), "answered", steps=[step, plain], **fields)

    async def fake(*a, on_result, **k):
        on_result(result)
        return result

    monkeypatch.setattr(cli, "run_question", fake)
    assert cli.main(["q"], env=full_env) == 0
    return capsys.readouterr().out


def test_cli_shows_what_the_guards_did(monkeypatch, capsys, full_env):
    out = _cli_output(
        monkeypatch,
        capsys,
        full_env,
        guard_events=("secret_rule", "shield"),
        guard_unavailable=True,
    )
    first, second = out.splitlines()[:2]
    assert first.endswith("WITHHELD") and "WITHHELD" not in second
    assert "guards: secret_rule, shield\n" in out
    assert out.count("the shield did not answer") == 1


def test_cli_says_nothing_about_guards_that_did_nothing(monkeypatch, capsys, full_env):
    out = _cli_output(monkeypatch, capsys, full_env)
    assert "guards:" not in out and "shield" not in out
