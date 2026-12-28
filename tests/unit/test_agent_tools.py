from types import SimpleNamespace

import anyio
import pytest

from agent.tools import ToolConflict, ToolRegistry


def tool(name, schema=None):
    return SimpleNamespace(
        name=name, description=f"{name} doc", input_schema=schema or {"type": "object"}
    )


class FakeSession:
    def __init__(self, text="ok", is_error=False, raises=None):
        self.calls = []
        self._text, self._is_error, self._raises = text, is_error, raises

    async def call_tool(self, name, arguments):
        self.calls.append((name, arguments))
        if self._raises:
            raise self._raises
        content = [SimpleNamespace(text=self._text), SimpleNamespace(data="ignored")]
        return SimpleNamespace(content=content, is_error=self._is_error)


def registry(**sessions):
    return ToolRegistry(
        {name: (s, [tool(t) for t in tools]) for name, (s, tools) in sessions.items()}
    )


def run(coro):
    async def main():
        return await coro

    return anyio.run(main)


def test_specs_use_the_openai_function_shape():
    schema = {"type": "object", "properties": {"q": {"type": "string"}}}
    reg = ToolRegistry({"a": (FakeSession(), [tool("t", schema)])})
    assert reg.specs == [
        {
            "type": "function",
            "function": {"name": "t", "description": "t doc", "parameters": schema},
        }
    ]


def test_call_routes_to_the_session_that_owns_the_tool():
    one, two = FakeSession("from one"), FakeSession("from two")
    reg = registry(a=(one, ["x"]), b=(two, ["y"]))
    outcome = run(reg.call("y", {"k": 1}))
    assert outcome.text == "from two" and not outcome.is_error
    assert two.calls == [("y", {"k": 1})] and one.calls == []
    assert reg.server_of("y") == "b" and reg.server_of("nope") is None


def test_unknown_tool_is_an_error_outcome_not_an_exception():
    outcome = run(registry(a=(FakeSession(), ["x"])).call("nope", {}))
    assert outcome.is_error and "nope" in outcome.text


def test_duplicate_tool_name_across_servers_raises_tool_conflict():
    with pytest.raises(ToolConflict, match="a.*b|b.*a"):
        registry(a=(FakeSession(), ["x"]), b=(FakeSession(), ["x"]))


def test_session_exception_becomes_error_outcome_with_type_only():
    reg = registry(a=(FakeSession(raises=ConnectionError("http://secret.example:9")), ["x"]))
    outcome = run(reg.call("x", {}))
    assert outcome.is_error
    assert "ConnectionError" in outcome.text and "secret.example" not in outcome.text


def test_is_error_result_is_flagged():
    outcome = run(registry(a=(FakeSession("bad query", is_error=True), ["x"])).call("x", {}))
    assert outcome.is_error and outcome.text == "bad query"


def test_a_tool_call_that_never_returns_times_out_as_an_error_result():
    class Hanging(FakeSession):
        async def call_tool(self, name, arguments):
            await anyio.sleep(30)

    reg = ToolRegistry({"a": (Hanging(), [tool("x")])}, tool_timeout_s=0.1)
    outcome = run(reg.call("x", {}))
    assert outcome.is_error and "TimeoutError" in outcome.text
