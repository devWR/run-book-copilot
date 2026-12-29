"""The real loop, the real MCP client and both real servers, with a scripted model."""

import os
import re
import sys
from pathlib import Path

import anyio
from mcp_stubs import StubBackends

from agent.run import run_question
from core.settings import McpServerSettings, load_settings
from fakes import answer_reply, tool_reply

ROOT = Path(__file__).resolve().parents[2]
STUB = str(ROOT / "tests" / "unit" / "stub_runbook_server.py")


class ScriptedLlm:
    def __init__(self):
        self.calls = 0

    def chat_with_tools(self, messages, tools, response_model, prompt_chars=None):
        self.calls += 1
        script = {
            1: ("search_runbooks", {"query": "orders slow"}),
            2: ("list_services", {}),
            3: ("query_metrics", {"query": "up"}),
        }
        if self.calls in script:
            name, args = script[self.calls]
            return tool_reply((f"c{self.calls}", name, args))
        body = re.search(r"<tool_result>\n(.*?)\n</tool_result>", messages[-1]["content"], re.S)
        quote = body.group(1).splitlines()[0][:40]
        from rag.models import Citation, ModelAnswer

        return answer_reply(
            ModelAnswer(
                answerable=True,
                answer="orders looks busy",
                citations=[Citation(chunk_id="query_metrics#3", quote=quote)],
            )
        )


def test_loop_uses_both_servers_and_cites_telemetry(full_env):
    stub = StubBackends()
    try:
        base = load_settings(Path("config/settings.toml"), full_env)
        servers = (
            McpServerSettings(
                name="runbook_search",
                transport="stdio",
                command=sys.executable,
                args=(STUB,),
                forward_env=("PYTHONPATH",),
            ),
            McpServerSettings(
                name="telemetry",
                transport="stdio",
                command=sys.executable,
                args=("-m", "mcp_servers.telemetry"),
                env=stub.env(),
            ),
        )
        settings = base.model_copy(update={"mcp_servers": servers})
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "tests" / "unit")])

        async def scenario():
            with anyio.fail_after(60):
                return await run_question("orders is slow", settings, env=env, llm=ScriptedLlm())

        result = anyio.run(scenario)
    finally:
        stub.stop()

    assert {s.server for s in result.steps} == {"runbook_search", "telemetry"}
    assert result.stop_reason == "answered" and result.answer.answerable
    assert result.answer.citations[0].chunk_id == "query_metrics#3"
