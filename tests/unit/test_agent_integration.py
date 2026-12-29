"""The real loop, the real MCP client and both real servers, with a scripted model."""

import os
import re
import sys
from pathlib import Path

import anyio
import pytest
from mcp_stubs import StubBackends

from agent.run import run_question
from core.settings import McpServerSettings, load_settings
from fakes import answer_reply, tool_reply

ROOT = Path(__file__).resolve().parents[2]
STUB = str(ROOT / "tests" / "unit" / "stub_runbook_server.py")


class ScriptedLlm:
    def __init__(self, prefetched):
        self.calls = 0
        self.prefetched = prefetched

    def chat_with_tools(self, messages, tools, response_model, prompt_chars=None):
        self.calls += 1
        first = [("search_runbooks", {"query": "orders slow"}), ("list_services", {})]
        script = [*([] if self.prefetched else first), ("query_metrics", {"query": "up"})]
        if self.calls <= len(script):
            name, args = script[self.calls - 1]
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


@pytest.mark.parametrize("prefetch", [False, True])
def test_loop_uses_both_servers_and_cites_telemetry(full_env, prefetch):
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
        settings = base.model_copy(
            update={
                "mcp_servers": servers,
                "agent": base.agent.model_copy(update={"prefetch": prefetch}),
            }
        )
        env = {k: os.environ[k] for k in ("PATH", "SYSTEMROOT") if k in os.environ}
        env["PYTHONPATH"] = os.pathsep.join([str(ROOT), str(ROOT / "tests" / "unit")])

        async def scenario():
            with anyio.fail_after(60):
                return await run_question(
                    "orders is slow", settings, env=env, llm=ScriptedLlm(prefetch)
                )

        result = anyio.run(scenario)
    finally:
        stub.stop()

    assert {s.server for s in result.steps} == {"runbook_search", "telemetry"}
    assert result.stop_reason == "answered" and result.answer.answerable
    assert result.answer.citations[0].chunk_id == "query_metrics#3"
