import os
from collections.abc import Mapping, Sequence

from adapters.azure.llm_client import LlmClient, build_sdk_client
from agent.loop import ToolLlm, load_agent_prompt, run_agent
from agent.mcp_client import open_toolbox
from agent.models import AgentResult
from core.settings import Settings


def build_agent_llm(settings: Settings) -> LlmClient:
    oai = settings.azure_openai
    return LlmClient(
        build_sdk_client(oai),
        oai.chat_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.agent.max_model_calls,
        temperature=settings.answer.temperature,
    )


async def run_question(
    question: str,
    settings: Settings,
    *,
    servers: Sequence[str] | None = None,
    env: Mapping[str, str] | None = None,
    llm: ToolLlm | None = None,
) -> AgentResult:
    if not question.strip():
        raise ValueError("question must not be blank")
    known = [s.name for s in settings.mcp_servers]
    if servers is not None:
        unknown = [n for n in servers if n not in known]
        if unknown:
            raise ValueError(f"unknown MCP server {unknown}; known servers: {known}")
    chosen = [s for s in settings.mcp_servers if servers is None or s.name in servers]
    if not chosen:
        raise ValueError("no MCP servers configured")
    # Connect per run: no session outlives the question, so no state leaks between runs.
    async with open_toolbox(
        chosen,
        os.environ if env is None else env,
        settings.agent.connect_timeout_s,
        settings.agent.tool_timeout_s,
    ) as toolbox:
        names = [spec["function"]["name"] for spec in toolbox.specs]
        return await run_agent(
            question,
            llm if llm is not None else build_agent_llm(settings),
            toolbox,
            load_agent_prompt(names),
            settings.agent,
        )


def format_steps(result: AgentResult) -> str:
    lines = []
    for s in result.steps:
        flags = (" SKIPPED" if s.skipped else "") + (" ERR" if s.error else "")
        number = s.call_index or "-"
        lines.append(f"{number:>2}  {s.tool}  args={s.args_hash}  {s.result_chars} chars{flags}")
    return "\n".join(lines)
