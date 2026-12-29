import os
from collections.abc import Callable, Mapping, Sequence
from contextlib import AsyncExitStack

from adapters.azure.llm_client import LlmClient, build_sdk_client
from agent.loop import ToolLlm, load_agent_prompt, prompt_version, run_agent
from agent.mcp_client import open_toolbox
from agent.models import AgentResult
from core.settings import Settings
from core.tracing import current_trace_id, question_span, set_answer
from core.usage import since
from rag.guardrails import open_guards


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
    on_result: Callable[[AgentResult], None] | None = None,
) -> AgentResult:
    """Closing the servers can take seconds, so `on_result` gets the result before that."""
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
    env = os.environ if env is None else env
    # Connect per run: no session outlives the question, so no state leaks between runs.
    # The stack is outside the span, so connecting counts as part of the run and shutdown does not.
    async with AsyncExitStack() as stack:
        # First, so that a missing variable stops the run before a server starts.
        guards = stack.enter_context(open_guards(settings.guardrails, env))
        with question_span("invoke_agent", "agent", question) as root:
            root.set_attribute("gen_ai.operation.name", "invoke_agent")
            toolbox = await stack.enter_async_context(
                open_toolbox(
                    chosen,
                    env,
                    settings.agent.connect_timeout_s,
                    settings.agent.tool_timeout_s,
                )
            )
            names = [spec["function"]["name"] for spec in toolbox.specs]
            prompt = load_agent_prompt(names, settings.agent.prefetch)
            root.set_attribute("copilot.prompt_version", prompt_version(prompt))
            model = llm if llm is not None else build_agent_llm(settings)
            before = getattr(model, "usage", None)
            result = await run_agent(
                question,
                model,
                toolbox,
                prompt,
                settings.agent,
                guards=guards,
            )
            if before is not None:
                result.usage = since(before, model.usage)  # type: ignore[attr-defined]
            root.set_attribute("copilot.stop_reason", result.stop_reason)
            # The run's own count leaves out a call with invalid output. There is at most one,
            # because it ends the run.
            invalid_calls = int(result.answer.refusal_reason == "invalid_model_output")
            root.set_attribute("copilot.model_calls", result.model_calls + invalid_calls)
            root.set_attribute("copilot.wall_seconds", result.wall_seconds)
            answer = result.answer
            set_answer(
                root,
                answer.answer,
                answer.refusal_reason,
                [c.model_dump() for c in answer.citations],
            )
            result.trace_id = current_trace_id()
        if on_result is not None:
            on_result(result)
        return result


def format_steps(result: AgentResult) -> str:
    lines = []
    for s in result.steps:
        flags = (" SKIPPED" if s.skipped else "") + (" ERR" if s.error else "")
        flags += " WITHHELD" if s.withheld else ""
        number = s.call_index or "-"
        lines.append(f"{number:>2}  {s.tool}  args={s.args_hash}  {s.result_chars} chars{flags}")
    return "\n".join(lines)
