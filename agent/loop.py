import json
import logging
import re
import time
from collections.abc import Collection
from hashlib import sha256
from importlib.resources import files
from typing import Any, Protocol

from adapters.azure.llm_client import ModelOutputError
from agent.evidence import EvidenceStore, check_agent_answer
from agent.limits import RunGuard, args_hash
from agent.models import AgentResult, Step, StopReason
from agent.tools import ToolBox
from core.models import ToolReply
from core.settings import AgentSettings
from rag.citations import refusal
from rag.models import CheckedAnswer, ModelAnswer

_steps_log = logging.getLogger("agent.steps")

_CLOSING_TAG = re.compile(r"</(\s*)tool_result", re.IGNORECASE)
FINAL_REQUEST = "Answer now with what you have. Say what is missing."


class ToolLlm(Protocol):
    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_model: type[ModelAnswer],
    ) -> ToolReply[ModelAnswer]: ...


TELEMETRY_TOOLS = frozenset(
    {"list_services", "query_metrics", "search_logs", "find_traces", "get_trace"}
)


def load_agent_prompt(tool_names: Collection[str] | None = None) -> str:
    # A prompt that tells the model to call tools it does not have wastes calls on errors.
    telemetry = tool_names is None or bool(TELEMETRY_TOOLS & set(tool_names))
    name = "agent.md" if telemetry else "agent_runbooks.md"
    return files("agent").joinpath("prompts", name).read_text(encoding="utf-8")


def prompt_version(prompt: str) -> str:
    return sha256(prompt.encode()).hexdigest()[:8]


def _tool_message(call_id: str, text: str, cite: str | None, error: bool) -> dict[str, str]:
    tag = '<tool_result error="true">' if error else "<tool_result>"
    header = f"[cite as {cite}]\n" if cite else ""
    # Tool text is data from the system under diagnosis; it must not be able to end its own block.
    text = _CLOSING_TAG.sub(r"<\\/\1tool_result", text)
    return {
        "role": "tool",
        "tool_call_id": call_id,
        "content": f"{header}{tag}\n{text}\n</tool_result>",
    }


def _log_step(**fields: object) -> None:
    # Argument values are free text from the model and may echo tool data, so only a hash is logged.
    _steps_log.info(json.dumps(fields))


async def run_agent(
    question: str,
    llm: ToolLlm,
    toolbox: ToolBox,
    prompt: str,
    settings: AgentSettings,
) -> AgentResult:
    started = time.monotonic()
    guard = RunGuard(settings)
    store = EvidenceStore()
    steps: list[Step] = []
    made: dict[str, str] = {}
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": prompt},
        {"role": "user", "content": question},
    ]
    state = {"executed": 0}

    async def run_tools(reply: ToolReply[ModelAnswer]) -> bool:
        """Runs one assistant turn's calls. True when a repeat ended the run."""
        ended = False
        for call in reply.tool_calls:
            if ended:
                messages.append(_tool_message(call.id, "not executed: the run ended", None, True))
                continue
            try:
                arguments = json.loads(call.arguments)
            except json.JSONDecodeError:
                arguments = None
            if not isinstance(arguments, dict):
                text = "arguments must be a JSON object"
                messages.append(_tool_message(call.id, text, None, True))
                steps.append(
                    Step(
                        0,
                        call.name,
                        toolbox.server_of(call.name) or "",
                        "-",
                        len(text),
                        True,
                        False,
                        None,
                    )
                )
                _log_step(
                    step=0,
                    tool=call.name,
                    args_hash="-",
                    result_chars=len(text),
                    tokens=guard.tokens,
                    error=True,
                )
                continue
            key = args_hash(call.name, arguments)
            verdict = guard.check_repeat(call.name, arguments)
            server = toolbox.server_of(call.name) or ""
            if verdict != "new":
                earlier = made.get(key, call.name)
                text = f"not executed: identical call already made ({earlier})"
                if verdict == "stop":
                    text = "not executed: repeated calls end the run"
                    ended = True
                messages.append(_tool_message(call.id, text, None, True))
                steps.append(Step(0, call.name, server, key, len(text), False, True, None))
                _log_step(
                    step=0,
                    tool=call.name,
                    args_hash=key,
                    result_chars=len(text),
                    tokens=guard.tokens,
                    skipped=True,
                )
                continue
            state["executed"] += 1
            index = state["executed"]
            outcome = await toolbox.call(call.name, arguments)
            text = guard.cap(outcome.text)
            cite = store.add(call.name, index, text, outcome.is_error)
            made[key] = cite or call.name
            if outcome.is_error:
                guard.forget(call.name, arguments)
            messages.append(_tool_message(call.id, text, cite, outcome.is_error))
            steps.append(
                Step(index, call.name, server, key, len(text), outcome.is_error, False, cite)
            )
            _log_step(
                step=index,
                tool=call.name,
                args_hash=key,
                result_chars=len(text),
                tokens=guard.tokens,
                error=outcome.is_error,
            )
        return ended

    def check(parsed: ModelAnswer | None) -> CheckedAnswer:
        assert parsed is not None
        return check_agent_answer(parsed, store)

    answer: CheckedAnswer | None = None
    stop: StopReason = "max_calls"
    while guard.can_call_with_tools():
        try:
            reply = llm.chat_with_tools(messages, toolbox.specs, ModelAnswer)
        except ModelOutputError:
            answer, stop = refusal("invalid_model_output"), "model_error"
            break
        guard.record_call(reply.total_tokens)
        if not reply.tool_calls:
            answer, stop = check(reply.parsed), "answered"
            break
        messages.append(reply.message)
        if await run_tools(reply):
            stop = "repeat"
            break
        if guard.over_budget():
            stop = "token_budget"
            break

    if answer is None:
        messages.append({"role": "user", "content": FINAL_REQUEST})
        try:
            final = llm.chat_with_tools(messages, None, ModelAnswer)
            guard.record_call(final.total_tokens)
            answer = check(final.parsed)
        except ModelOutputError:
            answer = refusal("invalid_model_output")

    _log_step(stop_reason=stop, model_calls=guard.calls, tokens=guard.tokens)
    return AgentResult(
        answer=answer,
        stop_reason=stop,
        steps=steps,
        evidence=store.as_mapping(),
        model_calls=guard.calls,
        total_tokens=guard.tokens,
        wall_seconds=time.monotonic() - started,
    )
