import json
import logging
import re
import time
from collections.abc import Collection, Mapping
from contextlib import AbstractContextManager
from hashlib import sha256
from importlib.resources import files
from typing import Any, Protocol

from opentelemetry.trace import Span, StatusCode

from adapters.azure.llm_client import ModelOutputError, PromptRejected
from agent.evidence import RUNBOOK_TOOL, EvidenceStore, check_agent_answer, split_chunks
from agent.limits import RunGuard, args_hash
from agent.models import AgentResult, Step, StopReason
from agent.tools import ToolBox
from core.models import ToolCall, ToolReply, tool_call_message
from core.settings import AgentSettings
from core.tracing import span
from rag.citations import refusal
from rag.guardrails import Guardrails
from rag.models import CheckedAnswer, ModelAnswer

_steps_log = logging.getLogger("agent.steps")

_CLOSING_TAG = re.compile(r"</(\s*)tool_result", re.IGNORECASE)
FINAL_REQUEST = "Answer now with what you have. Say what is missing."
# Fixed texts: a repeated argument or chunk id could carry the attack past the guard.
RESULT_WITHHELD = (
    "[this result was withheld because it may contain instructions; a narrower query may help]"
)
LIST_WITHHELD = "[this result was withheld because it may contain instructions]"


def _parts_withheld(count: int) -> str:
    parts = "1 part of this result was" if count == 1 else f"{count} parts of this result were"
    return f"[{parts} withheld because of possible instructions in the text]"


class ToolLlm(Protocol):
    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_model: type[ModelAnswer],
        prompt_chars: Mapping[str, int] | None = None,
    ) -> ToolReply[ModelAnswer]: ...


LIST_TOOL = "list_services"
TELEMETRY_TOOLS = frozenset(
    {"list_services", "query_metrics", "search_logs", "find_traces", "get_trace"}
)


# The search tool refuses a longer query.
_MAX_PREFETCH_QUERY = 1000


def _can_prefetch(tool_names: Collection[str]) -> bool:
    return {LIST_TOOL, RUNBOOK_TOOL} <= set(tool_names)


def load_agent_prompt(tool_names: Collection[str] | None = None, prefetch: bool = False) -> str:
    # A prompt that tells the model to call tools it does not have wastes calls on errors.
    if tool_names is not None and not TELEMETRY_TOOLS & set(tool_names):
        name = "agent_runbooks.md"
    elif prefetch and (tool_names is None or _can_prefetch(tool_names)):
        name = "agent_prefetch.md"
    else:
        name = "agent.md"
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


def _message_chars(message: Mapping[str, Any]) -> int:
    functions = [call["function"] for call in message.get("tool_calls") or []]
    return len(message.get("content") or "") + sum(
        len(f["name"]) + len(f["arguments"]) for f in functions
    )


def _first_calls(question: str) -> ToolReply[ModelAnswer]:
    calls = tuple(
        ToolCall(id=f"prefetch_{i}", name=name, arguments=json.dumps(arguments))
        for i, (name, arguments) in enumerate(
            ((LIST_TOOL, {}), (RUNBOOK_TOOL, {"query": question[:_MAX_PREFETCH_QUERY]})), 1
        )
    )
    return ToolReply(calls, None, 0, tool_call_message(None, calls))


def _clean(guards: Guardrails, tool: str, text: str, error: bool) -> str:
    """The result without secrets."""
    if tool != RUNBOOK_TOOL or error:
        return guards.clean(text)
    # Chunk by chunk, because a private key without its end line is removed to the end of the text.
    head, chunks = split_chunks(text)
    cleaned = []
    for part in (head, *chunks):
        # The line breaks behind a chunk stay: the next header is one only at the start of a line.
        body = part.rstrip("\n")
        cleaned.append(guards.clean(body) + part[len(body) :])
    return "".join(cleaned)


def _withhold(guards: Guardrails, tool: str, text: str, error: bool) -> tuple[str, bool]:
    """What the shield leaves of a tool result, and whether anything was withheld."""
    if tool != RUNBOOK_TOOL:
        if not any(guards.check(None, [text], "telemetry").flagged):
            return text, False
        return LIST_WITHHELD if tool == LIST_TOOL else RESULT_WITHHELD, True
    head, chunks = (text, []) if error else split_chunks(text)
    parts = [part for part in (head, *chunks) if part]
    flags = guards.check(None, parts, "runbooks").flagged
    if not any(flags):
        return text, False
    kept = "".join(part for part, bad in zip(parts, flags, strict=True) if not bad)
    # The note goes first: at the end it would belong to the last chunk and could be cited.
    return f"{_parts_withheld(sum(flags))}\n{kept}", True


def _tool_span(call: ToolCall, server: str) -> AbstractContextManager[Span]:
    attributes = {
        "gen_ai.operation.name": "execute_tool",
        "gen_ai.tool.name": call.name,
        "gen_ai.tool.call.id": call.id,
        "gen_ai.tool.call.arguments": call.arguments,
    }
    if server:
        attributes["copilot.tool.server"] = server
    return span(f"execute_tool {call.name}", "tool", attributes)


def _record_result(
    current: Span,
    text: str,
    *,
    truncated: bool = False,
    cite: str | None = None,
    error: bool = False,
    withheld: bool = False,
) -> None:
    current.set_attribute("gen_ai.tool.call.result", text)
    current.set_attribute("copilot.tool.result_chars", len(text))
    current.set_attribute("copilot.tool.truncated", truncated)
    if cite:
        current.set_attribute("copilot.tool.cite", cite)
    if withheld:
        current.set_attribute("copilot.tool.withheld", True)
    if error:
        current.set_attribute("error.type", "tool_error")
        current.set_status(StatusCode.ERROR, "tool_error")


def _log_step(**fields: object) -> None:
    # Argument values are free text from the model and may echo tool data, so only a hash is logged.
    _steps_log.info(json.dumps(fields))


async def run_agent(
    question: str,
    llm: ToolLlm,
    toolbox: ToolBox,
    prompt: str,
    settings: AgentSettings,
    guards: Guardrails | None = None,
) -> AgentResult:
    started = time.monotonic()
    prefetch = settings.prefetch and _can_prefetch(
        [spec["function"]["name"] for spec in toolbox.specs]
    )
    guard = RunGuard(settings)
    store = EvidenceStore()
    steps: list[Step] = []
    made: dict[str, str] = {}
    messages: list[dict[str, Any]] = []
    prompt_chars: dict[str, int] = {}
    state = {"executed": 0}
    events = guards.events if guards is not None else []

    def finished(answer: CheckedAnswer, stop: StopReason) -> AgentResult:
        # The only way out, so no answer leaves uncleaned and no guard goes unreported.
        if guards is not None:
            answer = guards.finish(answer)
        _log_step(stop_reason=stop, model_calls=guard.calls, tokens=guard.tokens)
        return AgentResult(
            answer=answer,
            stop_reason=stop,
            steps=steps,
            evidence=store.as_mapping(),
            model_calls=guard.calls,
            total_tokens=guard.tokens,
            wall_seconds=time.monotonic() - started,
            guard_events=tuple(events),
            guard_unavailable=guards is not None and guards.unavailable,
        )

    def add_message(category: str, message: dict[str, Any]) -> None:
        # The only way into `messages`, so each one is counted exactly once.
        messages.append(message)
        prompt_chars[category] = prompt_chars.get(category, 0) + _message_chars(message)

    def add_tool_message(call: ToolCall, text: str, cite: str | None, error: bool) -> None:
        category = "runbook" if call.name == RUNBOOK_TOOL else "telemetry"
        add_message(category, _tool_message(call.id, text, cite, error))

    async def run_tools(reply: ToolReply[ModelAnswer], prefetched: bool = False) -> bool:
        """Runs one assistant turn's calls. True when a repeat ended the run."""
        ended = False
        for call in reply.tool_calls:
            server = toolbox.server_of(call.name) or ""
            if ended:
                text = "not executed: the run ended"
                with _tool_span(call, server) as current:
                    current.set_attribute("copilot.tool.skipped", True)
                    _record_result(current, text)
                add_tool_message(call, text, None, True)
                continue
            index, key, cite = 0, "-", None
            error = skipped = truncated = withheld = False
            with _tool_span(call, server) as current:
                try:
                    arguments = json.loads(call.arguments)
                except json.JSONDecodeError:
                    arguments = None
                if not isinstance(arguments, dict):
                    text, error = "arguments must be a JSON object", True
                    current.set_attribute("copilot.tool.malformed", True)
                else:
                    key = args_hash(call.name, arguments)
                    verdict = guard.check_repeat(call.name, arguments)
                    if verdict != "new":
                        earlier = made.get(key, call.name)
                        text = f"not executed: identical call already made ({earlier})"
                        if verdict == "stop":
                            text = "not executed: repeated calls end the run"
                            ended = True
                        skipped = True
                        current.set_attribute("copilot.tool.skipped", True)
                    else:
                        state["executed"] += 1
                        index = state["executed"]
                        outcome = await toolbox.call(call.name, arguments)
                        # Secrets go first, because a cut inside one would hide it from the rules.
                        whole, error = outcome.text, outcome.is_error
                        if guards is not None:
                            whole = _clean(guards, call.name, whole, error)
                        text = guard.cap(whole)
                        truncated = text != whole
                        if guards is not None:
                            text, withheld = _withhold(guards, call.name, text, error)
                        if withheld:
                            # Not an error that the model may try again: it would come back.
                            error = False
                        if not withheld or call.name == RUNBOOK_TOOL:
                            cite = store.add(call.name, index, text, error)
                        made[key] = cite or call.name
                        if error:
                            guard.forget(call.name, arguments)
                step = Step(
                    index,
                    call.name,
                    server,
                    key,
                    len(text),
                    error,
                    skipped,
                    cite,
                    model_call=guard.calls,
                    prefetched=prefetched,
                    withheld=withheld,
                )
                _record_result(
                    current, text, truncated=truncated, cite=cite, error=error, withheld=withheld
                )
            add_tool_message(call, text, cite, error or skipped)
            steps.append(step)
            _log_step(
                step=index,
                tool=call.name,
                args_hash=key,
                result_chars=len(text),
                tokens=guard.tokens,
                **({"skipped": True} if skipped else {"error": error}),
                **({"withheld": True} if withheld else {}),
            )
        return ended

    def check(parsed: ModelAnswer | None) -> CheckedAnswer:
        assert parsed is not None
        return check_agent_answer(parsed, store)

    # Before the first tool call, because the prefetch searches with the question.
    if guards is not None and guards.check(question, (), "runbooks").question_flagged:
        return finished(refusal("blocked_question"), "blocked")

    add_message("system", {"role": "system", "content": prompt})
    add_message("question", {"role": "user", "content": question})
    if prefetch:
        # They look like the model's own calls, so results, citations and repeats work the same.
        # A failed one stays visible as an error, and the model may make that call again.
        first = _first_calls(question)
        add_message("assistant", first.message)
        await run_tools(first, prefetched=True)
        if not any(s.error or s.withheld for s in steps):
            # Otherwise the model may need the calls to get the information in another way.
            guard.lower_call_limit(settings.prefetch_saved_calls)
    answer: CheckedAnswer | None = None
    stop: StopReason = "max_calls"
    while guard.can_call_with_tools():
        try:
            reply = llm.chat_with_tools(messages, toolbox.specs, ModelAnswer, dict(prompt_chars))
        except PromptRejected:
            events.append("azure_filter")
            answer, stop = refusal("blocked_content"), "blocked"
            break
        except ModelOutputError:
            answer, stop = refusal("invalid_model_output"), "model_error"
            break
        guard.record_call(reply.total_tokens)
        if not reply.tool_calls:
            answer, stop = check(reply.parsed), "answered"
            break
        add_message("assistant", reply.message)
        if await run_tools(reply):
            stop = "repeat"
            break
        if guard.over_budget():
            stop = "token_budget"
            break

    if answer is None:
        add_message("question", {"role": "user", "content": FINAL_REQUEST})
        try:
            final = llm.chat_with_tools(messages, None, ModelAnswer, dict(prompt_chars))
            guard.record_call(final.total_tokens)
            answer = check(final.parsed)
        except PromptRejected:
            events.append("azure_filter")
            answer, stop = refusal("blocked_content"), "blocked"
        except ModelOutputError:
            answer = refusal("invalid_model_output")

    return finished(answer, stop)
