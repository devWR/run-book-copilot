import json
import logging
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from functools import partial
from typing import Any, TypeVar

import openai
from opentelemetry.trace import Span
from pydantic import BaseModel, ValidationError

from core.models import ToolCall, ToolReply, tool_call_message
from core.settings import AzureOpenAISettings
from core.tracing import (
    INPUT_MESSAGES,
    OUTPUT_MESSAGES,
    TOKENS_PREFIX,
    add_run_tokens,
    estimate_tokens,
    messages_json,
    span,
)
from core.usage import Usage, int_or_none, usage_of

T = TypeVar("T", bound=BaseModel)

_log = logging.getLogger(__name__)


class CallLimitExceeded(RuntimeError):
    pass


class ModelOutputError(RuntimeError):
    pass


class PromptRejected(ModelOutputError):
    """Azure refused the prompt itself, so asking again or asking another model fails too."""


def _strict_schema(node: Any) -> Any:
    """Structured outputs in strict mode need every object closed and every property required."""
    if isinstance(node, list):
        return [_strict_schema(n) for n in node]
    if not isinstance(node, dict):
        return node
    out = {k: _strict_schema(v) for k, v in node.items()}
    if out.get("type") == "object" and "properties" in out:
        out["additionalProperties"] = False
        out["required"] = list(out["properties"])
    return out


def _guarded(work: Callable[..., Any], *args: Any) -> Any:
    """Runs tracing work. A bug in it must not fail a model call that was already paid for."""
    try:
        return work(*args)
    except Exception as exc:
        _log.warning("tracing a model call failed with %s", type(exc).__name__)
        return None


def _output_message(message: Any) -> dict[str, Any]:
    calls = [
        {
            "id": getattr(c, "id", None),
            "function": {
                "name": getattr(getattr(c, "function", None), "name", None),
                "arguments": getattr(getattr(c, "function", None), "arguments", None),
            },
        }
        for c in getattr(message, "tool_calls", None) or []
    ]
    out: dict[str, Any] = {"role": "assistant", "content": getattr(message, "content", None)}
    if calls:
        out["tool_calls"] = calls
    return out


class _Recorder:
    """Puts what a reply reports onto its span. Replies from fakes may lack any of it."""

    def __init__(
        self,
        span_: Span,
        prompt_chars: Mapping[str, int] | None,
        tools: list[dict[str, Any]] | None,
        schema: Callable[[], Any] | None,
        add_usage: Callable[[Usage], None],
    ) -> None:
        self._span = span_
        self._add_usage = add_usage
        self._prompt_chars = prompt_chars
        self._tools = tools
        self._schema = schema

    def record(self, response: Any) -> Any:
        if response is not None:
            # The call itself was counted when it started, so that a failed one counts too.
            self._add_usage(usage_of(response) - Usage(calls=1))
        if response is not None and self._span.is_recording():
            # Usage first, because cost depends on it. Each part is guarded on its own.
            input_tokens = _guarded(self._record_usage, response)
            _guarded(self._record_reply, response)
            if input_tokens is not None and self._prompt_chars is not None:
                _guarded(self._estimate, input_tokens)
        return response

    def _record_usage(self, response: Any) -> int | None:
        usage = getattr(response, "usage", None)
        input_tokens = int_or_none(getattr(usage, "prompt_tokens", None))
        output_tokens = int_or_none(getattr(usage, "completion_tokens", None))
        details = getattr(usage, "prompt_tokens_details", None)
        cached = int_or_none(getattr(details, "cached_tokens", None))
        # OpenAI's prompt_tokens already includes the cached ones, so it is sent unchanged.
        for key, value in (
            ("input_tokens", input_tokens),
            ("output_tokens", output_tokens),
            ("cache_read.input_tokens", cached),
        ):
            if value is not None:
                self._span.set_attribute(f"gen_ai.usage.{key}", value)
        return input_tokens

    def _record_reply(self, response: Any) -> None:
        attrs: dict[str, Any] = {}
        model = getattr(response, "model", None)
        if isinstance(model, str):
            attrs["gen_ai.response.model"] = model
        choices = list(getattr(response, "choices", None) or [])
        reasons = [
            c.finish_reason for c in choices if isinstance(getattr(c, "finish_reason", None), str)
        ]
        if reasons:
            attrs["gen_ai.response.finish_reasons"] = reasons
        self._span.set_attributes(attrs)
        if choices:
            message = _output_message(getattr(choices[0], "message", None))
            self._span.set_attribute(OUTPUT_MESSAGES, messages_json([message]))

    def _estimate(self, input_tokens: int) -> None:
        chars = dict(self._prompt_chars or {})
        if self._tools:
            chars["tool_definitions"] = len(json.dumps(self._tools))
        if self._schema is not None:
            chars["response_schema"] = len(json.dumps(self._schema()))
        estimate = estimate_tokens(chars, input_tokens)
        self._span.set_attributes({TOKENS_PREFIX + k: v for k, v in estimate.items()})
        add_run_tokens(estimate)


def build_sdk_client(settings: AzureOpenAISettings) -> openai.AzureOpenAI:
    # AWS: Amazon Bedrock (Claude for chat, Titan for embeddings)
    return openai.AzureOpenAI(
        azure_endpoint=settings.endpoint,
        api_key=settings.api_key.get_secret_value(),
        api_version=settings.api_version,
    )


class LlmClient:
    """One instance per run (one chat request or one ingestion), so the counter is per run."""

    def __init__(
        self,
        sdk_client: Any,
        chat_deployment: str,
        embedding_deployment: str,
        embedding_dimensions: int,
        max_calls: int,
        temperature: float = 0.0,
    ) -> None:
        self._sdk = sdk_client
        self._chat_deployment = chat_deployment
        self._embedding_deployment = embedding_deployment
        self._embedding_dimensions = embedding_dimensions
        self._max_calls = max_calls
        self._temperature = temperature
        self._calls = 0
        self._usage: dict[str, Usage] = {}

    @property
    def calls(self) -> int:
        return self._calls

    @property
    def chat_deployment(self) -> str:
        return self._chat_deployment

    @property
    def usage(self) -> dict[str, Usage]:
        """What this client used so far, per deployment. A copy, so two can be compared."""
        return dict(self._usage)

    def _add_usage(self, deployment: str, usage: Usage) -> None:
        self._usage[deployment] = self._usage.get(deployment, Usage()) + usage

    def _count(self) -> None:
        # Counted before the call, so a failing call still spends budget.
        if self._calls >= self._max_calls:
            raise CallLimitExceeded(f"call limit of {self._max_calls} reached")
        self._calls += 1

    @contextmanager
    def _traced(
        self,
        operation: str,
        deployment: str,
        *,
        messages: list[dict[str, Any]] | None = None,
        temperature: float | None = None,
        prompt_chars: Mapping[str, int] | None = None,
        tools: list[dict[str, Any]] | None = None,
        schema: Callable[[], Any] | None = None,
        attributes: Mapping[str, Any] | None = None,
    ) -> Iterator[_Recorder]:
        """Counts the call, then traces it. The limit check comes first, so it makes no span."""
        self._count()
        self._add_usage(deployment, Usage(calls=1))
        chat = operation == "chat"
        attrs: dict[str, Any] = {
            "gen_ai.operation.name": operation,
            "gen_ai.provider.name": "azure.ai.openai",
            "gen_ai.request.model": deployment,
            **(attributes or {}),
        }
        if temperature is not None:
            attrs["gen_ai.request.temperature"] = temperature
        kind = "generation" if chat else "embedding"
        with span(f"{operation} {deployment}", kind, attrs) as current:
            if messages is not None and current.is_recording():
                _guarded(lambda: current.set_attribute(INPUT_MESSAGES, messages_json(messages)))
            recorder = _Recorder(
                current, prompt_chars, tools, schema, partial(self._add_usage, deployment)
            )
            try:
                yield recorder
            except (openai.LengthFinishReasonError, openai.ContentFilterFinishReasonError) as e:
                # A reply cut off by the length limit still cost tokens.
                recorder.record(getattr(e, "completion", None))
                raise
            except openai.BadRequestError as e:
                if e.code != "content_filter":
                    raise
                # The provider's text can quote the prompt, so none of it is kept.
                raise PromptRejected("the prompt was rejected by the content filter") from None
            except ValidationError:
                # parse() raises before it returns the reply, so what that reply cost is lost.
                self._add_usage(deployment, Usage(unmetered=1))
                raise

    def chat_structured(
        self,
        messages: list[dict[str, str]],
        response_model: type[T],
        prompt_chars: Mapping[str, int] | None = None,
        deployment: str | None = None,
    ) -> T:
        """`deployment` sends this one call to another model, inside the same call limit."""
        model = deployment or self._chat_deployment
        try:
            with self._traced(
                "chat",
                model,
                messages=messages,
                temperature=self._temperature,
                prompt_chars=prompt_chars,
                schema=lambda: _strict_schema(response_model.model_json_schema()),
            ) as trace:
                completion = trace.record(
                    self._sdk.chat.completions.parse(
                        messages=messages,
                        model=model,
                        response_format=response_model,
                        temperature=self._temperature,
                    )
                )
                parsed = completion.choices[0].message.parsed
                if parsed is None:
                    raise ModelOutputError("model returned no parsed output")
                return parsed
        except (
            ValidationError,
            openai.LengthFinishReasonError,
            openai.ContentFilterFinishReasonError,
        ) as e:
            raise ModelOutputError(f"model output did not parse: {type(e).__name__}") from e

    def chat_text(self, messages: list[dict[str, str]], temperature: float | None = None) -> str:
        """Plain text reply, for callers that cannot use a schema (the eval libraries' judges)."""
        effective = self._temperature if temperature is None else temperature
        with self._traced(
            "chat", self._chat_deployment, messages=messages, temperature=effective
        ) as trace:
            completion = trace.record(
                self._sdk.chat.completions.create(
                    messages=messages, model=self._chat_deployment, temperature=effective
                )
            )
            choice = completion.choices[0]
            if choice.finish_reason in ("length", "content_filter") or not choice.message.content:
                raise ModelOutputError(f"model returned no usable text: {choice.finish_reason}")
            return choice.message.content

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_model: type[T],
        prompt_chars: Mapping[str, int] | None = None,
    ) -> ToolReply[T]:
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs = {"tools": tools, "parallel_tool_calls": True}
        schema = _strict_schema(response_model.model_json_schema())
        with self._traced(
            "chat",
            self._chat_deployment,
            messages=messages,
            temperature=self._temperature,
            prompt_chars=prompt_chars,
            tools=tools,
            schema=lambda: schema,
        ) as trace:
            # create(), not parse(): parse() only accepts strict tool schemas, and MCP tool schemas
            # are not strict. The answer is validated with pydantic below instead.
            completion = trace.record(
                self._sdk.chat.completions.create(
                    messages=messages,
                    model=self._chat_deployment,
                    response_format={
                        "type": "json_schema",
                        "json_schema": {
                            "name": response_model.__name__,
                            "strict": True,
                            "schema": schema,
                        },
                    },
                    temperature=self._temperature,
                    **kwargs,
                )
            )
            choice = completion.choices[0]
            message = choice.message
            calls = tuple(
                ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
                for c in (message.tool_calls or [])
            )
            parsed = None
            if not calls:
                if choice.finish_reason in ("length", "content_filter") or not message.content:
                    raise ModelOutputError(
                        f"model returned no usable answer: {choice.finish_reason}"
                    )
                try:
                    parsed = response_model.model_validate_json(message.content)
                except ValidationError as e:
                    raise ModelOutputError("model output did not parse: ValidationError") from e
            usage = getattr(completion, "usage", None)
            wire: dict[str, Any] = {"role": "assistant", "content": message.content}
            if calls:
                wire = tool_call_message(message.content, calls)
            return ToolReply(
                tool_calls=calls,
                parsed=parsed,
                total_tokens=usage.total_tokens if usage else 0,
                message=wire,
            )

    def embed(self, texts: list[str]) -> list[list[float]]:
        with self._traced(
            "embeddings",
            self._embedding_deployment,
            attributes={"copilot.embedding.inputs": len(texts)},
        ) as trace:
            response = trace.record(
                self._sdk.embeddings.create(input=texts, model=self._embedding_deployment)
            )
            vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
            if any(len(v) != self._embedding_dimensions for v in vectors):
                raise ModelOutputError(
                    f"embedding size differs from configured {self._embedding_dimensions}"
                )
            return vectors
