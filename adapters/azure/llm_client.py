from typing import Any, TypeVar

import openai
from pydantic import BaseModel, ValidationError

from core.models import ToolCall, ToolReply
from core.settings import AzureOpenAISettings

T = TypeVar("T", bound=BaseModel)


class CallLimitExceeded(RuntimeError):
    pass


class ModelOutputError(RuntimeError):
    pass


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

    @property
    def calls(self) -> int:
        return self._calls

    def _count(self) -> None:
        # Counted before the call, so a failing call still spends budget.
        if self._calls >= self._max_calls:
            raise CallLimitExceeded(f"call limit of {self._max_calls} reached")
        self._calls += 1

    def chat_structured(self, messages: list[dict[str, str]], response_model: type[T]) -> T:
        self._count()
        try:
            completion = self._sdk.chat.completions.parse(
                messages=messages,
                model=self._chat_deployment,
                response_format=response_model,
                temperature=self._temperature,
            )
        except (
            ValidationError,
            openai.LengthFinishReasonError,
            openai.ContentFilterFinishReasonError,
        ) as e:
            raise ModelOutputError(f"model output did not parse: {type(e).__name__}") from e
        parsed = completion.choices[0].message.parsed
        if parsed is None:
            raise ModelOutputError("model returned no parsed output")
        return parsed

    def chat_with_tools(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        response_model: type[T],
    ) -> ToolReply[T]:
        self._count()
        kwargs: dict[str, Any] = {}
        if tools:
            kwargs = {"tools": tools, "parallel_tool_calls": True}
        try:
            completion = self._sdk.chat.completions.parse(
                messages=messages,
                model=self._chat_deployment,
                response_format=response_model,
                temperature=self._temperature,
                **kwargs,
            )
        except (
            ValidationError,
            openai.LengthFinishReasonError,
            openai.ContentFilterFinishReasonError,
        ) as e:
            raise ModelOutputError(f"model output did not parse: {type(e).__name__}") from e
        message = completion.choices[0].message
        calls = tuple(
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments)
            for c in (message.tool_calls or [])
        )
        parsed = None if calls else message.parsed
        if not calls and parsed is None:
            raise ModelOutputError("model returned neither tool calls nor a parsed answer")
        usage = getattr(completion, "usage", None)
        wire: dict[str, Any] = {"role": "assistant", "content": message.content}
        if calls:
            wire["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in calls
            ]
        return ToolReply(
            tool_calls=calls,
            parsed=parsed,
            total_tokens=usage.total_tokens if usage else 0,
            message=wire,
        )

    def embed(self, texts: list[str]) -> list[list[float]]:
        self._count()
        response = self._sdk.embeddings.create(input=texts, model=self._embedding_deployment)
        vectors = [item.embedding for item in sorted(response.data, key=lambda d: d.index)]
        if any(len(v) != self._embedding_dimensions for v in vectors):
            raise ModelOutputError(
                f"embedding size differs from configured {self._embedding_dimensions}"
            )
        return vectors
