from types import SimpleNamespace

import httpx
import openai
import pytest
from pydantic import BaseModel

from adapters.azure.llm_client import (
    CallLimitExceeded,
    LlmClient,
    ModelOutputError,
    PromptRejected,
)


class Echo(BaseModel):
    text: str


HI = Echo(text="hi")


class FakeSdk:
    def __init__(self, parsed=HI, dims=3, fail=False, text="plain", finish_reason="stop"):
        self.parsed, self.dims, self.fail = parsed, dims, fail
        self.text, self.finish_reason = text, finish_reason
        self.embedding_calls = 0
        self.last_embed_model = self.last_chat_model = None
        self.last_temperature = None
        self.chat = SimpleNamespace(
            completions=SimpleNamespace(parse=self._parse, create=self._create)
        )
        self.embeddings = SimpleNamespace(create=self._embed)

    def _parse(self, *, messages, model, response_format, temperature):
        self.last_chat_model, self.last_temperature = model, temperature
        msg = SimpleNamespace(parsed=self.parsed, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

    def _create(self, *, messages, model, temperature):
        self.last_chat_model, self.last_temperature = model, temperature
        choice = SimpleNamespace(
            message=SimpleNamespace(content=self.text), finish_reason=self.finish_reason
        )
        return SimpleNamespace(choices=[choice])

    def _embed(self, *, input, model):
        self.embedding_calls += 1
        self.last_embed_model = model
        if self.fail:
            raise RuntimeError("boom")
        data = [
            SimpleNamespace(index=i, embedding=[float(i)] * self.dims) for i in range(len(input))
        ]
        return SimpleNamespace(data=list(reversed(data)))


MSG = [{"role": "user", "content": "q"}]


def test_counts_chat_and_embed_calls():
    llm = LlmClient(FakeSdk(), "chat", "emb", 3, max_calls=5)
    llm.embed(["a", "b"])
    llm.chat_structured(MSG, Echo)
    assert llm.calls == 2


def test_limit_raises_before_sdk_call():
    sdk = FakeSdk()
    llm = LlmClient(sdk, "chat", "emb", 3, max_calls=1)
    llm.embed(["a"])
    with pytest.raises(CallLimitExceeded):
        llm.embed(["b"])
    assert sdk.embedding_calls == 1


def test_failed_call_still_counts():
    llm = LlmClient(FakeSdk(fail=True), "chat", "emb", 3, max_calls=2)
    with pytest.raises(RuntimeError):
        llm.embed(["a"])
    assert llm.calls == 1


def test_parsed_none_raises_model_output_error():
    llm = LlmClient(FakeSdk(parsed=None), "chat", "emb", 3, max_calls=2)
    with pytest.raises(ModelOutputError):
        llm.chat_structured(MSG, Echo)


def test_uses_deployment_names_and_temperature():
    sdk = FakeSdk()
    llm = LlmClient(sdk, "chat-dep", "emb-dep", 3, max_calls=5, temperature=0.0)
    llm.embed(["a"])
    assert llm.chat_structured(MSG, Echo) == Echo(text="hi")
    assert sdk.last_embed_model == "emb-dep" and sdk.last_chat_model == "chat-dep"
    assert sdk.last_temperature == 0.0


def test_embed_returns_vectors_in_input_order():
    llm = LlmClient(FakeSdk(), "chat", "emb", 3, max_calls=5)
    assert llm.embed(["a", "b"]) == [[0.0] * 3, [1.0] * 3]


def test_wrong_vector_size_raises():
    llm = LlmClient(FakeSdk(dims=2), "chat", "emb", 3, max_calls=5)
    with pytest.raises(ModelOutputError):
        llm.embed(["a"])


def test_content_filter_becomes_model_output_error():
    sdk = FakeSdk()

    def filtered(**kwargs):
        raise openai.ContentFilterFinishReasonError()

    sdk.chat.completions.parse = filtered
    with pytest.raises(ModelOutputError):
        LlmClient(sdk, "chat", "emb", 3, max_calls=2).chat_structured(MSG, Echo)


USAGE = SimpleNamespace(total_tokens=321)


class ToolSdk:
    """Records the kwargs of every create call and returns a scripted message."""

    def __init__(self, tool_calls=(), content=None, usage=USAGE, raises=None, finish_reason="stop"):
        self.kwargs: list[dict] = []
        self._tool_calls, self._content, self._usage = tool_calls, content, usage
        self._raises, self._finish = raises, finish_reason
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.kwargs.append(kwargs)
        if self._raises:
            raise self._raises
        calls = [
            SimpleNamespace(
                id=cid, type="function", function=SimpleNamespace(name=name, arguments=args)
            )
            for cid, name, args in self._tool_calls
        ]
        msg = SimpleNamespace(content=self._content, tool_calls=calls or None, refusal=None)
        choice = SimpleNamespace(message=msg, finish_reason=self._finish)
        return SimpleNamespace(choices=[choice], usage=self._usage)


TOOLS = [{"type": "function", "function": {"name": "t", "description": "d", "parameters": {}}}]
HI_JSON = HI.model_dump_json()


def tool_llm(sdk, max_calls=5):
    return LlmClient(sdk, "chat", "emb", 3, max_calls=max_calls)


def test_chat_with_tools_counts_before_calling():
    sdk = ToolSdk(content=HI_JSON)
    llm = tool_llm(sdk, max_calls=1)
    llm.chat_with_tools(MSG, TOOLS, Echo)
    with pytest.raises(CallLimitExceeded):
        llm.chat_with_tools(MSG, TOOLS, Echo)
    assert len(sdk.kwargs) == 1


def test_tools_are_sent_with_parallel_calls():
    sdk = ToolSdk(content=HI_JSON)
    tool_llm(sdk).chat_with_tools(MSG, TOOLS, Echo)
    assert sdk.kwargs[0]["tools"] == TOOLS
    assert sdk.kwargs[0]["parallel_tool_calls"] is True


def test_no_tools_means_no_tool_arguments():
    sdk = ToolSdk(content=HI_JSON)
    tool_llm(sdk).chat_with_tools(MSG, None, Echo)
    assert "tools" not in sdk.kwargs[0]
    assert "parallel_tool_calls" not in sdk.kwargs[0]


def test_response_format_is_a_strict_schema_of_the_model():
    sdk = ToolSdk(content=HI_JSON)
    tool_llm(sdk).chat_with_tools(MSG, TOOLS, Echo)
    fmt = sdk.kwargs[0]["response_format"]["json_schema"]
    assert fmt["strict"] is True and fmt["name"] == "Echo"
    assert fmt["schema"]["additionalProperties"] is False
    assert fmt["schema"]["required"] == ["text"]


def test_strict_schema_closes_nested_objects():
    from rag.models import ModelAnswer

    sdk = ToolSdk(
        content='{"answerable": false, "answer": "x", "citations": []}',
    )
    tool_llm(sdk).chat_with_tools(MSG, None, ModelAnswer)
    defs = sdk.kwargs[0]["response_format"]["json_schema"]["schema"]["$defs"]
    assert defs["Citation"]["additionalProperties"] is False
    assert defs["Citation"]["required"] == ["chunk_id", "quote"]


def test_tool_calls_and_message_are_returned():
    sdk = ToolSdk(tool_calls=[("c1", "a", '{"x": 1}'), ("c2", "b", "{}")])
    reply = tool_llm(sdk).chat_with_tools(MSG, TOOLS, Echo)
    assert [(c.id, c.name, c.arguments) for c in reply.tool_calls] == [
        ("c1", "a", '{"x": 1}'),
        ("c2", "b", "{}"),
    ]
    assert reply.parsed is None
    assert reply.message["role"] == "assistant"
    assert reply.message["tool_calls"][0]["function"]["name"] == "a"
    assert reply.message["tool_calls"][0]["id"] == "c1"


def test_text_turn_is_parsed_into_the_model():
    reply = tool_llm(ToolSdk(content=HI_JSON)).chat_with_tools(MSG, TOOLS, Echo)
    assert reply.parsed == HI and reply.tool_calls == ()


def test_total_tokens_read_from_usage():
    assert tool_llm(ToolSdk(content=HI_JSON)).chat_with_tools(MSG, TOOLS, Echo).total_tokens == 321
    reply = tool_llm(ToolSdk(content=HI_JSON, usage=None)).chat_with_tools(MSG, TOOLS, Echo)
    assert reply.total_tokens == 0


@pytest.mark.parametrize(
    "sdk",
    [
        ToolSdk(content="not json"),
        ToolSdk(content='{"wrong": 1}'),
        ToolSdk(content=HI_JSON, finish_reason="length"),
        ToolSdk(content=HI_JSON, finish_reason="content_filter"),
        ToolSdk(content=None),
    ],
)
def test_unusable_reply_raises_model_output_error(sdk):
    with pytest.raises(ModelOutputError):
        tool_llm(sdk).chat_with_tools(MSG, TOOLS, Echo)


def test_chat_text_returns_the_content_and_counts_one_call():
    sdk = FakeSdk(text="hello")
    llm = LlmClient(sdk, "chat", "emb", 3, max_calls=5, temperature=0.0)
    assert llm.chat_text(MSG) == "hello"
    assert llm.calls == 1 and sdk.last_chat_model == "chat"


def test_chat_text_passes_a_temperature_override():
    sdk = FakeSdk()
    LlmClient(sdk, "chat", "emb", 3, max_calls=5, temperature=0.0).chat_text(MSG, temperature=0.7)
    assert sdk.last_temperature == 0.7


def test_chat_text_stops_at_the_call_limit():
    llm = LlmClient(FakeSdk(), "chat", "emb", 3, max_calls=1)
    llm.chat_text(MSG)
    with pytest.raises(CallLimitExceeded):
        llm.chat_text(MSG)


@pytest.mark.parametrize(("text", "finish"), [("", "stop"), (None, "stop"), ("cut", "length")])
def test_chat_text_rejects_empty_or_truncated_output(text, finish):
    llm = LlmClient(FakeSdk(text=text, finish_reason=finish), "chat", "emb", 3, max_calls=5)
    with pytest.raises(ModelOutputError):
        llm.chat_text(MSG)


# --- spans ---


def usage(prompt=100, completion=20, cached=40):
    details = None if cached is None else SimpleNamespace(cached_tokens=cached)
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=completion,
        total_tokens=prompt + completion,
        prompt_tokens_details=details,
    )


def completion(content="hi", parsed=HI, finish="stop", with_usage=True, model="gpt-4.1-mini-2025"):
    msg = SimpleNamespace(content=content, parsed=parsed, tool_calls=None, refusal=None)
    return SimpleNamespace(
        choices=[SimpleNamespace(message=msg, finish_reason=finish)],
        usage=usage() if with_usage else None,
        model=model,
    )


class SpanSdk:
    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply or completion(), error
        create = self._create
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=create, create=create))
        self.embeddings = SimpleNamespace(create=self._embed)

    def _create(self, **kwargs):
        if self.error:
            raise self.error
        return self.reply

    def _embed(self, *, input, model):
        if self.error:
            raise self.error
        data = [SimpleNamespace(index=i, embedding=[0.0] * 3) for i in range(len(input))]
        return SimpleNamespace(
            data=data,
            model="text-embedding-ada-002",
            usage=SimpleNamespace(prompt_tokens=7, total_tokens=7),
        )


def span_llm(sdk, max_calls=5):
    return LlmClient(sdk, "chat-dep", "emb-dep", 3, max_calls=max_calls, temperature=0.2)


def only_span(spans):
    (s,) = spans.get_finished_spans()
    return s


def test_chat_structured_makes_a_generation_span(spans):
    span_llm(SpanSdk()).chat_structured(MSG, Echo)
    s = only_span(spans)
    a = s.attributes
    assert s.name == "chat chat-dep"
    assert a["langfuse.observation.type"] == "generation"
    assert a["gen_ai.operation.name"] == "chat"
    assert a["gen_ai.provider.name"] == "azure.ai.openai"
    assert a["gen_ai.request.model"] == "chat-dep"
    assert a["gen_ai.response.model"] == "gpt-4.1-mini-2025"
    assert a["gen_ai.request.temperature"] == 0.2
    assert list(a["gen_ai.response.finish_reasons"]) == ["stop"]
    assert a["gen_ai.usage.input_tokens"] == 100
    assert a["gen_ai.usage.output_tokens"] == 20
    assert a["gen_ai.usage.cache_read.input_tokens"] == 40
    assert '"parts"' in a["gen_ai.input.messages"]
    assert "hi" in a["gen_ai.output.messages"]


def test_chat_text_makes_a_generation_span_with_its_temperature(spans):
    span_llm(SpanSdk()).chat_text(MSG, temperature=0.7)
    s = only_span(spans)
    assert s.name == "chat chat-dep" and s.attributes["gen_ai.request.temperature"] == 0.7


def test_chat_with_tools_makes_a_generation_span(spans):
    span_llm(SpanSdk(completion(content=HI_JSON))).chat_with_tools(MSG, TOOLS, Echo)
    s = only_span(spans)
    assert s.name == "chat chat-dep"
    assert s.attributes["gen_ai.usage.input_tokens"] == 100


def test_embed_makes_an_embedding_span_without_vectors(spans):
    span_llm(SpanSdk()).embed(["a", "b"])
    s = only_span(spans)
    a = s.attributes
    assert s.name == "embeddings emb-dep"
    assert a["langfuse.observation.type"] == "embedding"
    assert a["gen_ai.operation.name"] == "embeddings"
    assert a["gen_ai.request.model"] == "emb-dep"
    assert a["copilot.embedding.inputs"] == 2
    assert a["gen_ai.usage.input_tokens"] == 7
    assert "gen_ai.usage.output_tokens" not in a
    assert "gen_ai.request.temperature" not in a
    assert "gen_ai.input.messages" not in a


def test_missing_usage_leaves_the_token_attributes_out(spans):
    span_llm(SpanSdk(completion(with_usage=False))).chat_structured(MSG, Echo)
    a = only_span(spans).attributes
    assert not [k for k in a if k.startswith("gen_ai.usage")]


def test_no_cached_count_leaves_only_that_attribute_out(spans):
    reply = completion()
    reply.usage = usage(cached=None)
    span_llm(SpanSdk(reply)).chat_structured(MSG, Echo)
    a = only_span(spans).attributes
    assert a["gen_ai.usage.input_tokens"] == 100
    assert "gen_ai.usage.cache_read.input_tokens" not in a


def test_a_reply_cut_off_by_length_is_an_error_span_with_tokens(spans):
    error = openai.LengthFinishReasonError(completion=completion(finish="length"))
    with pytest.raises(ModelOutputError):
        span_llm(SpanSdk(error=error)).chat_structured(MSG, Echo)
    s = only_span(spans)
    assert s.status.status_code.name == "ERROR"
    assert s.attributes["error.type"] == "LengthFinishReasonError"
    assert s.attributes["gen_ai.usage.input_tokens"] == 100
    assert s.attributes["gen_ai.usage.output_tokens"] == 20


def test_content_filter_without_a_completion_is_an_error_span(spans):
    with pytest.raises(ModelOutputError):
        span_llm(SpanSdk(error=openai.ContentFilterFinishReasonError())).chat_structured(MSG, Echo)
    s = only_span(spans)
    assert s.attributes["error.type"] == "ContentFilterFinishReasonError"
    assert "gen_ai.usage.input_tokens" not in s.attributes


def test_model_output_error_after_a_reply_keeps_the_usage(spans):
    reply = completion(content="not json", finish="stop")
    with pytest.raises(ModelOutputError):
        span_llm(SpanSdk(reply)).chat_with_tools(MSG, TOOLS, Echo)
    s = only_span(spans)
    assert s.attributes["error.type"] == "ModelOutputError"
    assert s.attributes["gen_ai.usage.input_tokens"] == 100


def test_a_failing_call_is_an_error_span_with_the_type_only(spans):
    with pytest.raises(RuntimeError):
        span_llm(SpanSdk(error=RuntimeError("secret endpoint"))).embed(["a"])
    s = only_span(spans)
    assert s.attributes["error.type"] == "RuntimeError"
    assert "secret endpoint" not in repr(s.status.description)


def test_the_call_limit_makes_no_span_and_counts_as_before(spans):
    llm = span_llm(SpanSdk(), max_calls=1)
    llm.chat_structured(MSG, Echo)
    with pytest.raises(CallLimitExceeded):
        llm.chat_structured(MSG, Echo)
    assert len(spans.get_finished_spans()) == 1
    assert llm.calls == 1


def test_prompt_chars_estimates_add_up_to_the_input_tokens(spans):
    chars = {"system": 300, "question": 100, "runbook": 600}
    span_llm(SpanSdk(completion(content=HI_JSON))).chat_with_tools(
        MSG, TOOLS, Echo, prompt_chars=chars
    )
    a = only_span(spans).attributes
    prefix = "copilot.prompt_tokens_est."
    est = {k[len(prefix) :]: v for k, v in a.items() if k.startswith(prefix)}
    assert set(est) == {"system", "question", "runbook", "tool_definitions", "response_schema"}
    assert sum(est.values()) == 100


def test_estimates_leave_out_tool_definitions_when_no_tools_are_sent(spans):
    span_llm(SpanSdk(completion(content=HI_JSON))).chat_with_tools(
        MSG, None, Echo, prompt_chars={"system": 10}
    )
    a = only_span(spans).attributes
    assert "copilot.prompt_tokens_est.tool_definitions" not in a
    assert "copilot.prompt_tokens_est.response_schema" in a


def test_chat_structured_estimates_cover_the_schema_only_in_addition(spans):
    span_llm(SpanSdk()).chat_structured(MSG, Echo, prompt_chars={"system": 10})
    a = only_span(spans).attributes
    assert "copilot.prompt_tokens_est.tool_definitions" not in a
    assert (
        a["copilot.prompt_tokens_est.system"] + a["copilot.prompt_tokens_est.response_schema"]
        == 100
    )


def test_no_estimates_without_prompt_chars_or_without_usage(spans):
    span_llm(SpanSdk()).chat_structured(MSG, Echo)
    span_llm(SpanSdk(completion(with_usage=False))).chat_structured(
        MSG, Echo, prompt_chars={"system": 10}
    )
    for s in spans.get_finished_spans():
        assert not [k for k in s.attributes if k.startswith("copilot.prompt_tokens_est.")]


def test_estimates_are_added_to_the_run_totals(spans):
    from core.tracing import question_span

    with question_span("q", "agent", "why?"):
        span_llm(SpanSdk()).chat_structured(MSG, Echo, prompt_chars={"system": 10, "runbook": 10})
        span_llm(SpanSdk()).chat_structured(MSG, Echo, prompt_chars={"system": 10})
    root = next(s for s in spans.get_finished_spans() if s.name == "q")
    # 2 calls with 100 tokens each, all categories together
    total = sum(v for k, v in root.attributes.items() if k.startswith("copilot.prompt_tokens_est."))
    assert total == 200


def test_prompt_chars_does_not_change_the_return_value(spans):
    reply = span_llm(SpanSdk(completion(content=HI_JSON))).chat_with_tools(
        MSG, None, Echo, prompt_chars={"system": 1}
    )
    assert reply.parsed == HI


def test_nothing_is_built_when_tracing_is_off(fresh_tracing, monkeypatch):
    import adapters.azure.llm_client as module

    def boom(*args, **kwargs):
        raise AssertionError("built while not recording")

    monkeypatch.setattr(module, "messages_json", boom)
    assert span_llm(SpanSdk()).chat_structured(MSG, Echo, prompt_chars={"system": 1}) == HI


# --- tracing must not break the call ---


def _raise(*args, **kwargs):
    raise ValueError("tracing bug")


def test_failing_input_messages_do_not_fail_the_call(spans, monkeypatch, caplog):
    import adapters.azure.llm_client as module

    monkeypatch.setattr(module, "messages_json", _raise)
    assert span_llm(SpanSdk()).chat_structured(MSG, Echo) == HI
    a = only_span(spans).attributes
    assert "gen_ai.input.messages" not in a
    assert a["gen_ai.usage.input_tokens"] == 100
    assert "ValueError" in caplog.text and "tracing bug" not in caplog.text


def test_failing_estimate_keeps_the_usage_and_the_return_value(spans, monkeypatch):
    import adapters.azure.llm_client as module

    monkeypatch.setattr(module, "estimate_tokens", _raise)
    assert span_llm(SpanSdk()).chat_structured(MSG, Echo, prompt_chars={"system": 1}) == HI
    a = only_span(spans).attributes
    assert a["gen_ai.usage.input_tokens"] == 100 and a["gen_ai.usage.output_tokens"] == 20


def test_failing_output_message_keeps_the_usage(spans, monkeypatch):
    import adapters.azure.llm_client as module

    monkeypatch.setattr(module, "_output_message", _raise)
    assert span_llm(SpanSdk()).chat_structured(MSG, Echo) == HI
    a = only_span(spans).attributes
    assert a["gen_ai.usage.input_tokens"] == 100
    assert "gen_ai.output.messages" not in a


def test_failing_record_of_a_length_error_still_raises_model_output_error(spans, monkeypatch):
    import adapters.azure.llm_client as module

    monkeypatch.setattr(module, "estimate_tokens", _raise)
    error = openai.LengthFinishReasonError(completion=completion(finish="length"))
    with pytest.raises(ModelOutputError):
        span_llm(SpanSdk(error=error)).chat_structured(MSG, Echo, prompt_chars={"system": 1})
    assert only_span(spans).attributes["gen_ai.usage.input_tokens"] == 100


def test_a_tracing_failure_does_not_hide_the_models_own_error(spans, monkeypatch):
    import adapters.azure.llm_client as module

    monkeypatch.setattr(module, "messages_json", _raise)
    with pytest.raises(RuntimeError):
        span_llm(SpanSdk(error=RuntimeError("x"))).chat_text(MSG)


def test_one_call_can_go_to_another_deployment():
    sdk = SpanSdk(completion())
    llm = LlmClient(sdk, "strong", "emb", 3, max_calls=2)
    llm.chat_structured(MSG, Echo, deployment="cheap")
    llm.chat_structured(MSG, Echo)
    assert list(llm.usage) == ["cheap", "strong"] and llm.calls == 2


def _bad_request(code):
    request = httpx.Request("POST", "https://oai.example.com")
    return openai.BadRequestError(
        "the prompt was filtered: secret detail",
        response=httpx.Response(400, request=request),
        body={"code": code, "message": "secret detail"},
    )


def _rejecting(error):
    sdk = ToolSdk(raises=error)
    sdk.chat.completions.parse = sdk._create
    sdk.embeddings = SimpleNamespace(create=sdk._create)
    return sdk


def _chat_structured(llm):
    return llm.chat_structured(MSG, Echo)


def _chat_text(llm):
    return llm.chat_text(MSG)


def _chat_with_tools(llm):
    return llm.chat_with_tools(MSG, None, Echo)


@pytest.mark.parametrize("call", [_chat_structured, _chat_text, _chat_with_tools])
def test_a_filtered_prompt_raises_prompt_rejected(call):
    llm = tool_llm(_rejecting(_bad_request("content_filter")))
    with pytest.raises(PromptRejected) as raised:
        call(llm)
    assert "secret detail" not in str(raised.value)
    assert isinstance(raised.value, ModelOutputError)


@pytest.mark.parametrize("call", [_chat_structured, _chat_text, _chat_with_tools])
def test_another_bad_request_stays_a_bad_request(call):
    llm = tool_llm(_rejecting(_bad_request("invalid_prompt")))
    with pytest.raises(openai.BadRequestError):
        call(llm)
