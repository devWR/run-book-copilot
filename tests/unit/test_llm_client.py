from types import SimpleNamespace

import openai
import pytest
from pydantic import BaseModel

from adapters.azure.llm_client import CallLimitExceeded, LlmClient, ModelOutputError


class Echo(BaseModel):
    text: str


HI = Echo(text="hi")


class FakeSdk:
    def __init__(self, parsed=HI, dims=3, fail=False):
        self.parsed, self.dims, self.fail = parsed, dims, fail
        self.embedding_calls = 0
        self.last_embed_model = self.last_chat_model = None
        self.last_temperature = None
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
        self.embeddings = SimpleNamespace(create=self._embed)

    def _parse(self, *, messages, model, response_format, temperature):
        self.last_chat_model, self.last_temperature = model, temperature
        msg = SimpleNamespace(parsed=self.parsed, refusal=None)
        return SimpleNamespace(choices=[SimpleNamespace(message=msg)])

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
