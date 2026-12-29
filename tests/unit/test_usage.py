from types import SimpleNamespace

import openai
import pytest
from pydantic import BaseModel

from adapters.azure.llm_client import LlmClient, ModelOutputError
from core.settings import ModelPrice, SettingsError, load_settings
from core.usage import Usage, price, since, usage_of

PRICES = {
    "mini": ModelPrice(input=0.40, cached_input=0.10, output=1.60),
    "emb": ModelPrice(input=0.10),
}


def reply(prompt=100, completion=20, cached=40):
    return SimpleNamespace(
        usage=SimpleNamespace(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + (completion or 0),
            prompt_tokens_details=SimpleNamespace(cached_tokens=cached),
        )
    )


def test_the_measured_chat_answer_costs_what_the_price_list_says():
    cost = price({"mini": Usage(1, 1096, 269, 138)}, PRICES)
    assert cost is not None
    assert cost.billed_usd == pytest.approx(0.0005785)
    # The same call with no cached discount.
    assert cost.full_price_usd == pytest.approx(0.0006592)


def test_costs_of_several_deployments_add_up():
    cost = price({"mini": Usage(1, 1_000_000, 0, 0), "emb": Usage(1, 1_000_000, 0, 0)}, PRICES)
    assert cost is not None and cost.billed_usd == pytest.approx(0.50)


def test_a_deployment_without_a_price_has_no_cost():
    assert price({"mini": Usage(1, 10, 0, 1), "other": Usage(1, 10, 0, 1)}, PRICES) is None


def test_a_reply_without_usage_has_no_cost():
    assert usage_of(SimpleNamespace(usage=None)) == Usage(calls=1, unmetered=1)
    assert price({"mini": Usage(calls=1, unmetered=1)}, PRICES) is None


def test_no_calls_cost_nothing():
    cost = price({}, PRICES)
    assert cost is not None and cost.billed_usd == 0


def test_cached_tokens_without_a_cached_price_pay_the_full_price():
    cost = price({"emb": Usage(1, 1_000_000, 500_000, 0)}, PRICES)
    assert cost is not None and cost.billed_usd == pytest.approx(0.10)


def test_since_leaves_out_deployments_that_did_nothing():
    before = {"mini": Usage(1, 100, 40, 20), "emb": Usage(1, 7, 0, 0)}
    after = {"mini": Usage(3, 300, 90, 50), "emb": Usage(1, 7, 0, 0)}
    assert since(before, after) == {"mini": Usage(2, 200, 50, 30)}


class Sdk:
    def __init__(self, result):
        self.result = result
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))
        self.embeddings = SimpleNamespace(create=self._embed)

    def _create(self, **kwargs):
        if isinstance(self.result, Exception):
            raise self.result
        choice = SimpleNamespace(message=SimpleNamespace(content="hi"), finish_reason="stop")
        return SimpleNamespace(choices=[choice], usage=self.result.usage)

    def _embed(self, *, input, model):
        data = [SimpleNamespace(index=i, embedding=[0.0] * 3) for i in range(len(input))]
        return SimpleNamespace(data=data, usage=SimpleNamespace(prompt_tokens=7, total_tokens=7))


MSG = [{"role": "user", "content": "q"}]


def test_the_client_adds_up_usage_per_deployment_without_tracing():
    llm = LlmClient(Sdk(reply()), "mini", "emb", 3, max_calls=5)
    llm.embed(["a"])
    llm.chat_text(MSG)
    llm.chat_text(MSG)
    assert llm.usage == {"emb": Usage(1, 7, 0, 0), "mini": Usage(2, 200, 80, 40)}


def test_usage_is_a_snapshot():
    llm = LlmClient(Sdk(reply()), "mini", "emb", 3, max_calls=5)
    before = llm.usage
    llm.chat_text(MSG)
    assert before == {}


def test_a_failed_call_is_counted_but_not_priced_as_unknown():
    llm = LlmClient(Sdk(openai.OpenAIError("boom")), "mini", "emb", 3, max_calls=5)
    with pytest.raises(openai.OpenAIError):
        llm.chat_text(MSG)
    assert llm.usage == {"mini": Usage(calls=1)}


def test_the_shipped_config_prices_every_deployment_it_names(full_env):
    settings = load_settings(env=full_env)
    named = {
        settings.azure_openai.chat_deployment,
        settings.azure_openai.embedding_deployment,
        settings.eval.judge_deployment,
    }
    assert named <= set(settings.pricing.models)


def test_a_negative_price_is_rejected(tmp_path, full_env):
    text = open("config/settings.toml", encoding="utf-8").read()
    path = tmp_path / "settings.toml"
    path.write_text(text.replace("cached_input = 0.10", "cached_input = -1", 1), encoding="utf-8")
    with pytest.raises(SettingsError, match="cached_input"):
        load_settings(path, env=full_env)


def test_a_reply_that_does_not_parse_was_billed_so_its_cost_is_unknown():
    class Answer(BaseModel):
        text: str

    def parse(**kwargs):
        Answer.model_validate_json("not json")

    sdk = Sdk(reply())
    sdk.chat.completions.parse = parse
    llm = LlmClient(sdk, "mini", "emb", 3, max_calls=5)
    with pytest.raises(ModelOutputError):
        llm.chat_structured(MSG, Answer)
    assert llm.usage == {"mini": Usage(calls=1, unmetered=1)}
