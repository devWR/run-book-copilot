import asyncio
import os

import pytest
from pydantic import BaseModel

from adapters.azure.llm_client import CallLimitExceeded
from evals.gate_judges import (
    DeepEvalJudgeModel,
    JudgeError,
    RagasJudgeLlm,
    deepeval_faithfulness,
    ragas_faithfulness,
)
from fakes import FakeLlm

CONTEXTS = ["Orders returns 503 when payments fails."]


class Verdict(BaseModel):
    ok: bool


def prompt_value(text: str):
    from langchain_core.prompt_values import StringPromptValue

    return StringPromptValue(text=text)


def test_importing_the_judges_turns_library_telemetry_off():
    assert os.environ["RAGAS_DO_NOT_TRACK"] == "true"
    assert os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] == "YES"


def test_ragas_llm_answers_through_the_client_and_counts_the_call():
    llm = FakeLlm(5, chat=["reply"])
    result = RagasJudgeLlm(llm).generate_text(prompt_value("hello"))
    assert result.generations[0][0].text == "reply"
    assert llm.calls == 1
    assert llm.last_messages == [{"role": "user", "content": "hello"}]


def test_ragas_llm_async_path_uses_the_same_client():
    llm = FakeLlm(5, chat=["reply"])
    result = asyncio.run(RagasJudgeLlm(llm).agenerate_text(prompt_value("hello")))
    assert result.generations[0][0].text == "reply"
    assert llm.calls == 1


def test_ragas_llm_stops_at_the_call_limit():
    with pytest.raises(CallLimitExceeded):
        RagasJudgeLlm(FakeLlm(0)).generate_text(prompt_value("hello"))


def test_deepeval_model_returns_text_without_a_schema():
    llm = FakeLlm(5, chat=["reply"])
    assert DeepEvalJudgeModel(llm, "judge-model").generate("hello") == "reply"
    assert llm.calls == 1


def test_deepeval_model_uses_structured_output_when_given_a_schema():
    llm = FakeLlm(5, chat=[Verdict(ok=True)])
    assert DeepEvalJudgeModel(llm, "judge-model").generate("hello", schema=Verdict) == Verdict(
        ok=True
    )


def test_deepeval_model_reports_the_deployment_name():
    assert DeepEvalJudgeModel(FakeLlm(1), "judge-model").get_model_name() == "judge-model"


def test_ragas_faithfulness_fails_loudly_when_the_judge_replies_garbage():
    llm = FakeLlm(20, chat=["not json"] * 20)
    with pytest.raises(JudgeError):
        ragas_faithfulness(llm, "why 503?", "Because payments failed.", CONTEXTS)


def test_ragas_faithfulness_reports_a_call_limit_as_a_judge_error():
    with pytest.raises(JudgeError, match="call limit"):
        ragas_faithfulness(FakeLlm(0), "why 503?", "Because payments failed.", CONTEXTS)


def test_deepeval_faithfulness_fails_loudly_when_the_judge_replies_garbage():
    llm = FakeLlm(20, chat=["not json"] * 20)
    with pytest.raises(JudgeError):
        deepeval_faithfulness(llm, "why 503?", "Because payments failed.", CONTEXTS)


def test_deepeval_faithfulness_reports_a_call_limit_as_a_judge_error():
    with pytest.raises(JudgeError, match="call limit"):
        deepeval_faithfulness(FakeLlm(0), "why 503?", "Because payments failed.", CONTEXTS)
