"""RAGAS and DeepEval faithfulness, with every judge call routed through an `LlmClient`.

The libraries would otherwise call a model on their own, which skips the call counter and cap.
"""

import asyncio
import math
import os

# Set before the libraries are imported: both send usage data by default, and this project
# keeps its data (even public documents) out of third-party analytics.
os.environ["RAGAS_DO_NOT_TRACK"] = "true"
os.environ["DEEPEVAL_TELEMETRY_OPT_OUT"] = "YES"

from deepeval.metrics import FaithfulnessMetric  # noqa: E402
from deepeval.models import DeepEvalBaseLLM  # noqa: E402
from deepeval.test_case import LLMTestCase  # noqa: E402
from langchain_core.outputs import Generation, LLMResult  # noqa: E402
from ragas.dataset_schema import SingleTurnSample  # noqa: E402
from ragas.llms.base import BaseRagasLLM  # noqa: E402
from ragas.metrics import Faithfulness  # noqa: E402
from ragas.run_config import RunConfig  # noqa: E402

from adapters.azure.llm_client import CallLimitExceeded, LlmClient  # noqa: E402


class JudgeError(RuntimeError):
    """A judge call failed or a library returned no usable score."""


class RagasJudgeLlm(BaseRagasLLM):
    def __init__(self, llm: LlmClient) -> None:
        super().__init__()
        self._llm = llm
        # No library retries: the SDK already retries transient errors, and a retried call
        # that hits the call cap would otherwise wait through ten backoffs before failing.
        self.set_run_config(RunConfig(max_retries=1))

    def generate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):  # type: ignore[no-untyped-def]
        text = self._llm.chat_text(
            [{"role": "user", "content": prompt.to_string()}], temperature=temperature
        )
        return LLMResult(generations=[[Generation(text=text)]])

    async def agenerate_text(self, prompt, n=1, temperature=0.01, stop=None, callbacks=None):  # type: ignore[no-untyped-def]
        return await asyncio.to_thread(self.generate_text, prompt, n, temperature, stop, callbacks)

    def is_finished(self, response: LLMResult) -> bool:
        return True


class DeepEvalJudgeModel(DeepEvalBaseLLM):
    def __init__(self, llm: LlmClient, name: str) -> None:
        self._llm = llm
        self._name = name
        super().__init__(name)

    def load_model(self):  # type: ignore[no-untyped-def]
        return self

    def generate(self, prompt: str, schema=None):  # type: ignore[no-untyped-def]
        messages = [{"role": "user", "content": prompt}]
        if schema is not None:
            return self._llm.chat_structured(messages, schema)
        return self._llm.chat_text(messages)

    async def a_generate(self, prompt: str, schema=None):  # type: ignore[no-untyped-def]
        return await asyncio.to_thread(self.generate, prompt, schema)

    def get_model_name(self) -> str:
        return self._name


def _fail(library: str, error: Exception) -> Exception:
    if isinstance(error, CallLimitExceeded) or isinstance(error.__cause__, CallLimitExceeded):
        # Not a case error: the cap must stop the whole run, as the answer client's cap does.
        return CallLimitExceeded(f"{library} judge hit its call limit")
    return JudgeError(f"{library} scoring failed: {type(error).__name__}")


def _checked(library: str, score: object) -> float:
    # RAGAS reports a failed parse as NaN and not as an error; a NaN must never become a score.
    if not isinstance(score, int | float) or math.isnan(score):
        raise JudgeError(f"{library} returned no score")
    return float(score)


def ragas_faithfulness(llm: LlmClient, question: str, answer: str, contexts: list[str]) -> float:
    metric = Faithfulness(llm=RagasJudgeLlm(llm))
    sample = SingleTurnSample(user_input=question, response=answer, retrieved_contexts=contexts)
    try:
        score = asyncio.run(metric.single_turn_ascore(sample))
    except Exception as e:
        raise _fail("ragas", e) from e
    return _checked("ragas", score)


def deepeval_faithfulness(llm: LlmClient, question: str, answer: str, contexts: list[str]) -> float:
    model = DeepEvalJudgeModel(llm, name="judge")
    metric = FaithfulnessMetric(model=model, include_reason=False, async_mode=False)
    case = LLMTestCase(input=question, actual_output=answer, retrieval_context=contexts)
    try:
        score = metric.measure(case, _show_indicator=False)
    except Exception as e:
        raise _fail("deepeval", e) from e
    return _checked("deepeval", score)
