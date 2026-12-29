import re
from functools import partial

import httpx
import openai
import pytest
from azure.core.exceptions import (
    ClientAuthenticationError,
    HttpResponseError,
    ResourceNotFoundError,
    ServiceRequestError,
)

import evals.runner as runner
from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError
from core.settings import SearchSettings
from evals.cases import EvalCase
from evals.judge import Verdict
from evals.runner import (
    GridConfig,
    IndexChanged,
    IndexDropFailed,
    IndexNotReady,
    run_grid,
    wait_until_ready,
)
from fakes import FakeIndex, FakeLlm
from rag.models import Citation, ModelAnswer

SEARCH = SearchSettings(
    endpoint="https://s.example.com",
    api_key="k",
    index_name="i",
    mode="hybrid",
    top_k=5,
    vector_candidates=50,
)
QUOTE = "restart the orders pod now"
ANSWERABLE = EvalCase(
    id="a1",
    question="How do I fix orders?",
    type="easy",
    expected_documents=("a.md",),
    reference_answer="Restart the pod.",
    expected_heading="Orders",
    notes="n",
)
UNANSWERABLE = EvalCase(
    id="u1",
    question="What is the CEO's name?",
    type="unanswerable",
    expected_documents=(),
    reference_answer="",
    notes="n",
)


class ScriptedLlm(FakeLlm):
    """Answers with a valid citation to the first retrieved chunk unless told otherwise."""

    def __init__(self, answers=None, verdicts=None, max_calls=1000, fail=None):
        super().__init__(max_calls=max_calls)
        self.answers = list(answers or [])
        self.verdicts = list(verdicts or [])
        self.chat_calls = 0
        # question text -> how many times answering it raises
        self.fail = dict(fail or {})
        self.error: Exception = openai.APIConnectionError(
            request=httpx.Request("POST", "https://x.example.com")
        )

    def chat_structured(self, messages, response_model, prompt_chars=None, deployment=None):
        self._count()
        self.chat_calls += 1
        question = messages[1]["content"].removeprefix("Question: ").split("\n", 1)[0]
        if response_model is ModelAnswer and self.fail.get(question):
            self.fail[question] -= 1
            raise self.error
        if response_model is Verdict:
            item = self.verdicts.pop(0) if self.verdicts else Verdict(reason="ok", correct=True)
        elif self.answers:
            item = self.answers.pop(0)
        else:
            chunk_id = re.search(r"\[(a\.md#[^\]]+)\]", messages[1]["content"]).group(1)
            item = ModelAnswer(
                answerable=True,
                answer="Restart it.",
                citations=[Citation(chunk_id=chunk_id, quote=QUOTE)],
            )
        if isinstance(item, Exception):
            raise item
        return item


class RecordingIndex(FakeIndex):
    def __init__(self):
        super().__init__()
        self.recreations = 0
        self.search_modes = []

    def ensure_index(self, recreate=False):
        super().ensure_index(recreate)
        self.recreations += recreate

    def search(self, text, vector, k, mode):
        self.search_modes.append(mode)
        return super().search(text, vector, k, mode)


@pytest.fixture
def corpus(tmp_path):
    (tmp_path / "a.md").write_text(f"# Orders\n\n{QUOTE.capitalize()}.\n", encoding="utf-8")
    (tmp_path / "b.md").write_text("# Payments\n\nPayments are retried hourly.\n", encoding="utf-8")
    return tmp_path


def config(corpus, sizes=(300, 600), retrieval_only=False):
    return GridConfig(
        corpus_dir=corpus,
        search=SEARCH,
        chunk_sizes=sizes,
        batch_size=10,
        answer_prompt="ANSWER",
        judge_prompt="JUDGE",
        retrieval_only=retrieval_only,
    )


def grid(corpus, cases, llm=None, judge=None, index=None, **kw):
    llm = llm or ScriptedLlm()
    judge = judge or ScriptedLlm()
    index = index or RecordingIndex()
    return list(run_grid(config(corpus, **kw), cases, llm, judge, index)), llm, judge, index


def test_yields_every_size_and_mode(corpus):
    results, _, _, index = grid(corpus, [ANSWERABLE])
    assert [(r.key.max_chars, r.key.mode) for r in results] == [
        (300, "hybrid"),
        (300, "vector"),
        (600, "hybrid"),
        (600, "vector"),
    ]
    assert index.recreations == 2


@pytest.mark.parametrize("retrieval_only", [False, True])
def test_each_setting_searches_with_its_own_mode(corpus, retrieval_only):
    index = RecordingIndex()
    cfg = config(corpus, retrieval_only=retrieval_only)
    seen = []
    for result in run_grid(cfg, [ANSWERABLE], ScriptedLlm(), ScriptedLlm(), index):
        seen.append((result.key.max_chars, result.key.mode, tuple(index.search_modes)))
        index.search_modes.clear()
    assert seen == [
        (300, "hybrid", ("hybrid",)),
        (300, "vector", ("vector",)),
        (600, "hybrid", ("hybrid",)),
        (600, "vector", ("vector",)),
    ]


def test_grid_waits_for_every_chunk_before_searching(corpus, monkeypatch):
    class Lagging(RecordingIndex):
        def __init__(self):
            super().__init__()
            self.lag = 0

        def upsert(self, chunks):
            super().upsert(chunks)
            self.lag = 3

        def list_chunk_ids(self):
            if self.lag:
                self.lag -= 1
                return set(list(self.chunks)[:1])
            return super().list_chunk_ids()

        def search(self, text, vector, k, mode):
            assert self.lag == 0, "searched before every chunk was visible"
            return super().search(text, vector, k, mode)

    monkeypatch.setattr(runner, "wait_until_ready", partial(wait_until_ready, poll_s=0))
    results, *_ = grid(corpus, [ANSWERABLE], index=Lagging())
    assert len(results) == 4


def test_each_size_is_ingested_once(corpus, monkeypatch):
    sizes = []
    real = runner.ingest
    monkeypatch.setattr(
        runner,
        "ingest",
        lambda d, llm, idx, chunking, b: (
            sizes.append(chunking.max_chars),
            real(d, llm, idx, chunking, b),
        )[1],
    )
    grid(corpus, [ANSWERABLE, UNANSWERABLE])
    assert sizes == [300, 600]


def test_overlap_is_ten_percent(corpus, monkeypatch):
    seen = []
    real = runner.ingest
    monkeypatch.setattr(
        runner,
        "ingest",
        lambda d, llm, idx, chunking, b: (seen.append(chunking), real(d, llm, idx, chunking, b))[1],
    )
    grid(corpus, [ANSWERABLE], sizes=(300,))
    assert [(c.max_chars, c.overlap_chars) for c in seen] == [(300, 30)]


def test_wait_times_out():
    now = [0.0]
    sleeps = []

    def sleep(s):
        sleeps.append(s)
        # A broken deadline check would otherwise loop forever.
        assert len(sleeps) < 20, "wait_until_ready ignored its deadline"
        now[0] += s

    with pytest.raises(IndexNotReady):
        wait_until_ready(
            FakeIndex(), {"x"}, timeout_s=10, poll_s=2, sleep=sleep, clock=lambda: now[0]
        )
    assert sum(sleeps) >= 10


def test_wait_returns_when_ids_appear():
    class Filling(FakeIndex):
        polls = 0

        def list_chunk_ids(self):
            self.polls += 1
            return {"x"} if self.polls >= 3 else set()

    index = Filling()
    sleeps = []
    wait_until_ready(index, {"x"}, sleep=sleeps.append, clock=lambda: 0.0)
    assert len(sleeps) == 2


def test_refused_answerable_case_is_incorrect_without_judge_call(corpus):
    refusal = ModelAnswer(answerable=False, answer="Unknown.", citations=[])
    llm = ScriptedLlm(answers=[refusal])
    judge = ScriptedLlm()
    results, *_ = grid(corpus, [ANSWERABLE], llm=llm, judge=judge, sizes=(300,))
    case = results[0].cases[0]
    assert case.correct is False
    assert case.error is None
    assert case.refusal_reason == "model_refused"
    assert case.hit is True
    assert judge.chat_calls == 1  # only the second mode's case is judged


def test_unanswerable_case_is_not_judged(corpus):
    refusal = ModelAnswer(answerable=False, answer="Unknown.", citations=[])
    judge = ScriptedLlm()
    results, *_ = grid(
        corpus, [UNANSWERABLE], llm=ScriptedLlm(answers=[refusal]), judge=judge, sizes=(300,)
    )
    first, second = results[0].cases[0], results[1].cases[0]
    assert (first.refused_ok, first.correct, first.hit) == (True, None, False)
    # The default scripted answer is a confident one, which a refusal-only case must fail.
    assert (second.refused_ok, second.correct) == (False, None)
    assert judge.chat_calls == 0


def test_invalid_model_output_is_an_error_not_a_refusal(corpus):
    bad = ModelOutputError("x")
    llm = ScriptedLlm(answers=[bad, bad, bad, bad])
    results, *_ = grid(corpus, [ANSWERABLE], llm=llm, sizes=(300,))
    case = results[0].cases[0]
    assert case.error == "ModelOutputError"
    assert case.correct is False


def test_unanswerable_case_with_invalid_model_output_is_an_error(corpus):
    bad = ModelOutputError("x")
    llm = ScriptedLlm(answers=[bad, bad, bad, bad])
    results, *_ = grid(corpus, [UNANSWERABLE], llm=llm, sizes=(300,))
    case = results[0].cases[0]
    assert case.error == "ModelOutputError"
    assert case.refused_ok is False


def test_failed_case_is_retried_once_at_the_end(corpus):
    second_case = EvalCase(**{**ANSWERABLE.model_dump(), "id": "a2", "question": "Second?"})
    cases = [ANSWERABLE, second_case]

    llm = ScriptedLlm(fail={ANSWERABLE.question: 1})
    results, *_ = grid(corpus, cases, llm=llm, sizes=(300,))
    assert [c.case.id for c in results[0].cases] == ["a1", "a2"]
    assert all(c.error is None for c in results[0].cases)

    llm = ScriptedLlm(fail={ANSWERABLE.question: 2})
    results, *_ = grid(corpus, cases, llm=llm, sizes=(300,))
    failed = results[0].cases[0]
    assert failed.error == "APIConnectionError"
    assert (failed.hit, failed.heading_hit, failed.correct) == (False, False, False)
    assert results[0].cases[1].error is None
    assert len(results) == 2


def test_judge_error_retries_whole_case(corpus):
    judge = ScriptedLlm(verdicts=[ServiceRequestError("boom"), Verdict(reason="r", correct=True)])
    results, *_ = grid(corpus, [ANSWERABLE], judge=judge, sizes=(300,))
    case = results[0].cases[0]
    assert case.error is None
    assert case.correct is True
    assert case.judge_reason == "r"


def openai_error(cls, status):
    request = httpx.Request("POST", "https://x.example.com")
    return cls("m", response=httpx.Response(status, request=request), body=None)


def search_error(cls, status):
    error = cls("m")
    error.status_code = status
    return error


@pytest.mark.parametrize(
    "error",
    [
        openai_error(openai.AuthenticationError, 401),
        openai_error(openai.PermissionDeniedError, 403),
        openai_error(openai.NotFoundError, 404),
        search_error(ClientAuthenticationError, 401),
        search_error(HttpResponseError, 403),
        search_error(ResourceNotFoundError, 404),
    ],
)
def test_permanent_error_stops_the_grid_at_the_first_case(corpus, error):
    judge = ScriptedLlm(verdicts=[error])
    index = RecordingIndex()
    with pytest.raises(type(error)):
        list(run_grid(config(corpus), [ANSWERABLE, ANSWERABLE], ScriptedLlm(), judge, index))
    assert judge.chat_calls == 1
    assert index.dropped


@pytest.mark.parametrize(
    "error",
    [
        openai_error(openai.RateLimitError, 429),
        openai_error(openai.InternalServerError, 500),
        search_error(HttpResponseError, 503),
    ],
)
def test_temporary_error_is_retried(corpus, error):
    judge = ScriptedLlm(verdicts=[error])
    results, *_ = grid(corpus, [ANSWERABLE], judge=judge, sizes=(300,))
    assert results[0].cases[0].error is None


def test_grid_stops_when_another_run_replaces_the_index(corpus):
    class Replaced(RecordingIndex):
        def search(self, text, vector, k, mode):
            hits = super().search(text, vector, k, mode)
            if mode == "vector":
                self.chunks.pop(next(iter(self.chunks)))
            return hits

    out = []
    with pytest.raises(IndexChanged):
        for r in run_grid(config(corpus), [ANSWERABLE], ScriptedLlm(), ScriptedLlm(), Replaced()):
            out.append(r.key)
    # The setting that was running when the index changed is not reported.
    assert [(k.max_chars, k.mode) for k in out] == [(300, "hybrid")]


def test_call_limit_stops_the_grid(corpus):
    judge = ScriptedLlm(verdicts=[CallLimitExceeded("limit")])
    llm = ScriptedLlm()
    index = RecordingIndex()
    out = []
    with pytest.raises(CallLimitExceeded):
        for r in run_grid(config(corpus, sizes=(300, 600)), [ANSWERABLE], llm, judge, index):
            out.append(r)
    assert out == []
    assert index.dropped

    # An earlier setting is yielded before the limit hits a later one.
    judge = ScriptedLlm(verdicts=[Verdict(reason="ok", correct=True), CallLimitExceeded("limit")])
    index = RecordingIndex()
    out = []
    with pytest.raises(CallLimitExceeded):
        for r in run_grid(config(corpus, sizes=(300,)), [ANSWERABLE], ScriptedLlm(), judge, index):
            out.append(r)
    assert len(out) == 1
    assert index.dropped


def test_index_is_dropped_after_success_and_after_ingest_error(corpus):
    _, _, _, index = grid(corpus, [ANSWERABLE], sizes=(300,))
    assert index.dropped

    index = RecordingIndex()
    broken = ScriptedLlm()
    broken.max_calls = 0
    with pytest.raises(CallLimitExceeded):
        list(run_grid(config(corpus), [ANSWERABLE], broken, ScriptedLlm(), index))
    assert index.dropped


def test_index_is_dropped_when_the_consumer_stops_early(corpus):
    index = RecordingIndex()
    gen = run_grid(config(corpus), [ANSWERABLE], ScriptedLlm(), ScriptedLlm(), index)
    next(gen)
    assert not index.dropped
    gen.close()
    assert index.dropped


class FailingDrop(RecordingIndex):
    def drop_index(self):
        raise ServiceRequestError("https://secret.example.com failed")


def test_drop_failure_keeps_the_original_error_with_a_note(corpus):
    broken = ScriptedLlm()
    broken.max_calls = 0
    with pytest.raises(CallLimitExceeded) as info:
        list(run_grid(config(corpus), [ANSWERABLE], broken, ScriptedLlm(), FailingDrop()))
    assert info.value.__notes__ == ["drop_index failed: ServiceRequestError"]


def test_drop_failure_is_raised_when_nothing_else_failed(corpus):
    with pytest.raises(IndexDropFailed) as info:
        list(run_grid(config(corpus), [ANSWERABLE], ScriptedLlm(), ScriptedLlm(), FailingDrop()))
    assert info.value.__notes__ == ["drop_index failed: ServiceRequestError"]
    assert "example.com" not in str(info.value)


def test_drop_failure_does_not_replace_an_interrupt(corpus):
    judge = ScriptedLlm()
    judge.chat_structured = lambda *_: (_ for _ in ()).throw(KeyboardInterrupt())
    with pytest.raises(KeyboardInterrupt) as info:
        list(run_grid(config(corpus), [ANSWERABLE], ScriptedLlm(), judge, FailingDrop()))
    assert info.value.__notes__ == ["drop_index failed: ServiceRequestError"]


def test_drop_failure_on_early_close_is_raised(corpus):
    gen = run_grid(config(corpus), [ANSWERABLE], ScriptedLlm(), ScriptedLlm(), FailingDrop())
    next(gen)
    with pytest.raises(IndexDropFailed):
        gen.close()


def test_retrieval_only_makes_no_chat_or_judge_calls(corpus):
    llm, judge = ScriptedLlm(), ScriptedLlm()
    results, *_ = grid(
        corpus, [ANSWERABLE, UNANSWERABLE], llm=llm, judge=judge, sizes=(300,), retrieval_only=True
    )
    assert llm.chat_calls == 0
    assert judge.calls == 0
    for setting in results:
        assert [c.case.id for c in setting.cases] == ["a1"]
        case = setting.cases[0]
        assert (case.correct, case.refused_ok) == (None, None)
        assert case.hit is True
        assert case.heading_hit is True


def test_retrieved_chunk_ids_are_kept_in_rank_order_in_both_modes(corpus):
    expected = tuple(
        c.chunk_id for c in runner._chunks(config(corpus, sizes=(300,)), runner.grid_chunking(300))
    )[:5]
    for retrieval_only in (False, True):
        results, *_ = grid(corpus, [ANSWERABLE], sizes=(300,), retrieval_only=retrieval_only)
        assert results[0].cases[0].retrieved_chunk_ids == expected


def test_errored_case_has_no_retrieved_chunk_ids(corpus):
    bad = ModelOutputError("x")
    llm = ScriptedLlm(answers=[bad, bad, bad, bad])
    results, *_ = grid(corpus, [ANSWERABLE], llm=llm, sizes=(300,))
    assert results[0].cases[0].retrieved_chunk_ids == ()


def test_the_note_names_the_switches_that_are_on_and_is_none_when_all_are_off():
    from core.settings import GuardrailSettings

    assert runner.unguarded_note(GuardrailSettings()) is None
    note = runner.unguarded_note(GuardrailSettings(runbooks=True, rules=True))
    assert note == "guard switches are on (runbooks, rules), and this run does not use the guards"
