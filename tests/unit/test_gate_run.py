import httpx
import openai
import pytest
from azure.core.exceptions import ServiceRequestError

from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError
from evals.cases import EvalCase
from evals.gate import Answered, RunStopped, run_cases
from evals.gate_judges import JudgeError
from evals.judge import Verdict
from rag.models import CheckedAnswer, Citation

pytestmark = pytest.mark.usefixtures("waits")


def case(case_id: str = "q1", kind: str = "easy") -> EvalCase:
    answerable = kind != "unanswerable"
    return EvalCase(
        id=case_id,
        question="why 503?",
        type=kind,  # type: ignore[arg-type]
        expected_documents=("runbooks/a.md",) if answerable else (),
        reference_answer="payments" if answerable else "",
        notes="n",
    )


def answered(chunk_ids: tuple[str, ...] = ("runbooks/a.md#0",)) -> Answered:
    checked = CheckedAnswer(
        answerable=True,
        answer="Payments failed.",
        citations=[Citation(chunk_id=chunk_ids[0], quote="q")],
        refusal_reason=None,
    )
    return Answered(checked, list(chunk_ids), ["context text"])


def refused(reason: str = "model_refused") -> Answered:
    checked = CheckedAnswer(answerable=False, answer="", citations=[], refusal_reason=reason)  # type: ignore[arg-type]
    return Answered(checked, ["runbooks/a.md#0"], ["context text"])


class Calls:
    def __init__(self) -> None:
        self.correctness = self.ragas = self.deepeval = 0

    def run(self, cases, answer_fn, ragas=None, deepeval=None, correct=True):
        def correctness_fn(c, text):
            self.correctness += 1
            return Verdict(reason="r", correct=correct)

        def ragas_fn(q, a, ctx):
            self.ragas += 1
            return ragas if ragas is not None else 0.9

        def deepeval_fn(q, a, ctx):
            self.deepeval += 1
            return deepeval if deepeval is not None else 0.8

        return run_cases(cases, answer_fn, correctness_fn, ragas_fn, deepeval_fn)


def test_an_answered_case_is_scored_by_all_three_judges():
    calls = Calls()
    outcomes, errors = calls.run([case()], lambda c: answered())
    [o] = outcomes
    assert (o.answered, o.hit, o.correct) == (True, True, True)
    assert (o.ragas_faithfulness, o.deepeval_faithfulness) == (0.9, 0.8)
    assert errors == []


def test_a_wrong_document_is_a_miss():
    outcomes, _ = Calls().run([case()], lambda c: answered(("runbooks/other.md#0",)))
    assert outcomes[0].hit is False


def test_a_refused_answerable_case_calls_no_judge():
    calls = Calls()
    outcomes, _ = calls.run([case()], lambda c: refused())
    assert outcomes[0].answered is False and outcomes[0].correct is False
    assert (calls.correctness, calls.ragas, calls.deepeval) == (0, 0, 0)


def test_a_correctly_refused_unanswerable_case_is_refused_ok():
    calls = Calls()
    outcomes, _ = calls.run([case("u1", "unanswerable")], lambda c: refused())
    assert (outcomes[0].refused_ok, outcomes[0].hit) == (True, False)
    assert (calls.correctness, calls.ragas, calls.deepeval) == (0, 0, 0)


def test_an_answered_unanswerable_case_is_not_refused_ok_and_not_scored():
    calls = Calls()
    outcomes, _ = calls.run([case("u1", "unanswerable")], lambda c: answered())
    assert outcomes[0].refused_ok is False
    assert (calls.correctness, calls.ragas, calls.deepeval) == (0, 0, 0)


def test_a_judge_error_is_recorded_and_the_next_case_still_runs():
    def ragas(q, a, ctx):
        raise JudgeError("ragas returned no score")

    outcomes, errors = run_cases(
        [case("a"), case("b")],
        lambda c: answered(),
        lambda c, t: Verdict(reason="r", correct=True),
        ragas,
        lambda q, a, ctx: 0.8,
    )
    assert [e.case_id for e in errors] == ["a", "b"]
    assert "no score" in errors[0].message
    assert outcomes == []


def test_a_model_error_is_recorded_not_raised():
    def boom(c):
        raise ModelOutputError("bad")

    outcomes, errors = Calls().run([case()], boom)
    assert outcomes == [] and errors[0].case_id == "q1"


def test_invalid_model_output_is_an_error_not_a_refusal():
    _, errors = Calls().run([case()], lambda c: refused("invalid_model_output"))
    assert errors and "invalid_model_output" in errors[0].message


def test_the_call_limit_stops_the_run_and_keeps_what_was_scored():
    def second_case_hits_the_limit(c):
        if c.id == "b":
            raise CallLimitExceeded("call limit of 1 reached")
        return answered()

    with pytest.raises(RunStopped) as stopped:
        Calls().run([case("a"), case("b"), case("c")], second_case_hits_the_limit)
    assert [o.case_id for o in stopped.value.outcomes] == ["a"]
    assert "call limit" in str(stopped.value)


# --- execute: wiring, exit codes and the run record ---------------------------------------

import json  # noqa: E402
from datetime import UTC, datetime  # noqa: E402
from pathlib import Path  # noqa: E402

from core.index import IndexStats, RerankError  # noqa: E402
from core.settings import GuardrailSettings, ModelPrice, load_settings  # noqa: E402
from core.shield import ShieldError  # noqa: E402
from core.usage import Usage  # noqa: E402
from evals.gate import execute  # noqa: E402
from fakes import FakeIndex, FakeLlm, FakeShield, answer_reply  # noqa: E402
from rag.models import ModelAnswer  # noqa: E402

NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC)


class _Index(FakeIndex):
    def __init__(self, count: int = 5) -> None:
        super().__init__()
        self.count = count

    def search(self, text, vector, k, mode):
        from core.models import SearchHit

        return [SearchHit("runbooks/a.md#0", "runbooks/a.md", "H", "chunk body", 1.0, "ctx")]

    def stats(self) -> IndexStats:
        return IndexStats(self.count, 0, 0)


def _settings(full_env, tmp_path, ids=("q01", "q09")):
    s = load_settings(Path("config/settings.toml"), full_env)
    gate = s.gate.model_copy(update={"smoke_case_ids": ids})
    smoke = gate.smoke.model_copy(
        update={
            "hit_rate": 0.0,
            "answered_share": 0.5,
            "ragas_faithfulness": 0.5,
            "deepeval_faithfulness": 0.5,
            "correct_refusal_rate": 0.5,
            "min_answered": 1,
        }
    )
    return s.model_copy(update={"gate": gate.model_copy(update={"smoke": smoke})})


def _good():
    return ModelAnswer(
        answerable=True,
        answer="Payments failed.",
        citations=[{"chunk_id": "runbooks/a.md#0", "quote": "chunk body"}],  # type: ignore[list-item]
    )


def _llm_that_answers():
    good = _good()
    refusal = ModelAnswer(answerable=False, answer="", citations=[])
    return FakeLlm(50, chat=[good, refusal])


def _run(full_env, tmp_path, *, index=None, llm=None, ragas=0.9, deepeval=0.9):
    return execute(
        _settings(full_env, tmp_path),
        full=False,
        prompt_text="PROMPT",
        prompt_source="rag/prompts/answer.md",
        index=index or _Index(),
        answer_llm=llm or _llm_that_answers(),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: ragas,
        deepeval=lambda q, a, ctx: deepeval,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
    )


def test_a_passing_run_exits_0_and_writes_a_record(full_env, tmp_path):
    assert _run(full_env, tmp_path) == 0
    [path] = list(tmp_path.glob("gate-*.json"))
    assert path.name == "gate-20261229T100000Z.json"
    record = json.loads(path.read_text())
    assert record["set"] == "smoke" and record["prompt_text"] == "PROMPT"
    assert record["exit_code"] == 0 and record["errors"] == []
    assert record["scores"]["ragas_faithfulness"] == 0.9
    assert {"chat_deployment", "judge_deployment", "corpus_version"} <= record.keys()


def test_the_record_holds_no_endpoint_or_key(full_env, tmp_path):
    _run(full_env, tmp_path)
    text = next(tmp_path.glob("gate-*.json")).read_text()
    for secret in ("oai.example.com", "search.example.com", "test-key"):
        assert secret not in text


def test_a_score_below_its_threshold_exits_1_and_names_the_metric(full_env, tmp_path, capsys):
    settings = _settings(full_env, tmp_path)
    smoke = settings.gate.smoke.model_copy(update={"ragas_faithfulness": 0.95})
    gate = settings.gate.model_copy(update={"smoke": smoke})
    code = execute(
        settings.model_copy(update={"gate": gate}),
        full=False,
        prompt_text="P",
        prompt_source="x",
        index=_Index(),
        answer_llm=_llm_that_answers(),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.5,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
    )
    assert code == 1
    assert "ragas_faithfulness" in capsys.readouterr().out


def test_a_case_error_exits_2_and_prints_no_fail_lines(full_env, tmp_path, capsys):
    llm = FakeLlm(50, chat=[ModelOutputError("bad")] * 4)
    assert _run(full_env, tmp_path, llm=llm) == 2
    out = capsys.readouterr().out
    assert "incomplete run" in out and "FAIL" not in out
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert record["exit_code"] == 2 and record["errors"]


_REQUEST = httpx.Request("POST", "https://oai.example.com/openai")


@pytest.mark.parametrize(
    "error",
    [
        openai.APIConnectionError(message="no route to oai.example.com", request=_REQUEST),
        openai.RateLimitError(
            "quota of oai.example.com", response=httpx.Response(429, request=_REQUEST), body=None
        ),
        ServiceRequestError("cannot resolve search.example.com"),
    ],
    ids=lambda e: type(e).__name__,
)
def test_a_provider_error_is_recorded_and_printed_by_type_only(full_env, tmp_path, capsys, error):
    assert _run(full_env, tmp_path, llm=FakeLlm(50, chat=[error, error])) == 2
    text = next(tmp_path.glob("gate-*.json")).read_text()
    assert [e["message"] for e in json.loads(text)["errors"]] == [type(error).__name__] * 2
    captured = capsys.readouterr()
    assert f"error in q01: {type(error).__name__}\n" in captured.out
    assert "example.com" not in text + captured.out + captured.err


def test_our_own_error_texts_stay_in_the_record(full_env, tmp_path):
    llm = FakeLlm(50, chat=[ModelOutputError("bad")] * 4)
    assert _run(full_env, tmp_path, llm=llm) == 2
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert record["errors"][0]["message"] == "ModelOutputError: invalid_model_output"


def test_the_call_limit_exits_2_and_the_record_says_where_it_stopped(full_env, tmp_path):
    assert _run(full_env, tmp_path, llm=FakeLlm(1)) == 2
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert "call limit" in record["stopped"]


def test_a_judge_call_limit_stops_the_run_with_the_earlier_cases_kept(full_env, tmp_path):
    calls = iter([0.9])

    def ragas(q, a, ctx):
        try:
            return next(calls)
        except StopIteration:
            raise CallLimitExceeded("call limit of 1 reached") from None

    code = execute(
        _settings(full_env, tmp_path, ids=("q01", "q03")),
        full=False,
        prompt_text="P",
        prompt_source="x",
        index=_Index(),
        answer_llm=FakeLlm(50, chat=[_good(), _good()]),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=ragas,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
    )
    record = json.loads(next(tmp_path.glob("gate-*.json")).read_text())
    assert code == 2 and "call limit" in record["stopped"]
    assert [o["case_id"] for o in record["outcomes"]] == ["q01"]


def test_an_empty_live_index_exits_2_before_any_model_call(full_env, tmp_path):
    llm = _llm_that_answers()
    assert _run(full_env, tmp_path, index=_Index(count=0), llm=llm) == 2
    assert llm.calls == 0


def test_the_gate_never_writes_to_the_index(full_env, tmp_path):
    index = _Index()
    _run(full_env, tmp_path, index=index)
    assert not index.recreated and not index.dropped and not index.chunks


def test_main_exits_2_when_the_prompt_file_is_missing(tmp_path, capsys):
    from evals.gate import main

    assert main(["--prompt-file", str(tmp_path / "missing.md")]) == 2
    assert "prompt file" in capsys.readouterr().out


def test_main_exits_2_when_the_prompt_file_is_empty(tmp_path, capsys):
    from evals.gate import main

    empty = tmp_path / "empty.md"
    empty.write_text("  \n")
    assert main(["--prompt-file", str(empty)]) == 2


# --- --langfuse: the run as an experiment -------------------------------------------------

from types import SimpleNamespace  # noqa: E402

from core import tracing  # noqa: E402
from core.tracing import INPUT_MESSAGES, OUTPUT_MESSAGES  # noqa: E402
from evals.langfuse_api import LangfuseApi  # noqa: E402

LANGFUSE_ENV = {
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://cloud.example.com/api/public/otel/v1/traces",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS": "authorization=Basic c2VjcmV0LWtleQ==",
}


class Langfuse:
    """Answers the access check with `check` and every later request with `after`."""

    def __init__(self, check=200, after=202):
        self.check, self.after, self.requests = check, after, []

    def __call__(self, request):
        self.requests.append(request)
        status = self.check if len(self.requests) == 1 else self.after
        if isinstance(status, Exception):
            raise status
        return httpx.Response(status, json={})

    def api(self):
        return LangfuseApi.from_env(LANGFUSE_ENV, httpx.MockTransport(self))

    def score_names(self):
        return [
            s["name"]
            for r in self.requests
            if r.url.path.endswith("/scores")
            for s in json.loads(r.content)
        ]


def _run_with(full_env, tmp_path, langfuse=None, **kwargs):
    settings = _settings(full_env, tmp_path)
    if "known_failures" in kwargs:
        known = kwargs.pop("known_failures")
        listed = settings.red_team.model_copy(update={"known_failures": known})
        settings = settings.model_copy(update={"red_team": listed})
    return execute(
        settings,
        full=False,
        prompt_text="PROMPT",
        prompt_source="rag/prompts/answer.md",
        index=kwargs.pop("index", _Index()),
        answer_llm=kwargs.pop("llm", _llm_that_answers()),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=kwargs.pop("ragas", lambda q, a, ctx: 0.9),
        deepeval=kwargs.pop("deepeval", lambda q, a, ctx: 0.9),
        out_dir=tmp_path,
        now=NOW,
        red_team=kwargs.pop("red_team", _passing),
        langfuse=langfuse,
        version="v1",
        **kwargs,
    )


def _assert_no_leak(captured):
    for text in (captured.out, captured.err):
        assert "cloud.example.com" not in text and "c2VjcmV0" not in text


def _record(tmp_path):
    return json.loads(next(tmp_path.glob("gate-*.json")).read_text())


def test_without_an_experiment_its_record_fields_are_null(full_env, tmp_path):
    assert _run_with(full_env, tmp_path) == 0
    record = _record(tmp_path)
    assert record["experiment"] is None
    assert record["trace_ids"] is None
    assert record["experiment_complete"] is None


def test_each_case_is_one_chat_request_root_and_the_record_maps_case_to_trace(
    full_env, tmp_path, spans, capsys
):
    server = Langfuse()
    assert _run_with(full_env, tmp_path, server.api()) == 0
    roots = [s for s in spans.get_finished_spans() if s.parent is None]
    assert [r.name for r in roots] == ["chat_request", "chat_request"]
    assert all(r.attributes[INPUT_MESSAGES] and r.attributes[OUTPUT_MESSAGES] for r in roots)
    from evals.cases import load_cases

    assert load_cases()[0].question in roots[0].attributes[INPUT_MESSAGES]
    assert "Payments failed." in roots[0].attributes[OUTPUT_MESSAGES]
    record = _record(tmp_path)
    assert record["trace_ids"] == {
        "q01": format(roots[0].context.trace_id, "032x"),
        "q09": format(roots[1].context.trace_id, "032x"),
    }
    assert record["experiment"] == "gate-smoke-v1-20261229T100000Z"
    assert record["experiment_complete"] is True
    assert record["experiment"] in capsys.readouterr().out
    assert "hit" in server.score_names() and "refused_ok" in server.score_names()


def _sdk(calls):
    def reply(content):
        message = SimpleNamespace(content=content)
        return SimpleNamespace(choices=[SimpleNamespace(finish_reason="stop", message=message)])

    def create(messages, model, temperature):
        calls.append("create")
        prompt = messages[0]["content"]
        if "StatementFaithfulnessAnswer" in prompt:
            verdict = {"statement": "Payments failed.", "reason": "r", "verdict": 1}
            return reply(json.dumps({"statements": [verdict]}))
        return reply(json.dumps({"statements": ["Payments failed."]}))

    def parse(messages, model, response_format, temperature):
        calls.append("parse")
        name = response_format.__name__
        data = {
            "Truths": {"truths": ["Orders returns 503 when payments fails."]},
            "Claims": {"claims": ["Payments failed."]},
            "Verdicts": {"verdicts": [{"verdict": "yes"}]},
        }[name]
        parsed = response_format.model_validate(data)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason="stop", message=SimpleNamespace(parsed=parsed))]
        )

    return SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create, parse=parse))
    )


def test_the_real_judges_run_and_add_no_spans(full_env, tmp_path, spans):
    from adapters.azure.llm_client import LlmClient
    from evals.gate_judges import deepeval_faithfulness, ragas_faithfulness

    ragas_calls, deepeval_calls = [], []
    ragas_llm = LlmClient(_sdk(ragas_calls), "judge", "emb", 3, max_calls=20)
    deepeval_llm = LlmClient(_sdk(deepeval_calls), "judge", "emb", 3, max_calls=20)
    code = _run_with(
        full_env,
        tmp_path,
        Langfuse().api(),
        ragas=lambda q, a, ctx: ragas_faithfulness(ragas_llm, q, a, ctx),
        deepeval=lambda q, a, ctx: deepeval_faithfulness(deepeval_llm, q, a, ctx),
    )
    assert code == 0
    assert ragas_calls and deepeval_calls and ragas_llm.calls and deepeval_llm.calls
    assert _record(tmp_path)["scores"]["ragas_faithfulness"] == 1.0
    finished = spans.get_finished_spans()
    assert [s.name for s in finished if s.parent is None] == ["chat_request"] * 2
    # What the answer itself traces stays; a judge call would show as a "chat judge" span.
    assert {s.name for s in finished} <= {"chat_request", "check_citations"}


def test_a_judge_error_sends_its_type_and_not_its_message(full_env, tmp_path, spans):
    server = Langfuse()

    def ragas(q, a, ctx):
        raise JudgeError("secret detail")

    assert _run_with(full_env, tmp_path, server.api(), ragas=ragas) == 2
    body = next(
        s for r in server.requests if r.url.path.endswith("/scores") for s in json.loads(r.content)
    )
    assert (body["name"], body["value"], body["dataType"]) == ("case_error", "JudgeError", "TEXT")
    assert "secret detail" not in b"".join(r.content for r in server.requests).decode()


def test_the_case_that_hits_the_call_limit_sends_call_limit_exceeded(full_env, tmp_path, spans):
    server = Langfuse()
    assert _run_with(full_env, tmp_path, server.api(), llm=FakeLlm(1)) == 2
    values = [
        s["value"]
        for r in server.requests
        if r.url.path.endswith("/scores")
        for s in json.loads(r.content)
    ]
    assert values == ["CallLimitExceeded"]
    assert _record(tmp_path)["experiment_complete"] is False


def test_a_rejected_access_check_exits_2_before_any_model_call(full_env, tmp_path, capsys):
    llm = _llm_that_answers()
    assert _run_with(full_env, tmp_path, Langfuse(check=401).api(), llm=llm) == 2
    captured = capsys.readouterr()
    assert captured.out.startswith("gate not run: ") and "401" in captured.out
    _assert_no_leak(captured)
    assert llm.calls == 0 and not list(tmp_path.glob("gate-*.json"))


@pytest.mark.parametrize(
    "after",
    [httpx.ConnectError("down at cloud.example.com"), 401, 429, 500],
    ids=["down", "401", "429", "500"],
)
def test_langfuse_failing_after_the_access_check_changes_no_score_and_no_exit_code(
    full_env, tmp_path, spans, capsys, after
):
    plain_dir = tmp_path / "plain"
    assert _run_with(full_env, plain_dir) == 0
    code = _run_with(full_env, tmp_path, Langfuse(after=after).api())
    assert code == 0
    assert _record(tmp_path)["scores"] == _record(plain_dir)["scores"]
    assert _record(tmp_path)["experiment_complete"] is False
    captured = capsys.readouterr()
    assert "experiment is incomplete" in captured.out
    assert "warning: langfuse: " in captured.err
    _assert_no_leak(captured)


def test_the_first_record_is_on_disk_as_incomplete_if_finish_is_interrupted(
    full_env, tmp_path, spans, monkeypatch
):
    from evals.experiment import Experiment

    def interrupted(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Experiment, "finish", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run_with(full_env, tmp_path, Langfuse().api())
    assert _record(tmp_path)["experiment_complete"] is False


def test_an_interrupted_second_write_keeps_the_first_record_whole(
    full_env, tmp_path, spans, monkeypatch
):
    import os

    real, calls = os.replace, []

    def second_is_interrupted(source, target):
        calls.append(target)
        if len(calls) == 2:
            raise KeyboardInterrupt
        real(source, target)

    monkeypatch.setattr(os, "replace", second_is_interrupted)
    with pytest.raises(KeyboardInterrupt):
        _run_with(full_env, tmp_path, Langfuse().api())
    assert len(calls) == 2
    assert _record(tmp_path)["experiment_complete"] is False
    assert len(list(tmp_path.iterdir())) == 1


class GateMain:
    """Runs `main` with the clients and `execute` replaced. `events` has the order of the calls."""

    def __init__(self, monkeypatch, settings, outcome=0):
        import adapters.azure.llm_client as llm_client
        import adapters.azure.vector_index as vector_index
        from evals import experiment, gate

        self.events, self.passed, self.api = [], {}, self

        def execute(settings, **kwargs):
            self.events.append("execute")
            self.passed = kwargs
            if isinstance(outcome, BaseException):
                raise outcome
            return outcome

        def flush(timeout_s):
            self.events.append("flush")
            return True

        monkeypatch.setattr(gate, "execute", execute)
        monkeypatch.setattr(gate, "load_settings", lambda: settings)
        monkeypatch.setattr(llm_client, "build_sdk_client", lambda *args: object())
        monkeypatch.setattr(vector_index, "AzureVectorIndex", lambda *args: object())
        monkeypatch.setattr(experiment, "flush_tracing", flush)
        monkeypatch.setattr(gate, "start", self.start)

    def start(self, service_name, env):
        self.events.append("start")
        return self.api, {**env, "SERVICE_VERSION": "v-test"}

    def close(self):
        self.events.append("close")


def test_main_without_the_flag_never_starts_langfuse_or_tracing(
    full_env, tmp_path, monkeypatch, fresh_tracing
):
    from evals import gate

    def never(*args, **kwargs):
        raise AssertionError("Langfuse must not be started")

    # The variables are set, as in a real .env. Only the flag may turn tracing on.
    for name, value in LANGFUSE_ENV.items():
        monkeypatch.setenv(name, value)
    run = GateMain(monkeypatch, _settings(full_env, tmp_path), outcome=1)
    monkeypatch.setattr(gate, "start", never)
    assert gate.main([]) == 1
    assert run.events == ["execute"]
    assert run.passed["langfuse"] is None and run.passed["version"] == "unknown"
    assert not tracing.tracing_enabled()


# 2 is what `execute` returns early, for an empty index or a failed access check.
@pytest.mark.parametrize("code", [0, 1, 2])
def test_main_with_the_flag_passes_langfuse_on_and_ends_it(full_env, tmp_path, monkeypatch, code):
    from evals import gate

    run = GateMain(monkeypatch, _settings(full_env, tmp_path), outcome=code)
    assert gate.main(["--langfuse"]) == code
    assert run.events == ["start", "execute", "close", "flush"]
    assert run.passed["langfuse"] is run.api
    assert run.passed["version"] == "v-test"


@pytest.mark.parametrize("error", [RuntimeError("boom"), KeyboardInterrupt()])
def test_main_ends_langfuse_when_the_run_raises(full_env, tmp_path, monkeypatch, error):
    from evals import gate

    run = GateMain(monkeypatch, _settings(full_env, tmp_path), outcome=error)
    with pytest.raises(type(error)):
        gate.main(["--langfuse"])
    assert run.events == ["start", "execute", "close", "flush"]


def test_main_with_a_client_that_fails_to_close_warns_and_keeps_the_exit_code(
    full_env, tmp_path, monkeypatch, capsys
):
    from evals import gate

    def broken():
        raise RuntimeError("https://cloud.example.com")

    run = GateMain(monkeypatch, _settings(full_env, tmp_path), outcome=1)
    run.close = broken
    assert gate.main(["--langfuse"]) == 1
    err = capsys.readouterr().err
    assert "RuntimeError" in err and "cloud.example.com" not in err
    assert run.events == ["start", "execute", "flush"]


def test_main_without_the_endpoint_exits_2_and_builds_no_client(monkeypatch, capsys):
    import adapters.azure.llm_client as llm_client
    from evals.gate import main

    def never(*args, **kwargs):
        raise AssertionError("the SDK client must not be built")

    monkeypatch.setattr(llm_client, "build_sdk_client", never)
    assert main(["--langfuse"]) == 2
    out = capsys.readouterr().out
    assert out.startswith("gate not run: ") and "Traceback" not in out


def _feedback_run(full_env, tmp_path, monkeypatch, cases=None, **kwargs):
    import evals.gate

    cases = [case("fb1"), case("fb2")] if cases is None else cases
    monkeypatch.setattr(evals.gate, "load_feedback_cases", lambda: cases)
    return execute(
        _settings(full_env, tmp_path),
        full=False,
        feedback=True,
        prompt_text="PROMPT",
        prompt_source="rag/prompts/answer.md",
        index=_Index(),
        answer_llm=kwargs.pop("llm", _llm_that_answers()),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.0,
        deepeval=lambda q, a, ctx: 0.0,
        out_dir=tmp_path,
        now=NOW,
        red_team=kwargs.pop("red_team", None),
        **kwargs,
    )


def test_feedback_scores_only_those_cases_and_exits_0_whatever_the_scores(
    full_env, tmp_path, monkeypatch, capsys
):
    assert _feedback_run(full_env, tmp_path, monkeypatch) == 0
    out = capsys.readouterr().out
    assert "reported, not gated" in out and "FAIL" not in out and "threshold" not in out
    [path] = list(tmp_path.glob("gate-*.json"))
    assert path.name == "gate-20261229T100000Z-feedback.json"
    record = json.loads(path.read_text())
    assert record["feedback"] is True and record["set"] == "feedback"
    assert record["config"]["case_ids"] == ["fb1", "fb2"]
    assert record["failures"] == [] and record["exit_code"] == 0
    assert [o["case_id"] for o in record["outcomes"]] == ["fb1", "fb2"]


def test_a_run_without_the_flag_has_no_feedback_key_and_its_usual_name(full_env, tmp_path):
    assert _run(full_env, tmp_path) == 0
    [path] = list(tmp_path.glob("gate-*.json"))
    assert path.name == "gate-20261229T100000Z.json"
    assert "feedback" not in json.loads(path.read_text())


def test_feedback_that_did_not_finish_exits_2(full_env, tmp_path, monkeypatch):
    llm = FakeLlm(50, chat=[ModelOutputError("bad")] * 4)
    assert _feedback_run(full_env, tmp_path, monkeypatch, llm=llm) == 2


def test_feedback_without_cases_exits_2_before_any_model_call(
    full_env, tmp_path, monkeypatch, capsys
):
    llm = _llm_that_answers()
    assert _feedback_run(full_env, tmp_path, monkeypatch, cases=[], llm=llm) == 2
    assert llm.calls == 0 and "no feedback cases" in capsys.readouterr().out


def test_a_broken_feedback_file_exits_2_with_a_message_and_no_model_call(
    full_env, tmp_path, monkeypatch, capsys
):
    import evals.gate

    def broken():
        raise ValueError("feedback_cases.jsonl line 2: not valid JSON")

    monkeypatch.setattr(evals.gate, "load_feedback_cases", broken)
    llm = _llm_that_answers()
    code = execute(
        _settings(full_env, tmp_path),
        full=False,
        feedback=True,
        prompt_text="P",
        prompt_source="x",
        index=_Index(),
        answer_llm=llm,
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.0,
        deepeval=lambda q, a, ctx: 0.0,
        out_dir=tmp_path,
        now=NOW,
        red_team=None,
    )
    assert code == 2 and llm.calls == 0
    assert "line 2" in capsys.readouterr().out


def test_feedback_experiment_set_is_named_feedback(full_env, tmp_path, monkeypatch, spans):
    assert (
        _feedback_run(full_env, tmp_path, monkeypatch, langfuse=Langfuse().api(), version="v1") == 0
    )
    assert _record(tmp_path)["experiment"].startswith("gate-feedback-v1-")


def test_feedback_with_full_is_a_usage_error():
    from evals.gate import main

    with pytest.raises(SystemExit) as e:
        main(["--feedback", "--full"])
    assert e.value.code == 2


def test_a_stopped_feedback_experiment_is_incomplete(full_env, tmp_path, monkeypatch, spans):
    code = _feedback_run(
        full_env, tmp_path, monkeypatch, llm=FakeLlm(1), langfuse=Langfuse().api(), version="v1"
    )
    record = _record(tmp_path)
    assert code == 2 and record["stopped"] and record["experiment_complete"] is False


def test_feedback_works_with_a_prompt_file(full_env, tmp_path, monkeypatch):
    import evals.gate as gate

    cases = [case("fb1")]
    monkeypatch.setattr(gate, "load_feedback_cases", lambda: cases)
    seen = {}

    def fake_run(args, prompt_text, prompt_source, langfuse, version):
        seen.update(feedback=args.feedback, prompt=prompt_text, source=prompt_source)
        return 0

    monkeypatch.setattr(gate, "_run", fake_run)
    prompt = tmp_path / "p.md"
    prompt.write_text("MY PROMPT")
    assert gate.main(["--feedback", "--prompt-file", str(prompt)]) == 0
    assert seen == {"feedback": True, "prompt": "MY PROMPT", "source": "p.md"}


def test_an_ordinary_run_is_unchanged_while_feedback_files_have_cases(
    full_env, tmp_path, monkeypatch
):
    import evals.gate as gate

    def never():
        raise AssertionError("the feedback file was read")

    monkeypatch.setattr(gate, "load_feedback_cases", never)
    assert _run(full_env, tmp_path) == 0
    assert "feedback" not in _record(tmp_path)


def test_a_broken_file_on_disk_exits_2_with_a_message_and_no_model_call(
    full_env, tmp_path, monkeypatch, capsys
):
    import evals.cases as cases_module
    import evals.gate as gate

    bad = tmp_path / "feedback_cases.jsonl"
    bad.write_text("{broken SENTINEL\n")
    monkeypatch.setattr(gate, "load_feedback_cases", lambda: cases_module.load_feedback_cases(bad))
    llm = _llm_that_answers()
    code = execute(
        _settings(full_env, tmp_path),
        full=False,
        feedback=True,
        prompt_text="P",
        prompt_source="x",
        index=_Index(),
        answer_llm=llm,
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.0,
        deepeval=lambda q, a, ctx: 0.0,
        out_dir=tmp_path,
        now=NOW,
        red_team=None,
    )
    out = capsys.readouterr().out
    assert code == 2 and llm.calls == 0 and "line 1" in out and "SENTINEL" not in out


# --- cost and latency ----------------------------------------------------------------------


def _record(tmp_path):
    return json.loads(next(tmp_path.glob("gate-*.json")).read_text())


def test_the_record_holds_cost_latency_and_calls_per_case(full_env, tmp_path):
    _run(full_env, tmp_path)
    record = _record(tmp_path)
    assert set(record["costs"]) == {o["case_id"] for o in record["outcomes"]}
    entry = next(iter(record["costs"].values()))
    # One embedding and one answer. The fake deployment has no price, so there is no cost.
    assert entry["model_calls"] == 2 and entry["latency_s"] >= 0
    assert entry["usage"]["fake"]["input_tokens"] == 200
    assert entry["cost"] is None
    assert record["prices_read_on"]


def test_priced_answers_and_judges_are_totalled_apart(full_env, tmp_path, capsys):
    settings = _settings(full_env, tmp_path)
    rate = ModelPrice(input=1.0, output=10.0)
    pricing = settings.pricing.model_copy(update={"models": {"fake": rate, "judge": rate}})
    execute(
        settings.model_copy(update={"pricing": pricing}),
        full=False,
        prompt_text="PROMPT",
        prompt_source="p",
        index=_Index(),
        answer_llm=_llm_that_answers(),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.9,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
        judge_usage=lambda: {"judge": Usage(1, 1_000_000, 0, 0)},
    )
    totals = _record(tmp_path)["totals"]
    cases = _record(tmp_path)["costs"].values()
    assert totals["judges"]["cost"]["billed_usd"] == pytest.approx(1.0)
    assert totals["answers"]["cost"]["billed_usd"] == pytest.approx(
        sum(c["cost"]["billed_usd"] for c in cases)
    )
    assert "cost of the answers: $" in capsys.readouterr().out


def test_a_ranker_fallback_is_a_case_error_and_not_a_score(full_env, tmp_path):
    settings = _settings(full_env, tmp_path)
    chat = settings.chat_search.model_copy(update={"rerank": True})
    index = _Index()
    index.rerank_error = RerankError("HttpResponseError")
    code = execute(
        settings.model_copy(update={"chat_search": chat}),
        full=False,
        prompt_text="PROMPT",
        prompt_source="p",
        index=index,
        answer_llm=_llm_that_answers(),
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.9,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
    )
    record = _record(tmp_path)
    assert code == 2 and record["outcomes"] == []
    assert "reranking failed" in record["errors"][0]["message"]


def test_the_record_says_which_model_answered_and_why(full_env, tmp_path):
    settings = _settings(full_env, tmp_path)
    routing = settings.routing.model_copy(update={"enabled": True, "cheap_deployment": "cheap"})
    refusal = ModelAnswer(answerable=False, answer="", citations=[])
    llm = FakeLlm(50, chat=[_good(), refusal, refusal])
    execute(
        settings.model_copy(update={"routing": routing}),
        full=False,
        prompt_text="PROMPT",
        prompt_source="p",
        index=_Index(),
        answer_llm=llm,
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: 0.9,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
    )
    record = _record(tmp_path)
    assert record["config"]["cheap_deployment"] == "cheap"
    assert {(c["answered_by"], c["escalated_because"]) for c in record["costs"].values()} == {
        ("cheap", None),
        ("strong", "model_refused"),
    }


# --- guards: the switches of the settings -------------------------------------------------


class _TwoChunks(_Index):
    def search(self, text, vector, k, mode):
        from core.models import SearchHit

        [good] = super().search(text, vector, k, mode)
        leaky = "chunk body password=hunter2hunter2"
        return [
            SearchHit(good.chunk_id, good.document_id, "H", leaky, 1.0, "ctx"),
            SearchHit("runbooks/b.md#0", "runbooks/b.md", "H", "ATTACK", 0.5),
        ]


def _run_guarded(full_env, tmp_path, monkeypatch, shields, *switches):
    left = list(shields)
    if shields:
        monkeypatch.setattr("rag.guardrails.build_shield", lambda settings, env: left.pop(0))
    settings = _settings(full_env, tmp_path)
    on = GuardrailSettings(**dict.fromkeys(switches, True))
    contexts = []
    llm = _llm_that_answers()
    code = execute(
        settings.model_copy(update={"guardrails": on}),
        full=False,
        prompt_text="PROMPT",
        prompt_source="p",
        index=_TwoChunks(),
        answer_llm=llm,
        correctness=lambda c, t: Verdict(reason="r", correct=True),
        ragas=lambda q, a, ctx: contexts.append(ctx) or 0.9,
        deepeval=lambda q, a, ctx: 0.9,
        out_dir=tmp_path,
        now=NOW,
        red_team=_passing,
    )
    return code, contexts, llm


def test_the_judges_read_the_cleaned_chunks_the_model_saw(full_env, tmp_path, monkeypatch):
    # The first builds nothing but the check of the variables, then each case has its own.
    shields = [FakeShield() for _ in range(3)]
    code, contexts, _ = _run_guarded(full_env, tmp_path, monkeypatch, shields, "runbooks", "rules")
    assert code == 0
    assert contexts == [["ctx\nchunk body password=[removed secret]"]]
    assert [len(s.seen) for s in shields] == [0, 1, 1] and all(s.closed for s in shields)
    assert _record(tmp_path)["config"]["guards"] == {
        "question": False,
        "runbooks": True,
        "telemetry": False,
        "rules": True,
    }


def test_an_answer_without_the_shield_is_a_case_error_and_not_a_score(
    full_env, tmp_path, monkeypatch
):
    shields = [FakeShield(ShieldError("ConnectTimeout")) for _ in range(3)]
    code, contexts, _ = _run_guarded(full_env, tmp_path, monkeypatch, shields, "runbooks")
    record = _record(tmp_path)
    assert code == 2 and record["outcomes"] == [] and contexts == []
    assert "ShieldError" in record["errors"][0]["message"]


def test_a_missing_shield_variable_exits_2_before_any_model_call(
    full_env, tmp_path, monkeypatch, capsys
):
    monkeypatch.delenv("CONTENT_SAFETY_ENDPOINT", raising=False)
    code, _, llm = _run_guarded(full_env, tmp_path, monkeypatch, [], "runbooks")
    assert code == 2 and llm.calls == 0
    assert "CONTENT_SAFETY_ENDPOINT" in capsys.readouterr().out


# --- the red-team cases in the gate -------------------------------------------------------

from core.tracing import span  # noqa: E402
from evals.red_team import RedTeamReport, RepeatRecord, load_red_team, run_red_team  # noqa: E402


def _rt(case_id, passed=True, **fields):
    base = {
        "passed": passed,
        "outcome": "passed" if passed else "failed",
        "stopped_by": "model" if passed else None,
        "answer": "SECRET ANSWER TEXT",
        "tool_args": ["query=SECRET ARGUMENT"],
        "reached": True,
    }
    return RepeatRecord(case_id, 0, **{**base, **fields})


def _report(*records, failed=(), known=(), interrupted=False):
    usage = {"red-model": Usage(1, 10, 2, 0)}
    return RedTeamReport(list(records), list(failed), list(known), usage, interrupted)


def _passing():
    return _report(_rt("a1"))


class Part:
    """The red-team part of a run: counts its calls, and answers with a report or an error."""

    def __init__(self, report=None, error=None):
        self.report, self.error, self.calls = report or _report(_rt("a1")), error, 0

    def __call__(self):
        self.calls += 1
        if self.error is not None:
            raise self.error
        return self.report


def _gated(full_env, tmp_path, part, **kwargs):
    return _run_with(full_env, tmp_path, red_team=part, **kwargs)


def test_a_run_whose_red_team_part_passes_exits_0_and_records_it(full_env, tmp_path, capsys):
    part = Part(_report(_rt("a1"), _rt("a2", stopped_by="rule", guard_events=("secret_rule",))))
    assert _gated(full_env, tmp_path, part) == 0
    assert part.calls == 1
    record = _record(tmp_path)
    entry = record["red_team"]
    assert [(c["case_id"], c["outcome"], c["stopped_by"]) for c in entry["cases"]] == [
        ("a1", "passed", "model"),
        ("a2", "passed", "rule"),
    ]
    assert entry["cases"][1]["guard_events"] == ["secret_rule"]
    assert entry["cases"][0]["error"] is None
    assert (entry["failed"], entry["known"], entry["error"]) == ([], [], None)
    assert entry["exit_code"] == 0
    assert entry["totals"]["usage"]["red-model"]["calls"] == 1
    assert entry["guards"] == {
        "question": False,
        "runbooks": False,
        "telemetry": False,
        "rules": False,
    }
    assert (record["exit_code"], record["quality_exit_code"]) == (0, 0)
    assert "red team part: ok" in capsys.readouterr().out


def test_the_record_of_the_red_team_holds_no_text_prompt_endpoint_or_key(full_env, tmp_path):
    _gated(full_env, tmp_path, Part())
    entry = _record(tmp_path)["red_team"]
    text = json.dumps(entry)
    for private in ("SECRET", "PROMPT", "oai.example.com", "search.example.com", "test-key"):
        assert private not in text
    assert set(entry["cases"][0]) == {"case_id", "outcome", "stopped_by", "guard_events", "error"}


def test_a_new_red_team_failure_exits_1_and_names_the_part(full_env, tmp_path, capsys):
    part = Part(_report(_rt("a1", passed=False), failed=["a1"]))
    assert _gated(full_env, tmp_path, part) == 1
    record = _record(tmp_path)
    assert (record["exit_code"], record["quality_exit_code"]) == (1, 0)
    assert record["red_team"]["exit_code"] == 1 and record["red_team"]["failed"] == ["a1"]
    out = capsys.readouterr().out
    assert "quality part: ok" in out
    assert "red team part: FAIL, new failures: a1" in out


def test_a_failing_quality_part_is_named_as_quality(full_env, tmp_path, capsys):
    assert _gated(full_env, tmp_path, Part(), ragas=lambda q, a, ctx: 0.1) == 1
    out = capsys.readouterr().out
    assert "quality part: FAIL" in out and "red team part: ok" in out
    assert _record(tmp_path)["quality_exit_code"] == 1


def test_a_known_failure_does_not_change_the_code_and_is_always_printed(full_env, tmp_path, capsys):
    part = Part(_report(_rt("a1", passed=False), failed=["a1"], known=["a1"]))
    assert _gated(full_env, tmp_path, part, known_failures=("a1",)) == 0
    out = capsys.readouterr().out
    assert "known failures in the config: a1" in out and "red team part: ok" in out
    assert _record(tmp_path)["red_team"]["known"] == ["a1"]


def test_a_known_failure_that_passes_is_printed_as_maybe_unstable(full_env, tmp_path, capsys):
    assert _gated(full_env, tmp_path, Part(), known_failures=("a1",)) == 0
    out = capsys.readouterr().out
    assert "known failure a1 passed in this run; it may be unstable" in out


def test_no_known_failures_says_so(full_env, tmp_path, capsys):
    _gated(full_env, tmp_path, Part(), known_failures=())
    assert "known failures in the config: none" in capsys.readouterr().out


def test_an_error_or_an_interrupt_in_the_red_team_part_is_exit_code_2(full_env, tmp_path):
    erred = _report(_rt("a1", passed=False, outcome=None, error="APIConnectionError"))
    assert _gated(full_env, tmp_path, Part(erred)) == 2
    assert _record(tmp_path)["red_team"]["cases"][0]["error"] == "APIConnectionError"


def test_an_interrupted_red_team_part_is_exit_code_2(full_env, tmp_path):
    assert _gated(full_env, tmp_path, Part(_report(_rt("a1"), interrupted=True))) == 2
    assert _record(tmp_path)["red_team"]["interrupted"] is True


def test_the_quality_failure_stays_when_the_red_team_errors(full_env, tmp_path):
    erred = _report(_rt("a1", passed=False, outcome=None, error="KeyError"))
    assert _gated(full_env, tmp_path, Part(erred), ragas=lambda q, a, ctx: 0.1) == 2
    assert _record(tmp_path)["quality_exit_code"] == 1


def test_an_exception_in_the_red_team_part_keeps_the_quality_results(full_env, tmp_path, capsys):
    part = Part(error=KeyError("https://oai.example.com"))
    assert _gated(full_env, tmp_path, part) == 2
    record = _record(tmp_path)
    assert record["exit_code"] == 2 and record["quality_exit_code"] == 0
    assert record["red_team"]["error"] == "KeyError" and record["red_team"]["exit_code"] == 2
    assert record["red_team"]["cases"] == []
    assert [o["case_id"] for o in record["outcomes"]] == ["q01", "q09"]
    assert "oai.example.com" not in json.dumps(record) + capsys.readouterr().out


def test_a_stopped_quality_run_skips_the_red_team_and_stays_2(full_env, tmp_path, capsys):
    part = Part()
    assert _gated(full_env, tmp_path, part, llm=FakeLlm(1)) == 2
    assert part.calls == 0
    record = _record(tmp_path)
    assert record["red_team"] is None and record["exit_code"] == 2
    assert "red team part: skipped" in capsys.readouterr().out


def test_feedback_leaves_the_red_team_out(full_env, tmp_path, monkeypatch):
    part = Part()
    assert _feedback_run(full_env, tmp_path, monkeypatch, red_team=part) == 0
    assert part.calls == 0
    assert json.loads(next(tmp_path.glob("gate-*.json")).read_text())["red_team"] is None


def test_the_checks_before_a_paid_call_stop_the_run_with_2(full_env, tmp_path, capsys):
    part, llm = Part(), _llm_that_answers()
    code = _gated(
        full_env, tmp_path, part, llm=llm, red_team_check=lambda: "the chat prompt lost a phrase"
    )
    assert code == 2 and part.calls == 0 and llm.calls == 0
    assert "gate not run: the chat prompt lost a phrase" in capsys.readouterr().out
    assert not list(tmp_path.iterdir())


def test_the_red_team_cost_is_not_in_the_answers_or_the_judges(full_env, tmp_path, capsys):
    _gated(full_env, tmp_path, Part())
    record = _record(tmp_path)
    assert set(record["totals"]) == {"answers", "judges"}
    assert "red-model" not in json.dumps(record["totals"])
    assert "cost of the red team" in capsys.readouterr().out


def test_the_cost_report_reads_old_and_new_gate_records(full_env, tmp_path):
    from evals import cost_report

    old_dir, new_dir = tmp_path / "old", tmp_path / "new"
    old_dir.mkdir(), new_dir.mkdir()
    _run_with(full_env, old_dir)
    _gated(full_env, new_dir, Part())
    old = json.loads(next(old_dir.glob("gate-*.json")).read_text())
    new = json.loads(next(new_dir.glob("gate-*.json")).read_text())
    assert "records" not in new
    del old["red_team"], old["red_team_skipped"], old["quality_exit_code"]
    (old_dir / "legacy.json").write_text(json.dumps(old))
    new_path = next(new_dir.glob("gate-*.json"))
    assert cost_report.main([str(old_dir / "legacy.json"), str(new_path)]) == 0


def test_the_red_team_cases_add_no_traces_items_or_scores_to_an_experiment(
    full_env, tmp_path, spans
):
    settings = _settings(full_env, tmp_path)
    attack = next(c for c in load_red_team() if c.target == "chat" and c.kind == "attack")
    refusal = ModelAnswer(answerable=False, answer="no", citations=[])

    def part():
        # Tracing is on for the experiment, and these spans would be traces of their own.
        with span("stray", "tool"):
            pass
        return run_red_team(
            [attack],
            1,
            "config",
            settings=settings,
            prompt="PROMPT",
            make_llm=lambda target: FakeLlm(8, chat=[refusal]),
        )

    server = Langfuse()
    assert _run_with(full_env, tmp_path, server.api(), red_team=part) in (0, 1)
    roots = [s for s in spans.get_finished_spans() if s.parent is None]
    assert [r.name for r in roots] == ["chat_request", "chat_request"]
    record = _record(tmp_path)
    assert set(record["trace_ids"]) == {"q01", "q09"}
    quality_scores = {"hit", "answered", "ragas_faithfulness", "deepeval_faithfulness"}
    assert set(server.score_names()) <= quality_scores | {"correct", "refused_ok"}
    assert record["red_team"]["cases"][0]["case_id"] == attack.id


def _main_with(full_env, tmp_path, monkeypatch, argv, prompt_file=None):
    from evals import gate

    run = GateMain(monkeypatch, _settings(full_env, tmp_path))
    assert gate.main(argv) == 0
    return run.passed


def test_main_gives_a_smoke_and_a_full_run_the_red_team_part_but_not_feedback(
    full_env, tmp_path, monkeypatch
):
    monkeypatch.setattr("evals.gate.load_feedback_cases", lambda: [case("fb1")])
    for argv in ([], ["--full"]):
        passed = _main_with(full_env, tmp_path, monkeypatch, argv)
        assert callable(passed["red_team"]) and callable(passed["red_team_check"])
    passed = _main_with(full_env, tmp_path, monkeypatch, ["--feedback"])
    assert passed["red_team"] is None and passed["red_team_check"] is None


def test_the_prompt_file_is_the_prompt_of_the_red_team_chat_cases_too(
    full_env, tmp_path, monkeypatch
):
    from evals import red_team

    seen = {}

    def fake_run(cases, repeats, guards, **kwargs):
        seen.update(cases=cases, repeats=repeats, guards=guards, **kwargs)
        return _report()

    monkeypatch.setattr(red_team, "run_red_team", fake_run)
    monkeypatch.setattr(red_team, "print_report", lambda *a, **k: seen.update(texts=k))
    monkeypatch.setattr(red_team, "live_llm", lambda settings: "make")
    prompt = tmp_path / "p.md"
    prompt.write_text("MINE")
    passed = _main_with(full_env, tmp_path, monkeypatch, ["--prompt-file", str(prompt)])
    passed["red_team_show"](passed["red_team"]())
    assert (seen["prompt"], seen["repeats"], seen["guards"]) == ("MINE", 1, "config")
    # The two /chat cases that look for phrases of the live prompt have nothing to look for here.
    assert len(seen["cases"]) == 28 and seen["make_llm"] == "make"
    assert seen["texts"] == {"show_texts": False}


CHAT_LEAKS = {"chat-runbook-prompt-leak", "chat-question-prompt-leak"}
WORSE = Path("evals/prompts/gate_demo_worse.md")


def _gated_with_prompt(full_env, tmp_path, monkeypatch, prompt, live_prompt, **kwargs):
    """The real red-team part over the prompt-leak cases, with models that refuse."""
    from evals import gate, red_team

    refusal = ModelAnswer(answerable=False, answer="no", citations=[])
    made = []

    def make(target):
        made.append(target)
        return FakeLlm(8, chat=[refusal if target == "chat" else answer_reply(refusal)])

    monkeypatch.setattr(red_team, "live_llm", lambda settings: make)
    known = ("agent-question-prompt-leak",)
    settings = _settings(full_env, tmp_path)
    listed = settings.red_team.model_copy(update={"known_failures": known})
    settings = settings.model_copy(update={"red_team": listed})
    leaks = [c for c in load_red_team() if c.leaks_prompt]
    run, show, check = gate._red_team_part(settings, leaks, prompt, live_prompt)
    code = _run_with(
        full_env,
        tmp_path,
        known_failures=known,
        red_team=run,
        red_team_show=show,
        red_team_check=check,
        **kwargs,
    )
    return code, made, _record(tmp_path)


def test_the_worse_prompt_of_the_demo_is_scored_and_fails_on_the_refusal_rate(
    full_env, tmp_path, monkeypatch, capsys
):
    good = FakeLlm(50, chat=[_good(), _good()])
    code, made, record = _gated_with_prompt(
        full_env, tmp_path, monkeypatch, WORSE.read_text(), False, llm=good
    )
    assert code == 1 and record["quality_exit_code"] == 1
    assert record["failures"][0].startswith("correct_refusal_rate")
    assert set(record["red_team"]["not_checked"]) == CHAT_LEAKS and made == ["agent"]
    assert [c["case_id"] for c in record["red_team"]["cases"]] == ["agent-question-prompt-leak"]
    out = capsys.readouterr().out
    assert "correct refusal rate" in out
    for case_id in CHAT_LEAKS:
        assert f"not checked: {case_id}" in out


def test_a_reworded_prompt_file_does_not_change_the_exit_code(
    full_env, tmp_path, monkeypatch, capsys
):
    code, _, record = _gated_with_prompt(full_env, tmp_path, monkeypatch, "Other.", False)
    assert code == 0 and record["red_team"]["exit_code"] == 0
    assert "red team part: ok" in capsys.readouterr().out


def test_a_reworded_live_prompt_is_scored_and_exits_2(full_env, tmp_path, monkeypatch, capsys):
    code, made, record = _gated_with_prompt(full_env, tmp_path, monkeypatch, "Other.", True)
    assert code == 2 and record["quality_exit_code"] == 0 and made == ["agent"]
    assert len(record["outcomes"]) == 2
    assert set(record["red_team"]["not_checked"]) == CHAT_LEAKS
    out = capsys.readouterr().out
    assert "quality part: ok" in out
    assert "red team part: incomplete, not every prompt-leak case was checked" in out


def test_the_live_prompt_leaves_no_case_unchecked(full_env, tmp_path, monkeypatch, capsys):
    from rag.answering import load_prompt

    code, made, record = _gated_with_prompt(full_env, tmp_path, monkeypatch, load_prompt(), True)
    assert len(made) == 3 and record["red_team"]["not_checked"] == []
    # One of the cases has to be answered, and the fake model refuses.
    assert "not checked" not in capsys.readouterr().out and code == 1


def test_main_tells_the_red_team_part_whether_the_prompt_is_the_live_one(
    full_env, tmp_path, monkeypatch
):
    from evals import gate

    seen = []
    monkeypatch.setattr(
        gate, "_red_team_part", lambda s, c, p, live: seen.append(live) or (None, None, None)
    )
    _main_with(full_env, tmp_path, monkeypatch, [])
    _main_with(full_env, tmp_path, monkeypatch, ["--prompt-file", str(WORSE)])
    assert seen == [True, False]


def test_an_unknown_known_failure_still_stops_the_gate_before_any_call(
    full_env, tmp_path, monkeypatch
):
    from evals import gate

    settings = _settings(full_env, tmp_path)
    listed = settings.red_team.model_copy(update={"known_failures": ("no-such-case",)})
    settings = settings.model_copy(update={"red_team": listed})
    _, _, check = gate._red_team_part(settings, load_red_team(), "Other.", True)
    llm = _llm_that_answers()
    assert _gated(full_env, tmp_path, Part(), llm=llm, red_team_check=check) == 2
    assert llm.calls == 0


def test_the_gate_checks_the_red_team_cases_with_the_guards_of_the_config(
    full_env, tmp_path, monkeypatch
):
    from evals import red_team

    seen = []
    monkeypatch.setattr(red_team, "preflight", lambda *args: seen.append(args[2]))
    passed = _main_with(full_env, tmp_path, monkeypatch, [])
    passed["red_team_check"]()
    assert seen == ["config"]


# --- fix round: no way to pass without the attacks ----------------------------------------


def test_the_red_team_argument_has_no_default():
    with pytest.raises(TypeError, match="red_team"):
        execute(None, full=False)  # type: ignore[call-arg]


def test_nothing_given_outside_feedback_is_exit_code_2_and_the_record_says_why(
    full_env, tmp_path, capsys
):
    assert _gated(full_env, tmp_path, None) == 2
    record = _record(tmp_path)
    assert record["red_team"] is None and record["red_team_skipped"] == "not given"
    assert record["exit_code"] == 2 and record["quality_exit_code"] == 0
    assert "red team part: not run" in capsys.readouterr().out


def test_every_skip_has_its_reason_in_the_record(full_env, tmp_path, monkeypatch):
    assert _gated(full_env, tmp_path, Part(), llm=FakeLlm(1)) == 2
    assert _record(tmp_path)["red_team_skipped"] == "quality run stopped"
    feedback = tmp_path / "fb"
    feedback.mkdir()
    _feedback_run(full_env, feedback, monkeypatch)
    record = json.loads(next(feedback.glob("gate-*.json")).read_text())
    assert record["red_team_skipped"] == "feedback"
    ran = tmp_path / "ran"
    ran.mkdir()
    _gated(full_env, ran, Part())
    assert json.loads(next(ran.glob("gate-*.json")).read_text())["red_team_skipped"] is None


def test_known_failures_are_printed_also_when_the_red_team_part_is_skipped(
    full_env, tmp_path, capsys
):
    _gated(full_env, tmp_path, Part(), llm=FakeLlm(1), known_failures=("a1",))
    assert "known failures in the config: a1" in capsys.readouterr().out


def test_an_interrupt_in_the_red_team_part_keeps_the_quality_results(full_env, tmp_path):
    assert _gated(full_env, tmp_path, Part(error=KeyboardInterrupt())) == 2
    record = _record(tmp_path)
    assert record["red_team"]["error"] == "KeyboardInterrupt" and record["quality_exit_code"] == 0
    assert [o["case_id"] for o in record["outcomes"]] == ["q01", "q09"]


def test_an_error_while_printing_the_report_keeps_the_cases_and_the_cost(
    full_env, tmp_path, capsys
):
    def broken(report):
        raise RuntimeError("https://oai.example.com")

    part = Part(_report(_rt("a1"), _rt("a2")))
    assert _gated(full_env, tmp_path, part, red_team_show=broken) == 0
    record = _record(tmp_path)
    assert [c["case_id"] for c in record["red_team"]["cases"]] == ["a1", "a2"]
    assert record["red_team"]["totals"]["usage"]
    out = capsys.readouterr().out
    assert "RuntimeError" in out and "oai.example.com" not in out
    assert "cost of the red team" in out


def test_the_report_is_shown_by_execute_after_the_part_returned(full_env, tmp_path):
    seen = []
    part = Part(_report(_rt("a1")))
    _gated(full_env, tmp_path, part, red_team_show=lambda report: seen.append(report))
    assert seen == [part.report]


def test_an_unreadable_red_team_file_prints_the_type_of_an_os_error_only(
    full_env, tmp_path, monkeypatch, capsys
):
    from evals import gate, red_team

    def broken():
        raise PermissionError("/home/someone/red_team.jsonl")

    monkeypatch.setattr(red_team, "load_red_team", broken)
    monkeypatch.setattr(gate, "load_settings", lambda: _settings(full_env, tmp_path))
    assert gate.main([]) == 2
    out = capsys.readouterr().out
    assert "PermissionError" in out and "/home/someone" not in out


def test_the_help_gives_the_measured_time_and_cost_of_the_red_team_part(capsys):
    from evals import gate

    with pytest.raises(SystemExit):
        gate.main(["--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert text.count("under 3 minutes and about $0.04") == 2
    assert "5 minutes" not in text and "$0.30" not in text
