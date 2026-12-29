import json
from datetime import UTC, datetime

import httpx
import pytest
from opentelemetry.sdk.trace.export import SpanExportResult
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

from core import tracing
from evals import experiment
from evals.agent_eval import RunRecord
from evals.experiment import (
    AGENT_DATASET,
    GATE_DATASET,
    CaseItem,
    Experiment,
    ExperimentSetupError,
    agent_scores,
    experiment_name,
    gate_scores,
    start,
    stop,
)
from evals.gate_scoring import CaseOutcome, summarize
from evals.langfuse_api import LangfuseApi

pytestmark = pytest.mark.usefixtures("waits")

KEY = "Basic c2VjcmV0LWtleQ=="
ENV = {
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": "https://cloud.example.com/api/public/otel/v1/traces",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS": f"authorization={KEY}",
    "DEPLOYMENT_ENVIRONMENT": "dev",
}
CASES = [
    CaseItem("c1", "why is orders failing?", "pool exhausted", {"fault": "db-pool"}),
    CaseItem("c2", "what is x?", None, {"type": "unanswerable"}),
]
OK = httpx.Response(202, json={})


class Server:
    """Answers each request with the next response, or the last one when they run out."""

    def __init__(self, *responses, on_request=None):
        self.requests = []
        self._responses = list(responses)
        self._on_request = on_request

    def __call__(self, request):
        self.requests.append(request)
        if self._on_request:
            self._on_request(request)
        response = self._responses.pop(0) if len(self._responses) > 1 else self._responses[0]
        if isinstance(response, BaseException):
            raise response
        return response

    def score_bodies(self):
        return [json.loads(r.content) for r in self.requests if r.url.path.endswith("/scores")]


def opened(*responses, on_request=None):
    """An open experiment. The access check is not counted in `server.requests`."""
    server = Server(httpx.Response(200, json={}), *(responses or (OK,)), on_request=on_request)
    api = LangfuseApi.from_env(ENV, httpx.MockTransport(server))
    exp = Experiment.open(api, "gate-smoke-abc-20261229T001337Z", GATE_DATASET, CASES)
    server.requests.clear()
    return exp, server


def traced(exp, case_id="c1", repeat=0, trace_id="t1"):
    with exp.item(case_id, repeat) as item:
        item.trace_id = trace_id
        item.observation_id = "00f067aa0ba902b7"
    return item


class FakeClock:
    now = 0.0

    def __call__(self):
        return self.now


def test_experiment_name_has_command_set_version_and_utc_time():
    now = datetime(2026, 12, 29, 0, 13, 37, tzinfo=UTC)
    assert experiment_name("gate", "smoke", "b5bc6b5", now) == "gate-smoke-b5bc6b5-20261229T001337Z"


def test_start_turns_tracing_on_for_the_eval_environment(fresh_tracing):
    api, env = start("eval-gate", ENV)
    assert env["DEPLOYMENT_ENVIRONMENT"] == "eval"
    assert ENV["DEPLOYMENT_ENVIRONMENT"] == "dev"
    assert tracing.tracing_enabled()
    assert tracing._provider.resource.attributes["deployment.environment.name"] == "eval"
    api.close()


@pytest.mark.parametrize(
    "change",
    [
        {"OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": ""},
        {"OTEL_EXPORTER_OTLP_TRACES_HEADERS": "x-other=1"},
        {"OTEL_EXPORTER_OTLP_TRACES_HEADERS": "broken"},
        {"OTEL_SDK_DISABLED": "true"},
    ],
)
def test_start_refuses_to_run_with_tracing_off(fresh_tracing, change):
    with pytest.raises(ExperimentSetupError) as caught:
        start("eval-gate", {**ENV, **change})
    assert KEY not in str(caught.value)
    assert not tracing.tracing_enabled()


@pytest.mark.parametrize("path", ["", "/", "/api/public/otel", "/v1/traces/", "/v1/tracesx"])
def test_start_refuses_an_endpoint_that_is_not_a_traces_endpoint(fresh_tracing, path):
    endpoint = f"https://cloud.example.com{path}?key=/v1/traces"
    with pytest.raises(ExperimentSetupError) as caught:
        start("eval-gate", {**ENV, "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": endpoint})
    text = str(caught.value)
    assert "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" in text and "/v1/traces" in text
    assert "cloud.example.com" not in text and "key=" not in text and KEY not in text
    assert not tracing.tracing_enabled()


def test_stop_closes_the_client_and_then_flushes_the_spans(monkeypatch, capsys):
    api = LangfuseApi.from_env(ENV, httpx.MockTransport(Server(OK)))
    events = []
    monkeypatch.setattr(api, "close", lambda: events.append("close"))
    monkeypatch.setattr(experiment, "flush_tracing", lambda t: events.append(("flush", t)) or True)
    stop(api)
    assert events == ["close", ("flush", 5.0)]
    assert capsys.readouterr().err == ""


@pytest.mark.parametrize("error", [RuntimeError, KeyboardInterrupt])
def test_a_client_that_fails_to_close_does_not_skip_the_flush(monkeypatch, capsys, error):
    api = LangfuseApi.from_env(ENV, httpx.MockTransport(Server(OK)))
    flushed = []

    def broken():
        raise error("https://cloud.example.com " + KEY)

    monkeypatch.setattr(api, "close", broken)
    monkeypatch.setattr(experiment, "flush_tracing", lambda t: flushed.append(t) or True)
    if error is KeyboardInterrupt:
        with pytest.raises(KeyboardInterrupt):
            stop(api)
    else:
        stop(api)
        err = capsys.readouterr().err
        assert err == "warning: langfuse: closing the client failed with RuntimeError\n"
    assert flushed == [5.0]


def test_open_makes_one_request_the_access_check():
    server = Server(httpx.Response(200, json={}))
    api = LangfuseApi.from_env(ENV, httpx.MockTransport(server))
    Experiment.open(api, "n", GATE_DATASET, CASES)
    assert [r.url.path for r in server.requests] == ["/api/public/experiments"]


def test_open_turns_a_rejected_key_into_a_setup_error():
    api = LangfuseApi.from_env(ENV, httpx.MockTransport(Server(httpx.Response(401))))
    with pytest.raises(ExperimentSetupError) as caught:
        Experiment.open(api, "n", GATE_DATASET, CASES)
    assert "HTTP 401" in str(caught.value)
    assert KEY not in str(caught.value)
    assert "cloud.example.com" not in str(caught.value)


def test_item_names_the_dataset_and_the_case():
    exp, _ = opened()
    with exp.item("c1", 2) as item:
        assert item.experiment_id == item.experiment_name == exp.name
        assert item.dataset_id == GATE_DATASET
        assert item.item_id == "c1"
        assert item.expected_output == "pool exhausted"
        assert dict(item.metadata) == {"repeat": "2", "fault": "db-pool"}
    with exp.item("c2") as second:
        assert second.expected_output is None
        assert dict(second.metadata) == {"repeat": "0", "type": "unanswerable"}
    assert second is not item


def test_datasets_are_named_for_the_two_commands():
    assert (GATE_DATASET, AGENT_DATASET) == ("retrieval-cases", "agent-cases")


def outcome(**kw):
    base = dict(
        case_id="a",
        answerable=True,
        answered=True,
        hit=True,
        ragas_faithfulness=0.8,
        deepeval_faithfulness=0.6,
        correct=True,
        refused_ok=None,
    )
    return CaseOutcome(**{**base, **kw})


NO_JUDGE = dict(ragas_faithfulness=None, deepeval_faithfulness=None)


def test_gate_scores_of_an_answered_case():
    assert gate_scores(outcome()) == {
        "hit": 1.0,
        "answered": 1.0,
        "ragas_faithfulness": 0.8,
        "deepeval_faithfulness": 0.6,
        "correct": 1.0,
    }


def test_gate_scores_of_a_refused_answerable_case():
    refused = outcome(answered=False, hit=False, correct=False, **NO_JUDGE)
    assert gate_scores(refused) == {"hit": 0.0, "answered": 0.0, "correct": 0.0}


def test_gate_scores_of_an_unanswerable_case():
    case = outcome(
        answerable=False, answered=False, hit=False, correct=None, refused_ok=True, **NO_JUDGE
    )
    assert gate_scores(case) == {"refused_ok": 1.0}


def test_the_mean_of_each_gate_score_equals_the_summary():
    unanswerable = dict(answerable=False, hit=False, correct=None, **NO_JUDGE)
    outcomes = [
        outcome(case_id="1"),
        outcome(case_id="2", hit=False, ragas_faithfulness=0.2, correct=False),
        outcome(case_id="3", answered=False, correct=False, **NO_JUDGE),
        outcome(case_id="4", deepeval_faithfulness=None),
        outcome(case_id="5", answered=False, refused_ok=True, **unanswerable),
        outcome(case_id="6", answered=True, refused_ok=False, **unanswerable),
    ]
    per_case = [gate_scores(o) for o in outcomes]

    def mean(name):
        values = [s[name] for s in per_case if name in s]
        return sum(values) / len(values)

    summary = summarize(outcomes)
    assert mean("hit") == pytest.approx(summary.hit_rate)
    assert mean("answered") == pytest.approx(summary.answered_share)
    assert mean("ragas_faithfulness") == pytest.approx(summary.ragas_faithfulness)
    assert mean("deepeval_faithfulness") == pytest.approx(summary.deepeval_faithfulness)
    assert mean("correct") == pytest.approx(summary.correctness)
    assert mean("refused_ok") == pytest.approx(summary.correct_refusal_rate)


def record(**kw):
    base = dict(
        case_id="c1",
        fault="1",
        repeat=0,
        baseline=False,
        stop_reason="answered",
        model_calls=3,
        total_tokens=10,
        wall_seconds=1.0,
        steps=[],
        answer="a",
        citations=[],
        refusal_reason=None,
        tool_score={"fraction": 0.5, "both_servers": True, "errored": 0},
        evidence_fraction=0.25,
        diagnosis_ok=True,
        judge_reason="",
        passed=False,
        error=None,
    )
    return RunRecord(**{**base, **kw})


def test_agent_scores_of_a_finished_run():
    assert agent_scores(record()) == {
        "passed": 0.0,
        "diagnosis_ok": 1.0,
        "tool_fraction": 0.5,
        "evidence_fraction": 0.25,
    }


def test_agent_scores_of_an_errored_run_count_it_as_not_passed():
    assert agent_scores(record(error="CallLimitExceeded")) == {
        "passed": 0.0,
        "case_error": "CallLimitExceeded",
    }


def test_score_sends_one_request_per_case_naming_trace_and_root_span():
    exp, server = opened()
    exp.score(traced(exp), {"hit": 1.0, "answered": 0.0})
    exp.score(traced(exp, "c2", trace_id="t2"), {"refused_ok": 1.0})
    first, second = server.score_bodies()
    assert [(s["traceId"], s["observationId"]) for s in first] == [("t1", "00f067aa0ba902b7")] * 2
    assert [s["name"] for s in first] == ["hit", "answered"]
    assert len(server.requests) == 2

    again, again_server = opened()
    again.score(traced(again, trace_id="other"), {"hit": 1.0, "answered": 0.0})
    assert again_server.score_bodies()[0][0]["id"] == first[0]["id"]
    assert second[0]["id"] != first[0]["id"]


def test_a_score_id_changes_with_the_repeat_the_name_and_the_experiment():
    exp, server = opened()
    exp.score(traced(exp, repeat=0), {"hit": 1.0, "answered": 1.0})
    exp.score(traced(exp, repeat=1), {"hit": 1.0})
    other = Experiment(exp._api, "another-name", GATE_DATASET, CASES)
    other.score(traced(other), {"hit": 1.0})
    ids = [s["id"] for body in server.score_bodies() for s in body]
    assert len(ids) == 4
    assert len(set(ids)) == 4


@pytest.mark.parametrize("missing", ["trace_id", "observation_id"])
def test_score_without_a_trace_or_root_span_sends_nothing_and_is_incomplete(missing):
    exp, server = opened()
    item = traced(exp)
    setattr(item, missing, None)
    exp.score(item, {"hit": 1.0})
    assert exp.finish() is False
    assert server.requests == []


def test_a_failed_request_is_sent_again_by_finish():
    exp, server = opened(httpx.Response(500), OK)
    exp.score(traced(exp), {"hit": 1.0})
    assert len(server.requests) == 1
    assert exp.finish() is True
    assert len(server.requests) == 2
    assert server.score_bodies()[0] == server.score_bodies()[1]


def test_finish_waits_and_retries_after_a_short_failure(waits):
    exp, server = opened(httpx.Response(500), httpx.Response(429), httpx.Response(502), OK)
    exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is True
    assert len(server.requests) == 4
    assert waits == [1.0, 4.0]


def test_finish_gives_up_on_a_request_after_three_tries(capsys):
    exp, server = opened(httpx.Response(500))
    exp.score(traced(exp), {"hit": 1.0})
    server.requests.clear()
    assert exp.finish() is False
    assert len(server.requests) == 3
    assert "1 scores were not sent" in capsys.readouterr().err


def test_an_interrupt_while_waiting_to_retry_keeps_the_scores(monkeypatch):
    def interrupted(seconds):
        raise KeyboardInterrupt

    exp, server = opened(httpx.Response(500), httpx.Response(500), OK)
    exp.score(traced(exp), {"hit": 1.0})
    monkeypatch.setattr(experiment, "_sleep", interrupted)
    with pytest.raises(KeyboardInterrupt):
        exp.finish()
    server.requests.clear()
    assert exp.finish() is True
    assert len(server.score_bodies()[0]) == 1


def test_a_run_marked_incomplete_stays_incomplete():
    exp, _ = opened()
    exp.score(traced(exp), {"hit": 1.0})
    exp.mark_incomplete("case c2 has no trace")
    assert exp.finish() is False


def test_a_partly_rejected_batch_is_not_sent_again_and_is_incomplete():
    body = {"accepted": [], "rejected": 1, "errors": []}
    exp, server = opened(httpx.Response(207, json=body))
    exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is False
    assert len(server.requests) == 1


def test_a_clean_run_is_complete():
    exp, server = opened()
    exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is True
    assert len(server.requests) == 1


def test_after_two_failures_in_a_row_score_only_queues():
    exp, server = opened(httpx.Response(500), httpx.Response(500), OK)
    for index in range(4):
        exp.score(traced(exp, repeat=index), {"hit": 1.0})
    assert len(server.requests) == 2
    assert exp.finish() is True
    # One request for all of them: Langfuse allows 30 a minute.
    assert len(server.requests) == 3
    assert len({s["id"] for s in server.score_bodies()[-1]}) == 4


def test_finish_sends_the_queue_in_arrays_of_at_most_100_scores():
    exp, server = opened(httpx.Response(500), httpx.Response(500), OK)
    for index in range(125):
        exp.score(traced(exp, repeat=index), {"hit": 1.0, "answered": 1.0})
    server.requests.clear()
    assert exp.finish() is True
    bodies = server.score_bodies()
    assert [len(b) for b in bodies] == [100, 100, 50]
    assert len({s["id"] for b in bodies for s in b}) == 250


def test_a_partly_rejected_array_is_not_sent_again_and_the_next_one_is_sent():
    body = {"accepted": [], "rejected": 3, "errors": []}
    exp, server = opened(
        httpx.Response(500), httpx.Response(500), httpx.Response(207, json=body), OK
    )
    for index in range(150):
        exp.score(traced(exp, repeat=index), {"hit": 1.0})
    server.requests.clear()
    assert exp.finish() is False
    assert [len(b) for b in server.score_bodies()] == [100, 50]


def test_a_success_between_failures_resets_the_count():
    exp, server = opened(httpx.Response(500), OK, httpx.Response(500), OK)
    for index in range(4):
        exp.score(traced(exp, repeat=index), {"hit": 1.0})
    assert len(server.requests) == 4


def test_finish_stops_at_its_deadline_when_every_request_times_out(monkeypatch, capsys):
    clock = FakeClock()
    monkeypatch.setattr(experiment, "_clock", clock)
    monkeypatch.setattr(experiment, "_sleep", lambda s: setattr(clock, "now", clock.now + s))
    timeouts = []

    def slow(request):
        timeouts.append(request.extensions["timeout"]["read"])
        clock.now += request.extensions["timeout"]["read"]

    exp, _ = opened(httpx.ReadTimeout("slow " + KEY), on_request=slow)
    for index in range(401):
        exp.score(traced(exp, repeat=index), {"hit": 1.0})
    sent_while_scoring = len(timeouts)
    assert exp.finish(retry_s=12.0) is False
    # 5 s, a wait of 1 s, 5 s, and a wait cut to the last second.
    assert timeouts[sent_while_scoring:] == [5.0, 5.0]
    assert "401 scores were not sent in time" in capsys.readouterr().err


def test_a_span_flush_that_times_out_makes_the_run_incomplete(monkeypatch):
    monkeypatch.setattr(experiment, "flush_tracing", lambda timeout_s: False)
    exp, server = opened()
    exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is False
    assert len(server.requests) == 1


def test_refused_spans_make_the_run_incomplete(fresh_tracing, capsys):
    class Refusing(InMemorySpanExporter):
        def export(self, spans):
            return SpanExportResult.FAILURE

    assert tracing.configure_tracing("svc", {"SERVICE_VERSION": "v1"}, exporter=Refusing())
    exp, server = opened(httpx.Response(500), OK)
    with exp.item("c1") as item, tracing.question_span("chat_request", "chain", "q"):
        pass
    exp.score(item, {"hit": 1.0})
    capsys.readouterr()
    assert exp.finish() is False
    err = capsys.readouterr().err
    assert err.startswith("warning: langfuse: ") and "spans" in err
    # The scores are still sent.
    assert len(server.requests) == 2


def test_spans_are_flushed_before_the_scores_are_retried(monkeypatch):
    order = []

    def flush(timeout_s):
        order.append(("flush", timeout_s))
        return True

    monkeypatch.setattr(experiment, "flush_tracing", flush)
    exp, _ = opened(httpx.Response(500), OK, on_request=lambda r: order.append("request"))
    order.clear()
    exp.score(traced(exp), {"hit": 1.0})
    exp.finish()
    assert order == ["request", ("flush", 5.0), "request"]


@pytest.mark.parametrize(
    ("response", "text"),
    [
        (httpx.Response(401), "HTTP 401"),
        (httpx.Response(429, headers={"Retry-After": "7"}), "HTTP 429"),
        (httpx.Response(500), "HTTP 500"),
        (httpx.ConnectError("could not reach https://cloud.example.com " + KEY), "ConnectError"),
        (httpx.ReadTimeout("slow " + KEY), "ReadTimeout"),
    ],
)
def test_a_failing_langfuse_never_raises_and_never_shows_the_key(response, text, capsys):
    exp, _ = opened(response)
    exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is False
    err = capsys.readouterr().err
    assert text in err
    assert "warning" in err.lower()
    assert KEY not in err
    assert "cloud.example.com" not in err


def test_a_nan_score_never_raises(capsys):
    exp, _ = opened()
    exp.score(traced(exp), {"hit": float("nan")})
    assert exp.finish() is False
    assert "ValueError" in capsys.readouterr().err


def test_an_interrupted_request_is_raised_and_sent_again_by_finish():
    exp, server = opened(KeyboardInterrupt(), OK)
    with pytest.raises(KeyboardInterrupt):
        exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is True
    first, second = server.score_bodies()
    assert first == second


def test_an_interrupted_request_that_fails_again_is_incomplete():
    exp, _ = opened(KeyboardInterrupt(), httpx.Response(500))
    with pytest.raises(KeyboardInterrupt):
        exp.score(traced(exp), {"hit": 1.0})
    assert exp.finish() is False


def test_an_interrupted_finish_keeps_every_unsent_score():
    down = httpx.Response(500)
    exp, server = opened(down, down, KeyboardInterrupt(), OK)
    for index in range(150):
        exp.score(traced(exp, repeat=index), {"hit": 1.0})
    with pytest.raises(KeyboardInterrupt):
        exp.finish()
    server.requests.clear()
    assert exp.finish() is True
    assert len({s["id"] for b in server.score_bodies() for s in b}) == 150
