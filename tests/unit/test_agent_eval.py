import json
import os
import types
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pytest
from opentelemetry import trace

from adapters.azure.llm_client import CallLimitExceeded
from agent.models import AgentResult, Step
from core.settings import GuardrailSettings, ModelPrice
from core.tracing import question_span, tracing_enabled
from core.usage import Usage
from demo_system.ground_truth import load_faults
from evals.agent_cases import AgentCase, load_agent_cases
from evals.agent_eval import EvalCleanupError, corpus_version, run_eval
from evals.experiment import AGENT_DATASET, CaseItem, Experiment
from evals.judge import Verdict
from evals.langfuse_api import LangfuseApi
from rag.models import CheckedAnswer, Citation

pytestmark = pytest.mark.usefixtures("waits")

FAULTS = {f.switch: f for f in load_faults()}
NOW = datetime(2026, 12, 29, 10, 0, 0, tzinfo=UTC)


def cases_for(*switches, per=3):
    return [
        AgentCase(
            id=f"{s}-{i}",
            fault=s,
            question="symptom",
            expect_tools=("search_runbooks", "query_metrics"),
            expect_diagnosis="cause",
            expect_evidence=("MemoryError",),
        )
        for s in switches
        for i in range(per)
    ]


def good_result() -> AgentResult:
    answer = CheckedAnswer(
        answerable=True,
        answer="diagnosis",
        citations=[Citation(chunk_id="query_metrics#1", quote="MemoryError seen")],
        refusal_reason=None,
    )
    steps = [
        Step(1, "search_runbooks", "runbook_search", "h1", 10, False, False, None),
        Step(2, "query_metrics", "telemetry", "h2", 10, False, False, "query_metrics#1"),
    ]
    return AgentResult(
        answer=answer,
        stop_reason="answered",
        steps=steps,
        evidence={"query_metrics#1": "MemoryError seen"},
        model_calls=3,
        total_tokens=500,
        wall_seconds=1.5,
    )


class Env:
    """Records every collaborator call in one list so ordering can be asserted."""

    def __init__(self, run_one=None, settled=True, fail_clear=False, verdict=True, clear_ok=True):
        self.clear_ok = clear_ok
        self.log: list = []
        self._run_one, self._settled = run_one, settled
        self._fail_clear, self._verdict = fail_clear, verdict

    def set_fault(self, service, name):
        self.log.append(("fault", service, name))
        if name is None and self._fail_clear:
            raise RuntimeError("clear failed")

    def set_load(self, profile):
        self.log.append(("load", profile))

    def settle(self, fault):
        self.log.append(("settle", fault.switch))
        return self._settled

    def clear_wait(self, fault):
        self.log.append(("cleared", fault.switch))
        return self.clear_ok

    def run_one(self, case):
        self.log.append(("run", case.id))
        return self._run_one(case) if self._run_one else good_result()

    def judge(self, case, text):
        self.log.append(("judge", case.id))
        return Verdict(reason="r", correct=self._verdict)

    def run(self, cases, repeats=2, sink=None, baseline=False, experiment=None):
        return run_eval(
            cases,
            repeats,
            faults=FAULTS,
            stack=self,
            set_load=self.set_load,
            settle=self.settle,
            run_one=self.run_one,
            judge=self.judge,
            clear_wait=self.clear_wait,
            sink=sink,
            baseline=baseline,
            experiment=experiment,
        )


def test_cases_are_grouped_by_fault_and_fault_is_switched_once():
    env = Env()
    # interleaved on purpose: grouping must not depend on file order
    mixed = cases_for("slow_query", "fraud_cache_leak")
    mixed = [mixed[0], mixed[3], mixed[1], mixed[4], mixed[2], mixed[5]]
    records = env.run(mixed, repeats=1)
    on = [e for e in env.log if e[0] == "fault" and e[2] is not None]
    off = [e for e in env.log if e[0] == "fault" and e[2] is None]
    assert [e[2] for e in on][0] == "slow_query" and set(e[2] for e in on) == {
        "slow_query",
        "fraud_cache_leak",
    }
    assert len(off) == 2
    assert len(records) == 6


def test_each_case_runs_the_requested_number_of_repeats():
    env = Env()
    records = env.run(cases_for("slow_query"), repeats=2)
    assert len(records) == 6
    assert sorted({(r.case_id, r.repeat) for r in records}) == sorted(
        (f"slow_query-{i}", rep) for i in range(3) for rep in (0, 1)
    )


def test_fault_is_cleared_when_a_run_raises():
    def boom(case):
        raise RuntimeError("model exploded: key=SECRET")

    env = Env(run_one=boom)
    records = env.run(cases_for("slow_query", per=1), repeats=1)
    assert env.log[-3:] == [
        ("fault", "orders", None),
        ("load", "normal"),
        ("cleared", "slow_query"),
    ]
    assert records[0].error == "RuntimeError" and not records[0].passed
    assert "SECRET" not in json.dumps(records[0].__dict__, default=str)


def test_call_limit_is_recorded_as_such():
    def limit(case):
        raise CallLimitExceeded("limit")

    records = Env(run_one=limit).run(cases_for("slow_query", per=1), repeats=1)
    assert records[0].error == "call limit"


def test_fault_is_cleared_on_keyboard_interrupt():
    def interrupt(case):
        raise KeyboardInterrupt

    env = Env(run_one=interrupt)
    with pytest.raises(KeyboardInterrupt):
        env.run(cases_for("slow_query", per=1), repeats=1)
    assert ("fault", "orders", None) in env.log


def test_failing_clear_does_not_hide_the_first_error():
    def interrupt(case):
        raise KeyboardInterrupt

    env = Env(run_one=interrupt, fail_clear=True)
    with pytest.raises(KeyboardInterrupt):
        env.run(cases_for("slow_query", per=1), repeats=1)


def test_failing_clear_after_a_clean_run_is_reported_with_the_records():
    env = Env(fail_clear=True)
    with pytest.raises(EvalCleanupError) as caught:
        env.run(cases_for("slow_query", per=1), repeats=1)
    assert len(caught.value.records) == 1 and "slow_query" in str(caught.value)


def test_unsettled_fault_marks_its_runs_as_failed_not_skipped():
    env = Env(settled=False)
    records = env.run(cases_for("slow_query", per=2), repeats=2)
    assert len(records) == 4
    assert all(r.error == "not settled" and r.passed is False for r in records)
    assert not [e for e in env.log if e[0] == "run"]


def test_judge_is_called_only_for_answerable_answers():
    def refuse(case):
        r = good_result()
        r.answer = CheckedAnswer(
            answerable=False, answer="n", citations=[], refusal_reason="model_refused"
        )
        return r

    env = Env(run_one=refuse)
    records = env.run(cases_for("slow_query", per=1), repeats=1)
    assert not [e for e in env.log if e[0] == "judge"]
    assert records[0].diagnosis_ok is False and records[0].passed is False


def test_passing_run_has_scores_and_steps():
    records = Env().run(cases_for("slow_query", per=1), repeats=1)
    r = records[0]
    assert r.passed and r.diagnosis_ok and r.evidence_fraction == 1.0
    assert r.tool_score["both_servers"] is True and r.tool_score["fraction"] == 1.0
    assert r.steps[1]["tool"] == "query_metrics" and r.stop_reason == "answered"


def test_wrong_diagnosis_fails_the_run():
    records = Env(verdict=False).run(cases_for("slow_query", per=1), repeats=1)
    assert records[0].diagnosis_ok is False and records[0].passed is False


def test_corpus_version_changes_when_a_document_changes(tmp_path):
    (tmp_path / "a.md").write_text("one")
    before = corpus_version(tmp_path)
    assert before == corpus_version(tmp_path) and len(before) == 12
    (tmp_path / "a.md").write_text("two")
    assert corpus_version(tmp_path) != before


def test_dataset_loads_for_the_runner():
    assert len(load_agent_cases()) == 15


def test_run_record_file_has_metadata_and_no_endpoint_or_key(tmp_path, full_env):
    from evals.agent_eval import write_record

    records = Env().run(cases_for("slow_query", per=1), repeats=1)
    path = write_record(records, {"prompt_version": "abcd1234", "repeats": 1}, False, tmp_path, NOW)
    text = path.read_text()
    data = json.loads(text)
    assert data["prompt_version"] == "abcd1234" and len(data["records"]) == 1
    assert path.name.startswith("agent-") and "baseline" not in path.name
    for value in full_env.values():
        assert value not in text
    baseline = write_record(records, {}, True, tmp_path, NOW)
    assert baseline.name.endswith("-baseline.json")


def test_judge_failure_is_a_failed_run_not_a_lost_eval():
    env = Env()

    def bad_judge(case, text):
        raise RuntimeError("429 for https://oai.example.com")

    env.judge = bad_judge
    records = env.run(cases_for("slow_query", per=1), repeats=1)
    assert records[0].error == "RuntimeError" and not records[0].passed
    assert "oai.example.com" not in json.dumps(records[0].__dict__, default=str)
    # The agent had already run and was billed, so what it used is kept.
    result = good_result()
    assert records[0].model_calls == result.model_calls > 0
    assert records[0].wall_seconds == result.wall_seconds


def test_setup_error_fails_that_faults_runs_and_the_eval_goes_on():
    env = Env()
    original = env.settle

    def settle(fault):
        if fault.switch == "slow_query":
            raise ConnectionError("prometheus down")
        return original(fault)

    env.settle = settle
    records = env.run(cases_for("slow_query", "fraud_cache_leak", per=1), repeats=1)
    by_fault = {r.fault: r for r in records}
    assert by_fault["slow_query"].error == "setup: ConnectionError"
    assert by_fault["fraud_cache_leak"].error is None
    assert ("fault", "orders", None) in env.log


def test_records_reach_the_sink_even_when_interrupted():
    calls = {"n": 0}

    def interrupt_second(case):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return good_result()

    sink: list = []
    with pytest.raises(KeyboardInterrupt):
        Env(run_one=interrupt_second).run(cases_for("slow_query", per=2), repeats=1, sink=sink)
    assert len(sink) == 1


def test_cleanup_steps_are_attempted_independently():
    env = Env(fail_clear=True)
    with pytest.raises(EvalCleanupError):
        env.run(cases_for("slow_query", per=1), repeats=1)
    assert ("load", "normal") in env.log and ("cleared", "slow_query") in env.log


def test_clear_is_retried_once():
    env = Env()
    attempts = {"n": 0}
    original = env.set_fault

    def flaky(service, name):
        if name is None:
            attempts["n"] += 1
            if attempts["n"] == 1:
                raise RuntimeError("blip")
        original(service, name)

    env.set_fault = flaky
    records = env.run(cases_for("slow_query", per=1), repeats=1)
    assert len(records) == 1 and attempts["n"] == 2


def test_a_fault_that_did_not_clear_stops_the_eval_before_the_next_fault():
    env = Env(clear_ok=False)
    with pytest.raises(EvalCleanupError) as caught:
        env.run(cases_for("slow_query", "fraud_cache_leak", per=1), repeats=1)
    assert {r.fault for r in caught.value.records} == {"slow_query"}
    assert not [e for e in env.log if e == ("settle", "fraud_cache_leak")]


def test_fault_is_re_armed_before_every_run():
    # fault 4 switches itself off when payments restarts, so one switch-on is not enough
    env = Env()
    env.run(cases_for("fraud_cache_leak", per=2), repeats=2)
    runs = [i for i, e in enumerate(env.log) if e[0] == "run"]
    for i in runs:
        assert env.log[i - 1] == ("fault", "payments", "fraud_cache_leak")


def test_run_meta_records_judge_prompt_version():
    from agent.loop import prompt_version
    from evals.agent_eval import run_meta

    meta = run_meta(
        chat_deployment="c",
        judge_deployment="j",
        prompt="agent prompt",
        judge_prompt="judge prompt",
        corpus_version="v",
        agent_settings={},
        guards={},
        repeats=2,
        baseline=False,
    )
    assert meta["judge_prompt_version"] == prompt_version("judge prompt")
    assert meta["prompt_version"] == prompt_version("agent prompt")


# --- --langfuse: the run as an experiment -------------------------------------------------

HOST = "cloud.example.com"
KEY = "c2VjcmV0LWtleQ=="
LANGFUSE_ENV = {
    "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT": f"https://{HOST}/api/public/otel/v1/traces",
    "OTEL_EXPORTER_OTLP_TRACES_HEADERS": f"authorization=Basic {KEY}",
}


class Langfuse:
    """Answers the access check with `check` and every later request with `after`."""

    def __init__(self, check=200, after=202):
        self.check, self.after, self.requests, self.closed = check, after, [], 0

    def __call__(self, request):
        self.requests.append(request)
        status = self.check if len(self.requests) == 1 else self.after
        if isinstance(status, Exception):
            raise status
        return httpx.Response(status, json={})

    def api(self):
        return LangfuseApi.from_env(LANGFUSE_ENV, httpx.MockTransport(self))

    def scores(self):
        return [
            s
            for r in self.requests
            if r.url.path.endswith("/scores")
            for s in json.loads(r.content)
        ]


def open_experiment(cases, server=None):
    server = server or Langfuse()
    items = [CaseItem(c.id, c.question, c.expect_diagnosis, {"fault": c.fault}) for c in cases]
    exp = Experiment.open(server.api(), "agent-all-v1-20261229T100000Z", AGENT_DATASET, items)
    server.requests.clear()
    return exp, server


def traced_answer(case):
    with question_span("invoke_agent", "agent", case.question):
        return good_result()


def roots(spans):
    return [s for s in spans.get_finished_spans() if s.parent is None]


def test_each_repeat_has_its_own_trace_id_and_both_name_the_same_item(spans):
    cases = cases_for("slow_query", per=1)
    exp, server = open_experiment(cases)
    records = Env(run_one=traced_answer).run(cases, repeats=2, experiment=exp)
    found = roots(spans)
    assert [r.trace_id for r in records] == [format(s.context.trace_id, "032x") for s in found]
    assert records[0].trace_id != records[1].trace_id
    assert {s.attributes["langfuse.experiment.item.id"] for s in found} == {"slow_query-0"}
    assert [s.attributes["langfuse.experiment.item.metadata.repeat"] for s in found] == ["0", "1"]
    assert {s["traceId"] for s in server.scores()} == {r.trace_id for r in records}


def test_the_four_scores_of_a_run_are_sent_after_its_record_is_kept(spans):
    cases = cases_for("slow_query", per=1)
    exp, server = open_experiment(cases)
    sink: list = []
    seen: list = []
    original = exp.score
    exp.score = lambda item, scores: (seen.append(len(sink)), original(item, scores))[1]
    Env(run_one=traced_answer).run(cases, repeats=1, experiment=exp, sink=sink)
    assert seen == [1]
    assert [s["name"] for s in server.scores()] == [
        "passed",
        "diagnosis_ok",
        "tool_fraction",
        "evidence_fraction",
    ]


def test_a_refused_run_is_a_normal_record_with_the_four_scores(spans):
    def refuse(case):
        with question_span("invoke_agent", "agent", case.question):
            r = good_result()
            r.answer = CheckedAnswer(
                answerable=False, answer="n", citations=[], refusal_reason="model_refused"
            )
            r.stop_reason = "refused"
            return r

    cases = cases_for("slow_query", per=1)
    exp, server = open_experiment(cases)
    Env(run_one=refuse).run(cases, repeats=1, experiment=exp)
    assert len(server.scores()) == 4


def test_a_run_that_raises_after_its_root_span_started_keeps_the_trace_id(spans):
    def boom(case):
        with question_span("invoke_agent", "agent", case.question):
            raise RuntimeError("secret detail")

    cases = cases_for("slow_query", per=1)
    exp, server = open_experiment(cases)
    records = Env(run_one=boom).run(cases, repeats=1, experiment=exp)
    assert records[0].trace_id == format(roots(spans)[0].context.trace_id, "032x")
    assert records[0].error == "RuntimeError"
    assert [(s["name"], s["value"]) for s in server.scores()] == [
        ("passed", 0.0),
        ("case_error", "RuntimeError"),
    ]


def test_an_unsettled_fault_has_no_trace_id_and_sends_no_score(spans):
    cases = cases_for("slow_query", per=1)
    exp, server = open_experiment(cases)
    records = Env(settled=False).run(cases, repeats=2, experiment=exp)
    assert [r.trace_id for r in records] == [None, None]
    assert not server.requests
    assert exp.finish() is False


def test_a_fault_that_cannot_be_set_again_makes_the_experiment_incomplete(spans):
    cases = cases_for("slow_query", per=1)
    exp, server = open_experiment(cases)
    env = Env(run_one=traced_answer)
    set_fault, calls = env.set_fault, []

    def flaky(service, name):
        calls.append(name)
        if len(calls) == 2:
            raise TimeoutError
        set_fault(service, name)

    env.set_fault = flaky
    records = env.run(cases, repeats=2, experiment=exp)
    assert [r.error for r in records] == ["TimeoutError", None]
    assert len(server.scores()) == 4
    assert exp.finish() is False


def test_judge_calls_make_no_spans(spans):
    env = Env(run_one=traced_answer)

    def judge(case, text):
        with trace.get_tracer("judge-test").start_as_current_span("judge call"):
            return Verdict(reason="r", correct=True)

    env.judge = judge
    cases = cases_for("slow_query", per=1)
    exp, _ = open_experiment(cases)
    env.run(cases, repeats=1, experiment=exp)
    assert [s.name for s in spans.get_finished_spans()] == ["invoke_agent"]


def test_an_interrupt_while_sending_scores_still_clears_the_fault(spans):
    cases = cases_for("slow_query", per=1)
    exp, _ = open_experiment(cases)

    def interrupted(item, scores):
        raise KeyboardInterrupt

    exp.score = interrupted
    env = Env(run_one=traced_answer)
    with pytest.raises(KeyboardInterrupt):
        env.run(cases, repeats=1, experiment=exp)
    assert ("fault", "orders", None) in env.log


def test_a_record_file_is_named_from_the_given_time_and_a_second_write_replaces_it(tmp_path):
    from evals.agent_eval import write_record

    records = Env().run(cases_for("slow_query", per=1), repeats=1)
    first = write_record(records, {"experiment_complete": False}, False, tmp_path, NOW)
    second = write_record(records, {"experiment_complete": True}, False, tmp_path, NOW)
    assert first == second and first.name == "agent-20261229T100000Z.json"
    assert json.loads(first.read_text())["experiment_complete"] is True
    assert list(tmp_path.iterdir()) == [first]


def test_a_failed_write_keeps_the_first_record_and_leaves_no_temporary_file(tmp_path):
    from evals.agent_eval import write_record

    records = Env().run(cases_for("slow_query", per=1), repeats=1)
    path = write_record(records, {"experiment_complete": False}, False, tmp_path, NOW)
    before = path.read_text()
    with pytest.raises(TypeError):
        write_record(records, {"bad": object()}, False, tmp_path, NOW)
    assert path.read_text() == before and list(tmp_path.iterdir()) == [path]


class Main:
    """Runs `main` with the stack, the settings and the model replaced."""

    def __init__(
        self, monkeypatch, tmp_path, langfuse=None, quiet=True, servers=(), guardrails=None
    ):
        import agent.run
        import core.settings
        import demo_system.stack as stack_module
        import demo_system.verify as verify
        import evals.agent_eval as agent_eval
        import evals.experiment as experiment
        import evals.judge as judge

        self.langfuse, self.stack, self.run_envs, self.model_calls = langfuse, None, [], 0
        main = self
        settings = types.SimpleNamespace(
            azure_openai=types.SimpleNamespace(
                chat_deployment="c", embedding_deployment="e", embedding_dimensions=3
            ),
            eval=types.SimpleNamespace(judge_deployment="j", agent_judge_max_calls=5),
            ingestion=types.SimpleNamespace(corpus_dir=tmp_path),
            agent=types.SimpleNamespace(model_dump=dict, prefetch=False),
            pricing=types.SimpleNamespace(models={}, read_on=NOW.date()),
            mcp_servers=servers,
            guardrails=guardrails or GuardrailSettings(),
        )

        class Stack:
            closed = 0

            def __init__(self, *args):
                main.stack = self
                self.log = []

            def set_fault(self, service, name):
                self.log.append(name)

            def close(self):
                self.closed += 1

        async def run_question(question, settings, *, servers=None, env=None, **kwargs):
            main.run_envs.append(env)
            with question_span("invoke_agent", "agent", question):
                return good_result()

        def sdk(*args, **kwargs):
            main.model_calls += 1
            return object()

        for name, value in LANGFUSE_ENV.items():
            monkeypatch.setenv(name, value)
        monkeypatch.setenv("FAULT_ADMIN_TOKEN", "token")
        monkeypatch.setattr(agent_eval, "RUNS_DIR", tmp_path / "runs")
        monkeypatch.setattr(core.settings, "load_settings", lambda: settings)
        monkeypatch.setattr(stack_module, "StackClient", Stack)
        monkeypatch.setattr(stack_module, "StackUrls", types.SimpleNamespace(from_env=dict))
        monkeypatch.setattr(stack_module, "set_load_profile", lambda profile: None)
        monkeypatch.setattr(stack_module, "wait_for", lambda *a, **k: quiet)
        monkeypatch.setattr(verify, "measure", lambda stack, fault: None)
        monkeypatch.setattr(verify, "failures", lambda measured, checks: [])
        monkeypatch.setattr(agent.run, "run_question", run_question)
        monkeypatch.setattr("adapters.azure.llm_client.build_sdk_client", sdk)
        monkeypatch.setattr(judge, "judge_text", lambda *a, **k: Verdict(reason="r", correct=True))
        if langfuse is not None:
            self.closed = 0
            real_close = LangfuseApi.close

            def close(api):
                self.closed += 1
                real_close(api)

            monkeypatch.setattr(LangfuseApi, "close", close)
            real_from_env = LangfuseApi.from_env
            monkeypatch.setattr(
                LangfuseApi,
                "from_env",
                lambda env, transport=None: real_from_env(env, httpx.MockTransport(langfuse)),
            )
            monkeypatch.setattr(experiment, "configure_tracing", lambda *a, **k: True)
        self.runs = tmp_path / "runs"

    def __call__(self, *argv):
        from evals.agent_eval import main

        case = next(c.id for c in load_agent_cases() if c.fault == "slow_query")
        return main(["--cases", case, "--repeats", "1", *argv])

    def record(self):
        return json.loads(next(self.runs.glob("agent-*.json")).read_text())


@pytest.fixture
def main_run(monkeypatch, tmp_path):
    return lambda **kwargs: Main(monkeypatch, tmp_path, **kwargs)


def test_without_the_flag_run_question_gets_the_unchanged_environment(main_run, capsys):
    run = main_run()
    assert run() == 0
    [env] = run.run_envs
    assert env is os.environ
    assert not tracing_enabled()
    assert run.record()["experiment"] is None
    assert run.record()["records"][0]["trace_id"] is None


def test_with_the_flag_run_question_gets_the_eval_environment_and_os_environ_is_untouched(
    main_run, spans, monkeypatch, capsys
):
    monkeypatch.setenv("DEPLOYMENT_ENVIRONMENT", "dev")
    run = main_run(langfuse=Langfuse())
    assert run("--langfuse") == 0
    assert run.run_envs[0]["DEPLOYMENT_ENVIRONMENT"] == "eval"
    assert os.environ["DEPLOYMENT_ENVIRONMENT"] == "dev"
    record = run.record()
    assert record["experiment"].startswith("agent-subset-") and record["experiment_complete"]
    assert run.closed == 1 and run.stack.closed == 1


def test_main_without_the_endpoint_exits_2_before_any_stack_or_model_call(
    main_run, monkeypatch, capsys
):
    run = main_run()
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    assert run("--langfuse") == 2
    captured = capsys.readouterr()
    assert captured.err and "Traceback" not in captured.err + captured.out
    assert run.stack is None and run.model_calls == 0 and not run.run_envs


def test_a_failed_access_check_exits_2_safely_closes_the_api_and_starts_nothing(main_run, capsys):
    server = Langfuse(check=401)
    run = main_run(langfuse=server)
    assert run("--langfuse") == 2
    captured = capsys.readouterr()
    assert "401" in captured.err
    for text in (captured.out, captured.err):
        assert HOST not in text and KEY not in text and "Traceback" not in text
    assert run.closed == 1 and run.stack is None and run.model_calls == 0


def test_a_stack_that_is_not_quiet_returns_1_and_closes_the_api(main_run):
    run = main_run(langfuse=Langfuse(), quiet=False)
    assert run("--langfuse") == 1
    assert run.closed == 1 and not run.run_envs


def test_an_interrupted_eval_is_recorded_as_incomplete(main_run, monkeypatch):
    import agent.run

    async def interrupted(question, settings, **kwargs):
        with question_span("invoke_agent", "agent", question):
            raise KeyboardInterrupt

    run = main_run(langfuse=Langfuse())
    monkeypatch.setattr(agent.run, "run_question", interrupted)
    with pytest.raises(KeyboardInterrupt):
        run("--langfuse")
    assert run.record()["experiment_complete"] is False


@pytest.mark.parametrize(("faults", "complete"), [("1,2", False), ("1", True)])
def test_a_failed_cleanup_is_incomplete_only_if_cases_were_left_out(
    main_run, spans, monkeypatch, faults, complete
):
    import evals.agent_eval as agent_eval

    monkeypatch.setattr(agent_eval, "_clear", lambda *args: ["the fault did not clear"])
    run = main_run(langfuse=Langfuse())
    assert agent_eval.main(["--faults", faults, "--repeats", "1", "--langfuse"]) == 1
    assert len(run.record()["records"]) == 3
    assert run.record()["experiment_complete"] is complete


SERVERS = (
    types.SimpleNamespace(name="telemetry", transport="http"),
    types.SimpleNamespace(name="runbook_search", transport="stdio"),
)


def test_a_server_over_http_exits_2_before_the_stack_is_touched(main_run, capsys):
    run = main_run(langfuse=Langfuse(), servers=SERVERS)
    assert run("--langfuse") == 2
    assert "telemetry" in capsys.readouterr().err
    assert run.stack is None and not run.run_envs


@pytest.mark.parametrize("argv", [(), ("--langfuse", "--baseline")])
def test_a_server_over_http_is_fine_when_unused_or_without_the_flag(main_run, argv):
    run = main_run(langfuse=Langfuse(), servers=SERVERS)
    assert run(*argv) == 0


def test_the_record_is_on_disk_as_incomplete_if_finish_is_interrupted(main_run, monkeypatch):
    def interrupted(self, *args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(Experiment, "finish", interrupted)
    run = main_run(langfuse=Langfuse())
    with pytest.raises(KeyboardInterrupt):
        run("--langfuse")
    assert run.record()["experiment_complete"] is False
    assert run.closed == 1


def test_a_closing_api_that_raises_is_a_warning_and_does_not_skip_the_flush(
    main_run, monkeypatch, capsys
):
    import evals.experiment as experiment

    run = main_run(langfuse=Langfuse())
    events = []

    def broken(api):
        events.append("close")
        raise RuntimeError(f"close failed at {HOST}")

    monkeypatch.setattr(LangfuseApi, "close", broken)
    monkeypatch.setattr(experiment, "flush_tracing", lambda timeout: events.append("flush") or True)
    assert run("--langfuse") == 0
    assert events[-2:] == ["close", "flush"]
    err = capsys.readouterr().err
    assert "warning: langfuse: " in err and "RuntimeError" in err
    assert HOST not in err and "close failed" not in err


@pytest.mark.parametrize(
    "after", [httpx.ConnectError("down"), 401, 500], ids=["down", "401", "500"]
)
def test_langfuse_failing_after_the_access_check_changes_no_exit_code_and_leaks_nothing(
    main_run, spans, capsys, after
):
    run = main_run(langfuse=Langfuse(after=after))
    assert run("--langfuse") == 0
    captured = capsys.readouterr()
    assert "incomplete in Langfuse" in captured.out
    assert run.record()["experiment_complete"] is False
    for text in (captured.out, captured.err):
        assert HOST not in text and KEY not in text
    assert HOST not in json.dumps(run.record()) and KEY not in json.dumps(run.record())


FEEDBACK_ROW = {
    "id": "fb-1",
    "fault": "slow_query",
    "question": "checkout is slow again",
    "expect_tools": ["search_runbooks", "list_services"],
    "expect_diagnosis": "cause",
    "expect_evidence": ["latency"],
}


def test_feedback_runs_only_those_cases_prints_one_line_each_and_no_verdict(
    main_run, monkeypatch, capsys
):
    import evals.agent_eval as agent_eval

    case = AgentCase.model_validate(FEEDBACK_ROW)
    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", lambda: [case])
    run = main_run()
    assert agent_eval.main(["--feedback", "--repeats", "1"]) == 0
    out = capsys.readouterr().out
    assert "fb-1" in out and "milestone" not in out and "reported, not gated" in out
    [file] = list(run.runs.glob("agent-*.json"))
    assert file.name.endswith("-feedback.json")
    record = json.loads(file.read_text())
    assert record["feedback"] is True and record["case_ids"] == ["fb-1"]
    assert [r["case_id"] for r in record["records"]] == ["fb-1"]


def test_a_run_without_the_flag_has_no_feedback_keys(main_run):
    run = main_run()
    assert run() == 0
    assert "feedback" not in run.record() and "case_ids" not in run.record()
    assert not next(run.runs.glob("agent-*.json")).name.endswith("-feedback.json")


@pytest.mark.parametrize("extra", [["--faults", "1"], ["--baseline"]])
def test_feedback_with_faults_or_baseline_is_a_usage_error(extra):
    from evals.agent_eval import main

    with pytest.raises(SystemExit) as e:
        main(["--feedback", *extra])
    assert e.value.code == 2


def test_feedback_without_cases_exits_2_before_the_stack(main_run, monkeypatch, capsys):
    import evals.agent_eval as agent_eval

    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", lambda: [])
    run = main_run()
    assert agent_eval.main(["--feedback"]) == 2
    assert "no feedback cases" in capsys.readouterr().err
    assert run.stack is None and run.model_calls == 0


def test_a_broken_feedback_file_exits_2_without_a_traceback(main_run, monkeypatch, capsys):
    import evals.agent_eval as agent_eval

    def broken():
        raise ValueError("agent_feedback_cases.jsonl line 3: not valid JSON")

    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", broken)
    run = main_run()
    assert agent_eval.main(["--feedback"]) == 2
    err = capsys.readouterr().err
    assert "line 3" in err and "Traceback" not in err
    assert run.stack is None and run.model_calls == 0


def test_feedback_experiment_set_is_named_feedback(main_run, spans, monkeypatch):
    import evals.agent_eval as agent_eval
    from evals.agent_cases import AgentCase

    case = AgentCase.model_validate(FEEDBACK_ROW)
    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", lambda: [case])
    run = main_run(langfuse=Langfuse())
    assert agent_eval.main(["--feedback", "--repeats", "1", "--langfuse"]) == 0
    assert run.record()["experiment"].startswith("agent-feedback-")


def test_feedback_works_with_cases_and_only_those_run(main_run, monkeypatch):
    import evals.agent_eval as agent_eval

    one = AgentCase.model_validate(FEEDBACK_ROW)
    two = AgentCase.model_validate({**FEEDBACK_ROW, "id": "fb-2"})
    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", lambda: [one, two])
    run = main_run()
    assert agent_eval.main(["--feedback", "--cases", "fb-2", "--repeats", "1"]) == 0
    assert [r["case_id"] for r in run.record()["records"]] == ["fb-2"]


def test_a_stopped_feedback_run_is_incomplete(main_run, monkeypatch):
    import agent.run
    import evals.agent_eval as agent_eval

    async def interrupted(question, settings, **kwargs):
        with question_span("invoke_agent", "agent", question):
            raise KeyboardInterrupt

    case = AgentCase.model_validate(FEEDBACK_ROW)
    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", lambda: [case])
    run = main_run(langfuse=Langfuse())
    monkeypatch.setattr(agent.run, "run_question", interrupted)
    with pytest.raises(KeyboardInterrupt):
        agent_eval.main(["--feedback", "--repeats", "1", "--langfuse"])
    assert run.record()["experiment_complete"] is False


def test_an_ordinary_run_does_not_read_the_feedback_file(main_run, monkeypatch):
    import evals.agent_eval as agent_eval

    def never():
        raise AssertionError("the feedback file was read")

    monkeypatch.setattr(agent_eval, "load_agent_feedback_cases", never)
    run = main_run()
    assert run() == 0


def test_an_error_in_the_main_dataset_is_not_reported_as_a_feedback_error(main_run, monkeypatch):
    import evals.agent_eval as agent_eval

    def broken():
        raise ValueError("main dataset")

    monkeypatch.setattr(agent_eval, "load_agent_cases", broken)
    main_run()
    with pytest.raises(ValueError, match="main dataset"):
        agent_eval.main([])


def test_a_broken_file_on_disk_exits_2_without_a_traceback(main_run, monkeypatch, tmp_path, capsys):
    import evals.agent_cases as agent_cases
    import evals.agent_eval as agent_eval

    bad = tmp_path / "agent_feedback_cases.jsonl"
    bad.write_text("{broken SENTINEL\n")
    monkeypatch.setattr(
        agent_eval, "load_agent_feedback_cases", lambda: agent_cases.load_agent_feedback_cases(bad)
    )
    run = main_run()
    assert agent_eval.main(["--feedback"]) == 2
    err = capsys.readouterr().err
    assert "line 1" in err and "SENTINEL" not in err and "Traceback" not in err
    assert run.stack is None and run.model_calls == 0


def test_a_run_record_holds_its_usage_and_cost():
    result = good_result()
    result.usage = {"mini": Usage(3, 1_000_000, 0, 0)}
    records = run_eval(
        cases_for("slow_query", per=1),
        1,
        faults=FAULTS,
        stack=Env(),
        set_load=lambda profile: None,
        settle=lambda fault: True,
        run_one=lambda case: result,
        judge=lambda case, text: Verdict(reason="r", correct=True),
        clear_wait=lambda fault: True,
        prices={"mini": ModelPrice(input=0.4)},
    )
    assert records[0].cost["billed_usd"] == pytest.approx(0.4)
    assert records[0].usage["mini"]["calls"] == 3


def test_a_run_without_usage_has_no_cost():
    [record] = Env().run(cases_for("slow_query", per=1), repeats=1)
    assert record.usage is None and record.cost is None


def test_the_run_record_says_what_its_cost_leaves_out(main_run):
    run = main_run()
    run()
    record = run.record()
    assert "embedding" in record["cost_leaves_out"][0]
    assert record["judge_totals"]["usage"] == {}


def test_a_run_without_the_shield_is_a_case_error_and_never_a_score():
    def unguarded(case):
        result = good_result()
        result.guard_unavailable = True
        return result

    env = Env(run_one=unguarded)
    [record] = env.run(cases_for("slow_query", per=1), repeats=1)
    assert record.error == "ShieldError" and not record.passed and not record.diagnosis_ok
    assert not [e for e in env.log if e[0] == "judge"]
    # The run was billed all the same.
    assert record.model_calls == good_result().model_calls


def test_records_from_before_the_guards_still_load():
    from evals.agent_report import format_report, load_records

    paths = sorted(Path("evals/runs").glob("agent-*.json"))
    assert paths
    for path in paths:
        records, repeats = load_records(path)
        assert records and format_report(records, repeats)
        # Not known, which is not the same as none.
        assert all(r.guard_events is None for r in records)


def test_a_missing_shield_variable_exits_2_before_any_fault_or_model_call(
    main_run, monkeypatch, capsys
):
    monkeypatch.setenv("CONTENT_SAFETY_ENDPOINT", "https://cs.example.com")
    monkeypatch.delenv("CONTENT_SAFETY_API_KEY", raising=False)
    run = main_run(guardrails=GuardrailSettings(telemetry=True))
    assert run() == 2
    err = capsys.readouterr().err
    assert err == "agent eval not run: missing environment variable CONTENT_SAFETY_API_KEY\n"
    assert run.stack is None and run.model_calls == 0 and not run.run_envs
    assert not run.runs.exists()


def test_the_record_says_which_guards_were_on(main_run, monkeypatch, capsys):
    monkeypatch.delenv("CONTENT_SAFETY_ENDPOINT", raising=False)
    run = main_run(guardrails=GuardrailSettings(rules=True))
    assert run() == 0
    assert run.record()["guards"] == {
        "question": False,
        "runbooks": False,
        "telemetry": False,
        "rules": True,
    }


@pytest.mark.parametrize("unavailable", [False, True])
def test_the_run_record_keeps_the_guard_events(tmp_path, unavailable):
    from evals.agent_eval import write_record
    from evals.agent_report import load_records

    def with_events(case):
        result = good_result()
        result.guard_events, result.guard_unavailable = ("shield",), unavailable
        return result

    records = Env(run_one=with_events).run(cases_for("slow_query", per=1), repeats=1)
    path = write_record(records, {"repeats": 1}, False, tmp_path, NOW)
    [saved] = json.loads(path.read_text())["records"]
    assert saved["guard_events"] == ["shield"]
    assert load_records(path)[0][0].guard_events == ["shield"]
