import json

import pytest

from adapters.azure.llm_client import CallLimitExceeded
from agent.models import AgentResult, Step
from demo_system.ground_truth import load_faults
from evals.agent_cases import AgentCase, load_agent_cases
from evals.agent_eval import EvalCleanupError, corpus_version, run_eval
from evals.judge import Verdict
from rag.models import CheckedAnswer, Citation

FAULTS = {f.switch: f for f in load_faults()}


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

    def run(self, cases, repeats=2, sink=None, baseline=False):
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
    path = write_record(records, {"prompt_version": "abcd1234", "repeats": 1}, False, tmp_path)
    text = path.read_text()
    data = json.loads(text)
    assert data["prompt_version"] == "abcd1234" and len(data["records"]) == 1
    assert path.name.startswith("agent-") and "baseline" not in path.name
    for value in full_env.values():
        assert value not in text
    baseline = write_record(records, {}, True, tmp_path)
    assert baseline.name.endswith("-baseline.json")


def test_judge_failure_is_a_failed_run_not_a_lost_eval():
    env = Env()

    def bad_judge(case, text):
        raise RuntimeError("429 for https://oai.example.com")

    env.judge = bad_judge
    records = env.run(cases_for("slow_query", per=1), repeats=1)
    assert records[0].error == "RuntimeError" and not records[0].passed
    assert "oai.example.com" not in json.dumps(records[0].__dict__, default=str)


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
        repeats=2,
        baseline=False,
    )
    assert meta["judge_prompt_version"] == prompt_version("judge prompt")
    assert meta["prompt_version"] == prompt_version("agent prompt")
