import httpx
import pytest

from demo_system.ground_truth import load_faults
from demo_system.stack import set_load_profile
from demo_system.verify import (
    CLEARS,
    PRESENT,
    Rule,
    check_rule_coverage,
    failures,
    main,
    measure,
    run_fault_check,
)


class FakeStack:
    def __init__(self, values=None):
        self.values = values or {}
        self.calls = []
        self.faults = []

    def promql(self, query):
        self.calls.append(("promql", query))
        return self.values.get(query, 0.0)

    def logql(self, query, window_seconds):
        self.calls.append(("logql", query))
        return int(self.values.get(query, 0))

    def traceql(self, query, window_seconds):
        self.calls.append(("traceql", query))
        return int(self.values.get(query, 0))

    def set_fault(self, service, name):
        self.faults.append((service, name))


def test_every_fault_has_rules_for_signals_it_actually_names():
    assert check_rule_coverage(load_faults()) == []


def test_coverage_check_reports_a_fault_without_rules_and_a_rule_for_a_missing_signal():
    import dataclasses

    fault = load_faults()[0]
    orphan = dataclasses.replace(fault, id=99)
    assert any("99" in p for p in check_rule_coverage([orphan]))
    PRESENT[98] = CLEARS[98] = [Rule("nonexistent", "gt", 1)]
    try:
        assert any(
            "nonexistent" in p for p in check_rule_coverage([dataclasses.replace(fault, id=98)])
        )
    finally:
        del PRESENT[98], CLEARS[98]


def test_no_data_fails_a_rule_unless_it_says_no_data_is_fine():
    nan = float("nan")
    assert failures({"a": nan}, [Rule("a", "lt", 5.0)]) == ["a: no data"]
    assert failures({"a": nan}, [Rule("a", "lt", 5.0, no_data_ok=True)]) == []
    assert failures({"a": nan, "b": 1.0}, [Rule("b", "ge_signal", "a")]) == ["b: no data for a"]


def test_the_5xx_clear_rule_accepts_no_data_because_a_healthy_service_has_no_5xx_series():
    assert all(r.no_data_ok for r in CLEARS[2])


def test_the_default_clear_timeout_outlasts_the_five_minute_rate_window():
    import demo_system.verify as v

    assert v.DEFAULT_CLEAR_TIMEOUT > 300


def test_measure_uses_the_query_kind_of_each_signal():
    fault = load_faults()[1]
    stack = FakeStack()
    measure(stack, fault, window_seconds=60)
    assert {kind for kind, _ in stack.calls} == {"promql", "logql"}
    assert len(stack.calls) == len(fault.proving_signals)


def test_failures_lists_the_rules_that_do_not_hold():
    rules = [Rule("a", "gt", 1.0), Rule("b", "lt", 5.0), Rule("c", "ge_signal", "d")]
    values = {"a": 2.0, "b": 9.0, "c": 3.0, "d": 3.0}
    assert failures(values, rules) == ["b: 9.0 is not < 5.0"]


def test_ge_signal_compares_two_measured_values():
    rule = [Rule("used", "ge_signal", "max")]
    assert failures({"used": 10.0, "max": 10.0}, rule) == []
    assert failures({"used": 9.0, "max": 10.0}, rule)


def test_lt_signal_compares_two_measured_values():
    rule = [Rule("used", "lt_signal", "max")]
    assert failures({"used": 4.0, "max": 10.0}, rule) == []
    assert failures({"used": 10.0, "max": 10.0}, rule)


def test_a_healthy_stack_fails_every_present_rule():
    for fault in load_faults():
        stack = FakeStack()
        result = run_fault_check(
            stack, fault, present_timeout=0, clear_timeout=0, interval=0, sleep=lambda s: None
        )
        assert not result.present_ok, fault.id


def test_a_faulty_stack_that_recovers_passes():
    fault = load_faults()[2]
    by_name = {s.name: s.query for s in fault.proving_signals}
    state = {"on": False}

    class Stack(FakeStack):
        def _v(self, query):
            for rule in (PRESENT if state["on"] else CLEARS)[fault.id]:
                if by_name[rule.signal] == query:
                    return rule.value + 1 if rule.op == "gt" else rule.value - 1
            return 0.0

        promql = lambda self, q: self._v(q)  # noqa: E731
        logql = lambda self, q, window_seconds: self._v(q)  # noqa: E731
        traceql = lambda self, q, window_seconds: self._v(q)  # noqa: E731

        def set_fault(self, service, name):
            state["on"] = name is not None
            super().set_fault(service, name)

    stack = Stack()
    result = run_fault_check(
        stack, fault, present_timeout=0, clear_timeout=0, interval=0, sleep=lambda s: None
    )
    assert result.present_ok and result.cleared_ok
    assert stack.faults == [("orders", "slow_query"), ("orders", None)]


def test_the_fault_is_cleared_even_when_the_signal_never_shows():
    fault = load_faults()[0]
    stack = FakeStack()
    run_fault_check(
        stack, fault, present_timeout=0, clear_timeout=0, interval=0, sleep=lambda s: None
    )
    assert stack.faults[-1] == ("orders", None)


def test_set_load_profile_runs_compose_with_the_profile_in_the_environment():
    seen = {}

    def runner(command, env, check):
        seen.update(command=command, env=env, check=check)

    set_load_profile("peak", runner=runner, base_env={"PATH": "/bin"})
    assert seen["env"]["LOADGEN_PROFILE"] == "peak"
    assert seen["env"]["PATH"] == "/bin"
    assert seen["command"][:2] == ["docker", "compose"]
    assert seen["command"][-1] == "loadgen"
    assert seen["check"] is True


def test_set_load_profile_rejects_an_unknown_profile():
    with pytest.raises(ValueError):
        set_load_profile("huge", runner=lambda *a, **k: None, base_env={})


def test_the_memory_rule_demands_real_growth_not_just_any_growth():
    rule = next(r for r in PRESENT[4] if r.signal == "payments memory grows")
    assert rule.op == "gt" and rule.value >= 50_000


def test_logs_and_traces_are_counted_only_since_the_fault_was_switched_on():
    fault = load_faults()[2]
    windows = []
    now = {"t": 1000.0}

    class Stack(FakeStack):
        def logql(self, query, window_seconds):
            if self.faults:
                windows.append(window_seconds)
            return 0

    def sleep(seconds):
        now["t"] += 30

    run_fault_check(
        Stack(),
        fault,
        present_timeout=100,
        clear_timeout=0,
        interval=30,
        sleep=sleep,
        clock=lambda: now["t"],
    )
    assert windows
    assert windows[0] < 30 and max(windows) <= 120
    assert windows == sorted(windows)


def test_a_stack_that_is_not_quiet_before_the_fault_is_reported_and_left_alone():
    fault = load_faults()[2]
    by_name = {s.name: s.query for s in fault.proving_signals}
    busy = by_name["database query p95"]
    stack = FakeStack({busy: 9.0})
    result = run_fault_check(
        stack, fault, present_timeout=0, clear_timeout=0, interval=0, sleep=lambda s: None
    )
    assert not result.present_ok
    assert any(p.startswith("before:") for p in result.problems)
    assert stack.faults == []


def test_a_transport_error_fails_that_fault_and_the_run_continues(monkeypatch, capsys):
    monkeypatch.setenv("FAULT_ADMIN_TOKEN", "t")
    loads, cleared = [], []

    class Boom(FakeStack):
        def __init__(self, *a, **k):
            super().__init__()

        def set_fault(self, service, name):
            if name is None:
                cleared.append(service)
            else:
                raise httpx.ConnectError("refused")

        def close(self):
            pass

    monkeypatch.setattr("demo_system.verify.StackClient", Boom)
    monkeypatch.setattr("demo_system.verify.set_load_profile", loads.append)
    code = main(["--only", "1", "--only", "2"])
    out = capsys.readouterr().out
    assert code == 1
    assert "fault 1" in out and "fault 2" in out and "FAILED" in out
    assert loads[-1] == "normal"
    assert cleared
