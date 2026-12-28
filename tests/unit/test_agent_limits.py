from agent.limits import RunGuard, args_hash
from core.settings import AgentSettings


def guard(max_calls=8, budget=40000, cap=6000) -> RunGuard:
    return RunGuard(
        AgentSettings(
            max_model_calls=max_calls,
            token_budget=budget,
            max_tool_result_chars=cap,
            connect_timeout_s=5,
        )
    )


def test_tool_calls_allowed_until_one_before_the_limit():
    g = guard(8)
    for _ in range(6):
        g.record_call(1)
    assert g.can_call_with_tools()
    g.record_call(1)
    assert not g.can_call_with_tools()


def test_token_budget_exceeded_after_a_call():
    g = guard(budget=1000)
    g.record_call(600)
    assert not g.over_budget()
    g.record_call(400)
    assert not g.over_budget()  # exactly the budget is not over
    g.record_call(1)
    assert g.over_budget()


def test_repeat_is_skipped_once_then_stops():
    g = guard()
    assert g.check_repeat("q", {"a": 1}) == "new"
    assert g.check_repeat("q", {"a": 1}) == "skip"
    assert g.check_repeat("q", {"a": 1}) == "stop"


def test_repeat_key_ignores_argument_order():
    g = guard()
    assert g.check_repeat("q", {"a": 1, "b": 2}) == "new"
    assert g.check_repeat("q", {"b": 2, "a": 1}) == "skip"
    assert g.check_repeat("q", {"a": 2, "b": 2}) == "new"
    assert g.check_repeat("other", {"a": 1, "b": 2}) == "new"


def test_second_repeat_counts_across_different_calls():
    g = guard()
    for args in ({"a": 1}, {"a": 2}):
        g.check_repeat("q", args)
    assert g.check_repeat("q", {"a": 1}) == "skip"
    assert g.check_repeat("q", {"a": 2}) == "stop"


def test_cap_cuts_and_says_how_much():
    g = guard(cap=6000)
    text = "x" * 10000
    out = g.cap(text)
    assert len(out) <= 6000
    assert "characters left out" in out.splitlines()[-1]
    assert g.cap("short") == "short"


def test_args_hash_is_stable_and_short():
    assert args_hash("q", {"a": 1, "b": 2}) == args_hash("q", {"b": 2, "a": 1})
    assert len(args_hash("q", {})) == 8
