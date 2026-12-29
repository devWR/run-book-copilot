import pytest

from agent.models import Step
from evals.agent_scoring import (
    case_passes,
    evidence_found,
    fault_results,
    milestone_met,
    tool_choice,
    valid_telemetry_citations,
)
from rag.models import CheckedAnswer, Citation


def step(tool, server, *, error=False, skipped=False, cite=None, n=1, prefetched=False):
    return Step(n, tool, server, "h", 10, error, skipped, cite, prefetched=prefetched)


def checked(*cites: str, answerable=True) -> CheckedAnswer:
    return CheckedAnswer(
        answerable=answerable,
        answer="a",
        citations=[Citation(chunk_id=c, quote="q") for c in cites],
        refusal_reason=None if answerable else "no_valid_citation",
    )


def test_tool_choice_counts_expected_tools_and_both_servers():
    steps = [step("search_runbooks", "runbook_search"), step("query_metrics", "telemetry")]
    score = tool_choice(steps, ["search_runbooks", "query_metrics", "get_trace", "list_services"])
    assert score.fraction == 0.5 and score.both_servers and score.errored == 0


def test_tool_choice_without_a_runbook_call_is_not_both_servers():
    score = tool_choice([step("query_metrics", "telemetry")], ["query_metrics"])
    assert score.fraction == 1.0 and not score.both_servers


def test_tool_choice_ignores_skipped_calls():
    steps = [step("get_trace", "telemetry", skipped=True)]
    assert tool_choice(steps, ["get_trace"]).fraction == 0.0


def test_errored_calls_are_counted():
    steps = [step("query_metrics", "telemetry", error=True), step("search_logs", "telemetry")]
    assert tool_choice(steps, ["query_metrics"]).errored == 1


def test_evidence_found_only_from_cited_telemetry_results():
    evidence = {
        "query_metrics#1": "pending_requests rose to 12",
        "search_logs#2": "waiting for a database connection",
        "runbooks/a.md#0": "pending_requests means exhaustion",
    }
    answer = checked("query_metrics#1", "runbooks/a.md#0")
    expect = ["pending_requests", "waiting for a database connection"]
    # the log result holds an expected string but was not cited; the runbook chunk is not telemetry
    assert evidence_found(answer, evidence, expect) == 0.5


def test_evidence_found_is_case_insensitive_and_zero_without_telemetry_citation():
    evidence = {"query_metrics#1": "MemoryError seen"}
    assert evidence_found(checked("query_metrics#1"), evidence, ["memoryerror"]) == 1.0
    assert evidence_found(checked("runbooks/a.md#0"), evidence, ["memoryerror"]) == 0.0


def test_valid_telemetry_citations_ignores_runbook_chunks():
    evidence = {"query_metrics#1": "rate rose", "get_trace#3": "span list"}
    answer = checked("query_metrics#1", "runbooks/a.md#0", "get_trace#3")
    assert valid_telemetry_citations(answer, evidence) == 2


def test_case_needs_a_telemetry_citation_even_if_diagnosis_is_right():
    evidence = {"query_metrics#1": "rate rose"}
    assert case_passes(True, checked("query_metrics#1"), evidence)
    assert not case_passes(True, checked("runbooks/a.md#0"), evidence)
    assert not case_passes(False, checked("query_metrics#1"), evidence)


EMPTY_RESULTS = [
    "no data: the query returned no series",
    "no log lines matched the query",
    "no traces matched the query",
    "no services found",
]


@pytest.mark.parametrize("text", EMPTY_RESULTS)
def test_an_empty_result_is_not_evidence_for_a_cause(text):
    answer = checked("query_metrics#1")
    assert valid_telemetry_citations(answer, {"query_metrics#1": text}) == 0
    assert not case_passes(True, answer, {"query_metrics#1": text})
    # an expected string that happens to sit in the empty-result text must not score
    assert evidence_found(answer, {"query_metrics#1": text}, ["no", "matched"]) == 0.0


def test_empty_results_do_not_count_when_a_real_result_is_also_cited():
    evidence = {
        "query_metrics#1": "no data: the query returned no series",
        "search_logs#2": "MemoryError",
    }
    answer = checked("query_metrics#1", "search_logs#2")
    assert valid_telemetry_citations(answer, evidence) == 1
    assert evidence_found(answer, evidence, ["MemoryError"]) == 1.0


def test_case_with_a_missing_repeat_does_not_pass():
    results = {("f", "c1"): [True, True], ("f", "c2"): [True], ("f", "c3"): [True, True]}
    assert fault_results(results, repeats=2) == {"f": True}  # c1 and c3 pass
    results[("f", "c3")] = [True, False]
    assert fault_results(results, repeats=2) == {"f": False}


def test_fault_passes_with_two_of_three_cases():
    results = {("f", "a"): [True, True], ("f", "b"): [True, True], ("f", "c"): [False, False]}
    assert fault_results(results, repeats=2)["f"] is True


def test_milestone_needs_three_faults_each_with_two_cases_passing_both_repeats():
    assert not milestone_met({"a": True, "b": True, "c": False, "d": False, "e": False})
    assert milestone_met({"a": True, "b": True, "c": True, "d": False, "e": False})
    one_case = {("x", "a"): [True, True], ("x", "b"): [False, True], ("x", "c"): [True, False]}
    assert fault_results(one_case, repeats=2) == {"x": False}


def test_prefetched_calls_give_no_credit_for_choosing_tools():
    first = [
        step("list_services", "telemetry", prefetched=True),
        step("search_runbooks", "runbook_search", prefetched=True),
    ]
    expect = ["list_services", "search_runbooks", "query_metrics", "get_trace"]
    idle = tool_choice(first, expect)
    assert idle.fraction == 0.0 and not idle.both_servers
    used = tool_choice([*first, step("query_metrics", "telemetry")], expect)
    assert used.fraction == 0.5 and used.both_servers
