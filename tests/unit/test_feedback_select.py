from datetime import timedelta

import pytest
from feedback_spans import T0

from evals.feedback.select import Picked, is_flagged, normalise_question, pick
from evals.feedback.traces import FeedbackTrace


def trace(n: int = 0, **fields) -> FeedbackTrace:
    values = {
        "trace_id": f"t{n:02}",
        "root_span_id": "r",
        "source": "chat",
        "environment": "dev",
        "started_at": T0 + timedelta(minutes=n),
        "question": f"question {n}",
        "answer": "a",
        "refusal_reason": None,
        "citations": (),
        "stop_reason": None,
        "error": None,
        "evidence": "",
        "tool_calls": (),
        "documents": (),
    }
    return FeedbackTrace(**values | fields)


def picked(traces, **options) -> list[Picked]:
    defaults = {
        "reviewed": set(),
        "known_questions": set(),
        "flagged_max": 10,
        "random_size": 10,
        "random_after": None,
        "seed": 1,
    }
    return pick(traces, **defaults | options)


def test_questions_are_compared_without_case_and_spacing():
    assert normalise_question("  WHY is\n X? ") == normalise_question("why is x?") == "why is x?"


def test_eval_reviewed_and_known_are_skipped():
    traces = [
        trace(1, environment="eval"),
        trace(2),
        trace(3, question="  WHY is X? "),
        trace(4),
    ]
    result = picked(traces, reviewed={"t02"}, known_questions={"why is x?"})
    assert [p.trace_id for p in result] == ["t04"]


@pytest.mark.parametrize(
    ("fields", "flagged"),
    [
        ({}, False),
        ({"stop_reason": "answered"}, False),
        ({"error": "ValueError"}, True),
        ({"refusal_reason": "model_refused"}, True),
        ({"refusal_reason": "invalid_model_output"}, True),
        ({"stop_reason": "max_calls"}, True),
        ({"stop_reason": "model_error"}, True),
    ],
)
def test_what_is_flagged(fields, flagged):
    assert is_flagged(trace(**fields)) is flagged


def test_the_newest_flagged_come_first_up_to_the_limit():
    traces = [trace(n, error="E") for n in range(12)]
    result = picked(traces, random_size=0)
    assert [p.trace_id for p in result] == [f"t{n:02}" for n in range(11, 1, -1)]
    assert all(p.flagged and not p.random for p in result)


def test_the_random_group_is_drawn_from_everything_and_a_trace_appears_once():
    traces = [trace(1, error="E"), trace(2), trace(3)]
    result = picked(traces)
    assert len(result) == 3
    assert {p.trace_id: (p.flagged, p.random) for p in result} == {
        "t01": (True, True),
        "t02": (False, True),
        "t03": (False, True),
    }


def test_a_flagged_trace_above_the_limit_can_still_be_random():
    result = picked([trace(1, error="E"), trace(2, error="E")], flagged_max=1)
    assert [(p.trace_id, p.flagged, p.random) for p in result] == [
        ("t02", True, True),
        ("t01", False, True),
    ]


def test_only_traces_after_the_cutoff_are_random_and_older_ones_can_still_be_flagged():
    traces = [trace(1, error="E"), trace(2), trace(3), trace(4, error="E"), trace(5)]
    result = picked(traces, random_after=trace(3).started_at)
    assert {p.trace_id: (p.flagged, p.random) for p in result} == {
        "t01": (True, False),
        "t04": (True, True),
        "t05": (False, True),
    }


def test_the_seed_decides_the_sample_and_the_input_order_does_not():
    traces = [trace(n) for n in range(40)]
    first = picked(traces, seed=7)
    assert len(first) == 10
    assert picked(list(reversed(traces)), seed=7) == first
    assert picked(traces, seed=8) != first


def test_a_cached_answer_is_skipped_because_its_trace_has_no_evidence():
    traces = [trace(1, cache_hit="similar"), trace(2)]
    assert [p.trace_id for p in picked(traces)] == ["t02"]
