import json

import pytest

from demo_system.ground_truth import load_faults
from evals.agent_cases import TOOLS, AgentCase, load_agent_cases

# Words that name the mechanism of each fault; a question with one of them tells the agent
# the answer instead of the symptom.
BANNED = {
    "slow_handler": ["handler", "sleep", "inject", "added latency"],
    "payment_errors": ["payment", "retry", "random"],
    "slow_query": ["query", "database", "index"],
    "fraud_cache_leak": ["leak", "memory", "cache", "oom", "fraud"],
    "connection_hold": ["pool", "connection", "exhaust"],
}

CASES = load_agent_cases()


def test_dataset_has_three_cases_per_fault():
    assert len(CASES) == 15
    for fault in load_faults():
        assert len([c for c in CASES if c.fault == fault.switch]) == 3
    assert len({c.id for c in CASES}) == 15


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_question_never_names_the_fault(case):
    q = case.question.lower()
    assert case.fault not in q and case.fault.replace("_", " ") not in q
    for word in BANNED[case.fault]:
        assert word not in q, f"{case.id} leaks {word!r}"


@pytest.mark.parametrize("case", CASES, ids=lambda c: c.id)
def test_every_case_expects_both_servers_and_some_evidence(case):
    assert "search_runbooks" in case.expect_tools and "list_services" in case.expect_tools
    assert case.expect_evidence and all(e.strip() for e in case.expect_evidence)
    assert set(case.expect_tools) <= TOOLS


def _case(**overrides):
    base = dict(
        id="x",
        fault="slow_query",
        question="q",
        expect_tools=("search_runbooks",),
        expect_diagnosis="d",
        expect_evidence=("e",),
    )
    return AgentCase(**{**base, **overrides})


def test_unknown_tool_name_in_expect_tools_rejected():
    with pytest.raises(ValueError, match="tool"):
        _case(expect_tools=("drop_tables",))


def test_blank_evidence_entry_rejected():
    with pytest.raises(ValueError, match="evidence"):
        _case(expect_evidence=("  ",))


def test_loader_rejects_wrong_case_count(tmp_path):
    lines = [json.dumps(_case(id=f"c{i}").model_dump()) for i in range(3)]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(lines))
    with pytest.raises(ValueError, match="15"):
        load_agent_cases(path)


def test_loader_rejects_question_naming_the_fault(tmp_path):
    rows = [
        {
            **_case(id=f"{f.switch}-{i}", fault=f.switch).model_dump(),
            "question": "why is slow_query happening",
        }
        for f in load_faults()
        for i in range(3)
    ]
    path = tmp_path / "cases.jsonl"
    path.write_text("\n".join(json.dumps(r) for r in rows))
    with pytest.raises(ValueError, match="names the fault"):
        load_agent_cases(path)


def _row(**overrides):
    row = {
        "id": "fb-1",
        "fault": "slow_query",
        "question": "checkout is slow again",
        "expect_tools": ["search_runbooks", "list_services"],
        "expect_diagnosis": "cause",
        "expect_evidence": ["latency"],
        "source_trace_id": "abc123",
        "added_on": "2026-12-29",
    }
    row.update(overrides)
    return row


def _write(tmp_path, *rows):
    path = tmp_path / "f.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_a_feedback_file_with_one_case_loads_without_the_three_per_fault_rule(tmp_path):
    from evals.agent_cases import load_agent_feedback_cases

    [case] = load_agent_feedback_cases(_write(tmp_path, _row()))
    assert case.source_trace_id == "abc123" and str(case.added_on) == "2026-12-29"


def test_a_missing_feedback_file_gives_no_cases(tmp_path):
    from evals.agent_cases import load_agent_feedback_cases

    assert load_agent_feedback_cases(tmp_path / "none.jsonl") == []


def test_duplicate_ids_and_unknown_faults_are_refused(tmp_path):
    from evals.agent_cases import load_agent_feedback_cases

    with pytest.raises(ValueError, match="unique"):
        load_agent_feedback_cases(_write(tmp_path, _row(), _row()))
    with pytest.raises(ValueError, match="unknown fault"):
        load_agent_feedback_cases(_write(tmp_path, _row(fault="made_up")))


def test_a_broken_line_names_the_line_and_not_its_content(tmp_path):
    from evals.agent_cases import load_agent_feedback_cases

    path = tmp_path / "f.jsonl"
    path.write_text("{oops SECRET\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1") as info:
        load_agent_feedback_cases(path)
    assert "SECRET" not in str(info.value)


def test_a_feedback_question_that_names_the_fault_is_refused(tmp_path):
    from evals.agent_cases import load_agent_feedback_cases

    with pytest.raises(ValueError, match="line 1"):
        load_agent_feedback_cases(_write(tmp_path, _row(question="is it a slow query?")))


SENTINEL = "SENTINEL-9f3a"


@pytest.mark.parametrize(
    ("row", "text"),
    [
        (_row(fault=SENTINEL), "unknown fault"),
        (_row(expect_tools=[SENTINEL]), "expect_tools"),
        (_row(expect_evidence=[" "]), "expect_evidence"),
        (_row(id=SENTINEL, question="is it a slow query?"), "case rules"),
        (_row(**{SENTINEL: 1}), "unknown field"),
    ],
)
def test_loader_errors_never_hold_values_from_the_file(tmp_path, row, text):
    from evals.agent_cases import load_agent_feedback_cases

    with pytest.raises(ValueError, match="line 1") as info:
        load_agent_feedback_cases(_write(tmp_path, row))
    assert SENTINEL not in str(info.value) and text in str(info.value)


def test_a_duplicate_id_names_the_line_and_not_the_id(tmp_path):
    from evals.agent_cases import load_agent_feedback_cases

    with pytest.raises(ValueError, match="line 2") as info:
        load_agent_feedback_cases(_write(tmp_path, _row(id=SENTINEL), _row(id=SENTINEL)))
    assert SENTINEL not in str(info.value)
