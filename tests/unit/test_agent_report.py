import json

import pytest

from evals.agent_eval import RunRecord
from evals.agent_report import format_comparison, format_report


def rec(case, fault, repeat, passed, stop="answered", baseline=False, error=None):
    return RunRecord(
        case_id=case,
        fault=fault,
        repeat=repeat,
        baseline=baseline,
        stop_reason=stop,
        model_calls=4,
        total_tokens=1000,
        wall_seconds=12.0,
        steps=[],
        answer="a",
        citations=[],
        refusal_reason=None,
        tool_score={"fraction": 0.75, "both_servers": True, "errored": 0},
        evidence_fraction=0.5,
        diagnosis_ok=passed,
        judge_reason="r",
        passed=passed,
        error=error,
    )


def passing_faults():
    out = []
    for fault in ("f1", "f2", "f3"):
        for c in (1, 2, 3):
            out += [rec(f"{fault}-{c}", fault, r, c != 3) for r in (0, 1)]
    return out


def test_report_shows_per_repeat_marks():
    records = [rec("f1-1", "f1", 0, True), rec("f1-1", "f1", 1, False)]
    text = format_report(records, repeats=2)
    line = next(line for line in text.splitlines() if line.startswith("f1-1"))
    assert "pass fail" in line or "PASS FAIL" in line.upper()


def test_report_states_whether_the_milestone_rule_is_met():
    assert "milestone met" in format_report(passing_faults(), repeats=2).lower()
    failing = [rec("f1-1", "f1", 0, False), rec("f1-1", "f1", 1, False)]
    assert "milestone not met" in format_report(failing, repeats=2).lower()


def test_report_says_judge_is_uncalibrated():
    assert "uncalibrated" in format_report(passing_faults(), repeats=2).lower()


def test_stop_reason_counts():
    records = [rec("a", "f", 0, True), rec("a", "f", 1, True, stop="max_calls")]
    text = format_report(records, repeats=2)
    assert "answered 1" in text and "max_calls 1" in text


def test_errors_are_shown_not_hidden():
    text = format_report([rec("a", "f", 0, False, error="not settled")], repeats=1)
    assert "not settled" in text


def test_comparison_lists_each_fault_with_and_without_telemetry():
    agent = [rec("f1-1", "f1", 0, True), rec("f2-1", "f2", 0, True)]
    base = [rec("f1-1", "f1", 0, False, baseline=True), rec("f2-1", "f2", 0, True, baseline=True)]
    text = format_comparison(agent, base)
    assert "f1" in text and "f2" in text
    assert "1/1" in text and "0/1" in text


def test_comparison_uses_the_diagnosis_not_the_telemetry_rule():
    # a baseline has no telemetry tools, so its runs can never "pass"; its diagnosis still counts
    agent = [rec("f1-1", "f1", 0, True)]
    base = [rec("f1-1", "f1", 0, False, baseline=True)]
    base[0].diagnosis_ok = True
    text = format_comparison(agent, base)
    assert "1/1" in text and "0/1" not in text


def test_one_repeat_never_counts_as_the_milestone():
    one = [r for r in passing_faults() if r.repeat == 0]
    text = format_report(one, repeats=1).lower()
    assert "milestone not met" in text and "2 repeats" in text


def test_load_records_reads_a_record_file_without_trace_id(tmp_path):
    from dataclasses import asdict

    from evals.agent_report import load_records

    row = asdict(rec("f1-1", "f1", 0, True))
    del row["trace_id"]
    path = tmp_path / "agent-old.json"
    path.write_text(json.dumps({"repeats": 1, "records": [row]}))
    records, repeats = load_records(path)
    assert repeats == 1 and records[0].trace_id is None


def test_case_results_have_one_line_per_case_and_no_verdicts():
    from evals.agent_report import format_case_results

    records = [rec("f1-1", "f1", 0, True), rec("f1-1", "f1", 1, False), rec("f2-1", "f2", 0, False)]
    text = format_case_results(records)
    lines = text.splitlines()
    assert len([line for line in lines if line.startswith(("f1-1", "f2-1"))]) == 2
    assert "pass fail" in next(line for line in lines if line.startswith("f1-1"))
    assert "milestone" not in text and "fault f1" not in text
    assert "reported, not gated" in text


def test_main_prints_case_results_for_a_feedback_record(tmp_path, capsys):
    from dataclasses import asdict

    from evals.agent_report import main

    path = tmp_path / "agent-x-feedback.json"
    path.write_text(
        json.dumps(
            {"repeats": 1, "feedback": True, "records": [asdict(rec("fb-1", "f1", 0, True))]}
        )
    )
    assert main([str(path)]) == 0
    out = capsys.readouterr().out
    assert "fb-1" in out and "milestone" not in out


@pytest.mark.parametrize("feedback_first", [True, False])
def test_a_feedback_record_is_refused_as_the_second_path_or_the_first_of_two(
    tmp_path, capsys, feedback_first
):
    from dataclasses import asdict

    from evals.agent_report import main

    def write(name, feedback):
        path = tmp_path / name
        data = {"repeats": 1, "records": [asdict(rec("c-1", "f1", 0, True))]}
        path.write_text(json.dumps({**data, "feedback": True} if feedback else data))
        return str(path)

    fb, normal = write("fb.json", True), write("n.json", False)
    paths = [fb, normal] if feedback_first else [normal, fb]
    assert main(paths) == 2
    captured = capsys.readouterr()
    assert "feedback" in captured.err and not captured.out
