import json

import pytest

from evals.agent_cases import AgentCase
from evals.calibration.label import Label
from evals.calibration.measure import (
    IncompleteLabels,
    MeasurementAlreadyRun,
    run_measure,
)
from evals.calibration.sample import Sample, SampleItem
from evals.judge import Verdict


def item(n, split):
    return SampleItem(
        run="agent-1",
        case_id=f"f-{n}",
        fault="f",
        repeat=1,
        stop_reason="answered",
        answer=f"answer {n}",
        citations=[],
        split=split,
    )


def case(n):
    return AgentCase(
        id=f"f-{n}",
        fault="f",
        question=f"q{n}",
        expect_tools=("search_runbooks",),
        expect_diagnosis=f"d{n}",
        expect_evidence=("x",),
    )


CASES = {f"f-{i}": case(i) for i in range(6)}
SAMPLE = Sample(
    seed=1,
    short=False,
    items=[item(0, "tuning"), item(1, "tuning"), item(2, "tuning"), item(3, "measurement")]
    + [item(4, "measurement"), item(5, "measurement")],
)


def labels(*flags, borderline=()):
    return {
        it.id: Label(id=it.id, correct=flag, borderline=i in borderline, note=f"n{i}")
        for i, (it, flag) in enumerate(zip(SAMPLE.items, flags, strict=True))
    }


def judge_says(verdicts):
    by_answer = {f"answer {i}": v for i, v in enumerate(verdicts)}
    return lambda it, case: Verdict(reason=f"r-{it.answer}", correct=by_answer[it.answer])


def test_run_measure_reports_agreement_and_disagreements(tmp_path):
    human = labels(True, True, False, True, False, False, borderline={2})
    result = run_measure(
        "tuning",
        SAMPLE,
        human,
        judge_says([True, False, False, True, True, True]),
        CASES,
        "abc12345",
        tmp_path,
    )
    assert result.n == 3
    assert result.agreement == pytest.approx(2 / 3)
    assert result.human_correct == 2 and result.human_incorrect == 1
    assert result.confusion == {
        "both_correct": 1,
        "both_incorrect": 1,
        "human_only_correct": 1,
        "judge_only_correct": 0,
    }
    assert result.borderline_n == 1 and result.borderline_agreement == 1.0
    [dis] = result.disagreements
    assert dis["case_id"] == "f-1"
    assert dis["human_correct"] is True and dis["judge_correct"] is False
    assert dis["judge_reason"] == "r-answer 1" and dis["note"] == "n1"
    saved = json.loads(next(tmp_path.glob("tuning-abc12345-*.json")).read_text())
    assert saved["prompt_version"] == "abc12345"


def test_tuning_split_can_be_measured_again(tmp_path):
    human = labels(True, True, True, True, True, True)
    args = ("tuning", SAMPLE, human, judge_says([True] * 6), CASES, "abc12345", tmp_path)
    run_measure(*args)
    run_measure(*args)
    assert len(list(tmp_path.glob("tuning-abc12345-*.json"))) == 2


def test_second_measurement_run_refused_for_same_prompt(tmp_path):
    human = labels(True, True, True, True, False, True)
    args = ("measurement", SAMPLE, human, judge_says([True] * 6), CASES, "abc12345", tmp_path)
    run_measure(*args)
    with pytest.raises(MeasurementAlreadyRun):
        run_measure(*args)
    # a changed prompt is a different version and may be measured once
    run_measure("measurement", SAMPLE, human, judge_says([True] * 6), CASES, "ffff0000", tmp_path)


def test_incomplete_labels_raise_and_write_nothing(tmp_path):
    human = labels(True, True, True, True, True, True)
    del human[SAMPLE.items[3].id]
    with pytest.raises(IncompleteLabels):
        run_measure(
            "measurement", SAMPLE, human, judge_says([True] * 6), CASES, "abc12345", tmp_path
        )
    assert not list(tmp_path.glob("*.json"))


def test_single_class_labels_give_undefined_kappa(tmp_path):
    human = labels(True, True, True, True, True, True)
    result = run_measure(
        "tuning", SAMPLE, human, judge_says([True] * 6), CASES, "abc12345", tmp_path
    )
    assert result.kappa is None


def test_empty_split_raises_a_clear_error(tmp_path):
    from evals.calibration.measure import EmptySplit

    only_measurement = Sample(seed=1, short=True, items=[item(3, "measurement")])
    with pytest.raises(EmptySplit):
        run_measure("tuning", only_measurement, {}, judge_says([]), CASES, "abc12345", tmp_path)
