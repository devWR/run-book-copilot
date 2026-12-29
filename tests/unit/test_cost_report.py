import json
from pathlib import Path

import pytest

from evals.cost_report import main

RUNS = Path("evals/runs")


def gate(costs, correct=True):
    return {
        "set": "smoke",
        "outcomes": [{"case_id": c, "correct": correct, "refused_ok": None} for c in costs],
        "costs": {
            c: {
                "cost": None if usd is None else {"billed_usd": usd, "full_price_usd": usd * 2},
                "latency_s": 2.0,
                "model_calls": 2,
            }
            for c, usd in costs.items()
        },
    }


def agent(runs):
    return {
        "repeats": 2,
        "records": [
            {
                "case_id": case,
                "passed": passed,
                "cost": {"billed_usd": usd, "full_price_usd": usd},
                "wall_seconds": 10.0,
                "model_calls": 6,
            }
            for case, passed, usd in runs
        ],
    }


@pytest.fixture
def report(tmp_path, capsys):
    def run(before, after):
        paths = []
        for name, data in (("before", before), ("after", after)):
            path = tmp_path / f"{name}.json"
            path.write_text(json.dumps(data))
            paths.append(str(path))
        code = main(paths)
        out = capsys.readouterr()
        return code, out.out, out.err

    return run


def test_the_change_of_the_mean_billed_cost_comes_first(report):
    code, out, _ = report(gate({"a": 0.002, "b": 0.004}), gate({"a": 0.001, "b": 0.002}))
    assert code == 0
    assert "billed" in out.splitlines()[0]
    assert "$0.00300" in out.splitlines()[0] and "$0.00150" in out.splitlines()[0]
    assert "-50.0%" in out.splitlines()[0]


def test_passes_are_compared_and_changed_cases_named(report):
    _, out, _ = report(gate({"a": 0.1}), gate({"a": 0.1}, correct=False))
    assert "passed: 1 of 1 before, 0 of 1 after" in out
    assert "a" in out and "pass 1 to 0" in out


def test_repeats_of_an_agent_case_are_averaged(report):
    before = agent([("x", True, 0.002), ("x", False, 0.004)])
    after = agent([("x", True, 0.003), ("x", True, 0.003)])
    code, out, _ = report(before, after)
    assert code == 0 and "+0.0%" in out.splitlines()[0]
    assert "passed: 1 of 2 before, 2 of 2 after" in out


def test_different_case_sets_are_refused(report):
    code, out, err = report(gate({"a": 0.1}), gate({"b": 0.1}))
    assert code == 2 and "different cases" in err and out == ""


def test_a_gate_record_is_not_compared_with_an_agent_record(report):
    code, _, err = report(gate({"x": 0.1}), agent([("x", True, 0.1)]))
    assert code == 2 and "same eval" in err


def test_a_missing_cost_is_no_cost_and_not_zero(report):
    code, out, _ = report(gate({"a": None, "b": 0.1}), gate({"a": 0.1, "b": 0.1}))
    assert code == 0
    assert "no cost" in out.splitlines()[0] and "%" not in out.splitlines()[0]


@pytest.mark.parametrize("name", ["gate-20261228T182200Z-full.json", "agent-20261228T194624Z.json"])
def test_records_from_before_costs_existed_still_load(name, capsys):
    path = str(RUNS / name)
    assert main([path, path]) == 0
    assert "no cost" in capsys.readouterr().out


def test_a_run_that_never_ran_is_unknown_and_not_instant(report):
    good = agent([("x", True, 0.002), ("x", True, 0.002)])
    broken = agent([("x", True, 0.002), ("x", False, 0.0)])
    broken["records"][1] |= {"cost": None, "wall_seconds": 0.0, "model_calls": 0, "error": "Boom"}
    _, out, _ = report(good, broken)
    assert "seconds per answer: 10.0 before, unknown after" in out
    assert "model calls per answer: 6.0 before, unknown after" in out


def test_a_run_whose_judge_failed_was_still_measured(report):
    good = agent([("x", True, 0.002)])
    unjudged = agent([("x", False, 0.002)])
    unjudged["records"][0]["error"] = "RateLimitError"
    _, out, _ = report(good, unjudged)
    assert "+0.0%" in out.splitlines()[0]
    assert "seconds per answer: 10.0 before, 10.0 after" in out


def test_different_price_lists_are_pointed_out(report):
    before = gate({"a": 0.1}) | {"prices_read_on": "2026-12-29"}
    after = gate({"a": 0.1}) | {"prices_read_on": "2027-02-01"}
    code, _, err = report(before, after)
    assert code == 0 and "2026-12-29" in err and "2027-02-01" in err
    assert report(before, before)[2] == ""
