import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import pytest
from feedback_spans import (
    T0,
    FakeApi,
    chat_trace,
    model_span,
    root_span,
    tool_message,
    tool_request,
)

from evals import agent_eval, gate
from evals.agent_cases import AgentCase, load_agent_feedback_cases
from evals.agent_eval import RunRecord
from evals.cases import EvalCase
from evals.feedback import __main__ as command
from evals.feedback import collect as collect_module
from evals.feedback import report as report_module
from evals.feedback import review as review_module
from evals.feedback.report import Cost, build_report, load_runs, read_costs, week_bounds
from evals.feedback.reviews import Review, append_review
from evals.feedback.triage import TriageVerdict
from evals.gate_scoring import CaseOutcome
from evals.langfuse_api import LangfuseError
from fakes import FakeLlm

WEEK = "2026-W53"
DEFAULT_PROMPT = "rag/prompts/answer.md"
IDS = ["f002", "f003", "f004"]
NOT_REPRODUCED = "not reproduced (support not checked)"
JUDGE = "The judge on the random group"
MONDAY = date(2026, 12, 28)
NOW = T0 + timedelta(days=2)
AFTER = datetime(2027, 1, 4, tzinfo=UTC)
SECRET = "https://host.example.com key=abc"
CORPUS_DOCUMENT = "runbooks/orders-503.md"


def make_review(trace_id="t1", **fields):
    good = fields.get("good", False)
    defaults = {
        "trace_id": trace_id,
        "reviewed_on": MONDAY,
        "source": "chat",
        "flagged": False,
        "random": True,
        "judge": None,
        "problem": None,
        "good": good,
        "cause": None if good else "tool",
        "note": "PRIVATE NOTE",
        "case_id": None,
        "not_repeatable": False,
    }
    return Review(**defaults | fields)


def chat_case(case_id="f001", **fields):
    defaults = {
        "id": case_id,
        "question": "why does orders fail?",
        "type": "easy",
        "expected_documents": (CORPUS_DOCUMENT,),
        "reference_answer": "REFERENCE",
        "notes": "CASE NOTE",
        "source_trace_id": "t1",
        "added_on": MONDAY,
    }
    return EvalCase(**defaults | fields)


def agent_case(case_id="f002", **fields):
    defaults = {
        "id": case_id,
        "fault": "slow_handler",
        "question": "why is orders slow?",
        "expect_tools": ("query_metrics",),
        "expect_diagnosis": "DIAGNOSIS",
        "expect_evidence": ("x",),
        "source_trace_id": "t2",
        "added_on": MONDAY,
    }
    return AgentCase(**defaults | fields)


def outcome(case_id="f001", **fields):
    defaults = {
        "case_id": case_id,
        "answerable": True,
        "answered": True,
        "hit": True,
        "ragas_faithfulness": 1.0,
        "deepeval_faithfulness": 1.0,
        "correct": False,
        "refused_ok": None,
    }
    return CaseOutcome(**defaults | fields)


def agent_run(case_id="f002", *, passed=False, error=None, refusal=None):
    failed = agent_eval._failed(agent_case(case_id), 0, False, error or "")
    failed.passed, failed.error, failed.refusal_reason = passed, error, refusal
    return failed


def write_gate(
    directory, *outcomes, errors=(), listed=(), hour=1, prompt=DEFAULT_PROMPT, stopped=None
):
    record = {
        "set": "feedback",
        "feedback": True,
        "prompt_source": prompt,
        "stopped": stopped,
        "config": {"case_ids": list(listed)},
        "errors": [{"case_id": c, "message": SECRET} for c in errors],
        "outcomes": [vars(o) for o in outcomes],
    }
    return gate._write_record(directory, datetime(2026, 12, 30, hour, tzinfo=UTC), record)


def write_agent(directory, *records: RunRecord, hour=1, case_ids=("f002",), repeats=None):
    repeats = repeats or len(records)
    meta = {"feedback": True, "case_ids": list(case_ids), "repeats": repeats}
    now = datetime(2026, 12, 30, hour, tzinfo=UTC)
    return agent_eval.write_record(list(records), meta, False, directory, now)


def build(**fields):
    defaults = {
        "week": WEEK,
        "trial": False,
        "costs": {},
        "reviews": {},
        "chat_cases": [],
        "agent_cases": [],
        "runs": [],
        "now": AFTER,
    }
    reviews = fields.pop("reviews", [])
    by_id = {r.trace_id: r for r in reviews}
    return build_report(**defaults | fields | {"reviews": by_id})


def section(text, title):
    return text.split(f"## {title}\n", 1)[1].split("\n## ", 1)[0]


# The week


@pytest.mark.parametrize(
    ("week", "monday"),
    [
        ("2026-W53", datetime(2026, 12, 28, tzinfo=UTC)),
        ("2027-W01", datetime(2027, 1, 4, tzinfo=UTC)),
        ("2026-W01", datetime(2025, 12, 29, tzinfo=UTC)),
    ],
)
def test_a_week_runs_from_monday_to_monday(week, monday):
    assert week_bounds(week) == (monday, monday + timedelta(days=7))


@pytest.mark.parametrize(
    "week", ["2027-W53", "2027-W00", "2027-1", "2027-W1", "../../x", "", "9999-W52", "2027-W01\n"]
)
def test_a_wrong_week_is_a_usage_error(week, capsys):
    with pytest.raises(ValueError):
        week_bounds(week)
    with pytest.raises(SystemExit) as caught:
        command.main(["report", "--week", week])
    assert caught.value.code == 2
    assert "2027-W01" in capsys.readouterr().err


def test_only_reviews_and_cases_of_the_week_count():
    outside = [MONDAY - timedelta(days=1), MONDAY + timedelta(days=7)]
    days = [*outside, MONDAY, MONDAY + timedelta(days=6)]
    text = build(
        reviews=[make_review(f"t{n}", reviewed_on=d) for n, d in enumerate(days)],
        chat_cases=[chat_case(f"f{n:03d}", added_on=d) for n, d in enumerate(days)],
    )
    assert "2 of 2" in section(text, "Failure rate")
    cases = section(text, "New eval cases")
    assert [c in cases for c in ("f000", "f001", "f002", "f003")] == [False, False, True, True]


# Costs


def test_cost_per_answer_is_shown_for_both_entry_points():
    costs = {"chat_request": Cost(4, 0.01), "invoke_agent": Cost(2, 0.05)}
    text = section(build(costs=costs), "Cost per answer")
    assert "| `/chat` | 4 | 0.0100 | 0.0025 |" in text
    assert "| Agent | 2 | 0.0500 | 0.0250 |" in text


def test_no_answers_give_no_data_and_not_a_zero_cost():
    text = section(build(costs={"chat_request": Cost(3, None)}), "Cost per answer")
    assert "| `/chat` | 3 | no data | no data |" in text
    assert "| Agent | 0 | no data | no data |" in text


def test_costs_that_could_not_be_read_are_no_data():
    text = section(build(costs=None), "Cost per answer")
    assert "| `/chat` | no data | no data | no data |" in text
    assert "| Agent | no data | no data | no data |" in text


def test_a_cost_without_an_entry_point_is_named():
    costs = {"chat_request": Cost(1, 0.01), "": Cost(3, 0.02), "other": Cost(1, 0.01)}
    assert "0.0300 USD" in section(build(costs=costs), "Cost per answer")
    assert "too low" not in build(costs={"chat_request": Cost(1, 0.01), "": Cost(3, None)})


class MetricsApi(FakeApi):
    def __init__(self, spans=(), costs=(), answers=(), error=None):
        super().__init__(list(spans))
        self.rows = {"totalCost": list(costs), "traceId": list(answers)}
        self.error = error
        self.queries = []
        self.closed = False
        self.scores = []

    def query_metrics(self, query):
        self.queries.append(query)
        if self.error:
            raise self.error
        return self.rows[query["metrics"][0]["measure"]]

    def send_scores(self, scores, timeout_s=5.0):
        self.scores.extend(scores)
        return 0

    def close(self):
        self.closed = True


COSTS = [
    {"traceName": "chat_request", "sum_totalCost": 0.5},
    {"traceName": None, "sum_totalCost": 0.1},
    {"traceName": "", "sum_totalCost": None},
]
ANSWERS = [
    {"traceName": "chat_request", "uniq_traceId": "5"},
    {"traceName": "invoke_agent", "uniq_traceId": 2},
]


def test_costs_are_asked_as_the_dashboard_asks_them():
    api = MetricsApi(costs=COSTS, answers=ANSWERS)
    assert read_costs(api, WEEK) == {
        "chat_request": Cost(5, 0.5),
        "invoke_agent": Cost(2, None),
        "": Cost(0, 0.1),
    }
    dashboard = json.loads(Path("docs/dashboard.json").read_text(encoding="utf-8"))
    [widget] = [w["widget"] for w in dashboard["widgets"] if w["widget"]["name"].startswith("Cost")]
    expected = widget["definition"]["config"]["queries"]
    assert len(api.queries) == 2
    for sent, shown in zip(api.queries, expected, strict=True):
        assert sent["fromTimestamp"] == "2026-12-28T00:00:00Z"
        assert sent["toTimestamp"] == "2027-01-04T00:00:00Z"
        for key in ("view", "dimensions", "filters"):
            assert sent[key] == shown[key]
        [metric] = shown["metrics"]
        assert sent["metrics"] == [{k: metric[k] for k in ("measure", "aggregation")}]


# The failure rate, the causes and the judge


def test_the_failure_rate_uses_only_the_random_group():
    reviews = [make_review(f"r{n}", good=n >= 2, flagged=n == 0) for n in range(10)]
    reviews += [make_review(f"f{n}", random=False, flagged=True) for n in range(5)]
    text = section(build(reviews=reviews), "Failure rate")
    assert "2 of 10" in text
    assert "%" not in text


def test_an_empty_random_group_is_no_data():
    text = build(reviews=[make_review(random=False, flagged=True, judge="ok")])
    assert "no data" in section(text, "Failure rate")
    assert "no data" in section(text, JUDGE)
    assert "0 of 0" not in text


def test_a_cut_collect_counts_in_the_causes_and_not_in_the_rate_or_the_judge():
    reviews = [make_review(f"t{n}", random=False, flagged=n == 0, judge="ok") for n in range(2)]
    text = build(reviews=reviews)
    assert "| tool | 2 |" in section(text, "Causes")
    assert "random group: no data" in section(text, "Failure rate")
    assert "cut short" in section(text, "Failure rate")
    assert section(text, JUDGE).count("no data") == 3


def test_causes_are_ranked_over_all_failures():
    causes = ["tool", "model", "tool", "prompt", "prompt", "tool"]
    reviews = [make_review(f"t{n}", cause=c, random=n > 2) for n, c in enumerate(causes)]
    text = section(build(reviews=[*reviews, make_review("g", good=True)]), "Causes")
    rows = [line for line in text.splitlines() if line.startswith("| ")][1:]
    assert rows == ["| tool | 3 |", "| prompt | 2 |", "| model | 1 |"]


def test_a_week_without_failures_or_reviews_has_no_causes():
    assert "no failures" in section(build(reviews=[make_review(good=True)]), "Causes")
    assert "no data" in section(build(), "Causes")


def test_the_judge_is_counted_on_the_random_group_and_unjudged_traces_are_left_out():
    verdicts = [
        *[(False, "suspect")] * 2,
        (False, "ok"),
        *[(True, "suspect")] * 1,
        *[(True, "ok")] * 4,
        (False, None),
        (True, None),
    ]
    reviews = [
        make_review(f"t{n}", good=good, judge=judge) for n, (good, judge) in enumerate(verdicts)
    ]
    reviews.append(make_review("x", judge="ok", random=False, flagged=True))
    text = section(build(reviews=reviews), JUDGE)
    assert "Failures it caught: 2 of 3" in text
    assert "Failures it missed: 1 of 3" in text
    assert "(false alarms): 1 of 5" in text
    assert "Not judged, so left out: 2" in text


def test_the_report_says_what_the_judge_cannot_notice():
    assert "cannot notice" in section(build(), JUDGE)


def test_a_trial_says_that_its_rate_is_not_to_be_quoted():
    assert "do not quote" in build(trial=True)
    assert "do not quote" not in build()


# New cases


def result(*, chat_cases=(), agent_cases=(), runs=()):
    text = build(chat_cases=list(chat_cases), agent_cases=list(agent_cases), runs=list(runs))
    [row] = [x for x in section(text, "New eval cases").splitlines() if x.startswith("| f0")]
    return row.split(" | ")[-1].removesuffix(" |")


def test_a_new_case_has_its_question_and_cause_and_no_other_text():
    text = build(reviews=[make_review(case_id="f001", cause="retrieval")], chat_cases=[chat_case()])
    row = "| f001 | why does orders fail? | retrieval | not run yet |"
    assert row in section(text, "New eval cases")
    for hidden in ("NOTE", "REFERENCE", "t1"):
        assert hidden not in text


def test_a_week_without_new_cases_says_so():
    assert "none" in section(build(), "New eval cases").splitlines()


@pytest.mark.parametrize(
    ("fields", "expected"),
    [
        ({"correct": False}, "failed again"),
        ({"correct": True}, NOT_REPRODUCED),
        (
            {"correct": True, "ragas_faithfulness": 0.0, "deepeval_faithfulness": 0.0},
            NOT_REPRODUCED,
        ),
        ({"answerable": False, "correct": None, "refused_ok": False}, "failed again"),
        ({"answerable": False, "correct": None, "refused_ok": True}, NOT_REPRODUCED),
    ],
)
def test_a_chat_case_that_ran(tmp_path, fields, expected):
    write_gate(tmp_path, outcome(**fields))
    assert result(chat_cases=[chat_case()], runs=load_runs(tmp_path)) == expected


def test_a_chat_case_with_an_error_is_not_finished_and_one_never_reached_did_not_run(tmp_path):
    write_gate(tmp_path, errors=["f001"], listed=["f001", "f003"])
    runs = load_runs(tmp_path)
    assert result(chat_cases=[chat_case()], runs=runs) == "not finished"
    assert result(chat_cases=[chat_case("f003")], runs=runs) == "not run yet"
    assert SECRET not in build(chat_cases=[chat_case()], runs=runs)


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ([(False, None), (False, None)], "failed again, 2 of 2 finished runs failed"),
        (
            [(True, None), (False, None), (False, "E")],
            "failed again, 1 of 2 finished runs failed, 1 not finished",
        ),
        ([(True, None), (True, None)], NOT_REPRODUCED + ", 0 of 2 finished runs failed"),
        ([(False, "not settled")], "not finished"),
    ],
)
def test_an_agent_case_counts_its_finished_runs(tmp_path, records, expected):
    write_agent(tmp_path, *(agent_run(passed=p, error=e) for p, e in records))
    assert result(agent_cases=[agent_case()], runs=load_runs(tmp_path)) == expected


def test_an_agent_case_that_was_only_selected_did_not_run(tmp_path):
    write_agent(tmp_path, agent_run(), case_ids=["f002", "f009"])
    assert result(agent_cases=[agent_case("f009")], runs=load_runs(tmp_path)) == "not run yet"


def test_the_newest_feedback_record_of_each_kind_is_used(tmp_path):
    write_gate(tmp_path, outcome(correct=False), hour=1)
    write_gate(tmp_path, outcome(correct=True), hour=2)
    write_agent(tmp_path, agent_run(), hour=0)
    # Newer, but not feedback runs.
    (tmp_path / "gate-20270101T000000Z.json").write_text("{}")
    (tmp_path / "gate-20270101T000000Z-full.json").write_text("{}")
    (tmp_path / "agent-20270101T000000Z-baseline.json").write_text("{}")
    runs = load_runs(tmp_path)
    assert result(chat_cases=[chat_case()], runs=runs) == NOT_REPRODUCED
    assert (
        result(agent_cases=[agent_case()], runs=runs) == "failed again, 1 of 1 finished runs failed"
    )
    assert load_runs(tmp_path / "missing") == []


def test_a_partial_run_does_not_hide_the_results_of_the_other_cases(tmp_path):
    write_gate(tmp_path, outcome("f001"), outcome("f003"), hour=1)
    write_gate(tmp_path, outcome("f003", correct=True), hour=2)
    write_gate(tmp_path, errors=["f004"], hour=3)
    write_gate(tmp_path, outcome("f004", correct=True), hour=0)
    write_agent(
        tmp_path, agent_run("f002"), agent_run("f005"), case_ids=["f002", "f005"], repeats=1
    )
    write_agent(tmp_path, agent_run("f005", error="E"), case_ids=["f005"], hour=2)
    runs = load_runs(tmp_path)
    shown = [result(chat_cases=[chat_case(i)], runs=runs) for i in ("f001", "f003", "f004")]
    assert shown == ["failed again", NOT_REPRODUCED, "not finished"]
    shown = [result(agent_cases=[agent_case(i)], runs=runs) for i in ("f002", "f005")]
    assert shown == ["failed again, 1 of 1 finished runs failed", "not finished"]


def test_the_table_does_not_claim_one_newest_run():
    text = section(build(chat_cases=[chat_case()]), "New eval cases")
    assert "| Newest result |" in text
    assert "the newest result of each case" in text


def test_a_gate_run_with_another_prompt_is_not_a_run_of_the_live_one(tmp_path):
    write_gate(tmp_path, outcome(correct=True), hour=3, prompt="worse.md")
    assert load_runs(tmp_path) == []
    write_gate(tmp_path, outcome(correct=True), hour=1)
    write_gate(tmp_path, outcome(correct=False), hour=2)
    assert result(chat_cases=[chat_case()], runs=load_runs(tmp_path)) == "failed again"
    assert gate._read_prompt(None)[1] == DEFAULT_PROMPT


def test_a_stopped_chat_run_keeps_its_results_and_marks_them(tmp_path):
    outcomes = [outcome("f001"), outcome("f002", correct=True)]
    listed = ["f001", "f002", "f003"]
    write_gate(tmp_path, *outcomes, listed=listed, stopped="call limit")
    runs = load_runs(tmp_path)
    shown = [result(chat_cases=[chat_case(i)], runs=runs) for i in listed]
    assert shown == [
        "failed again (run stopped early)",
        NOT_REPRODUCED + " (run stopped early)",
        "not run yet",
    ]


def test_a_stopped_agent_run_keeps_its_results_and_marks_them(tmp_path):
    write_agent(tmp_path, agent_run(), agent_run(), agent_run("f003"), case_ids=IDS, repeats=2)
    runs = load_runs(tmp_path)
    shown = [result(agent_cases=[agent_case(i)], runs=runs) for i in IDS]
    assert shown == [
        "failed again (run stopped early), 2 of 2 finished runs failed",
        "failed again (run stopped early), 1 of 1 finished runs failed",
        "not run yet",
    ]


def test_invalid_model_output_of_the_agent_is_not_finished(tmp_path):
    invalid = agent_run(refusal="invalid_model_output")
    write_agent(tmp_path, invalid)
    assert result(agent_cases=[agent_case()], runs=load_runs(tmp_path)) == "not finished"
    write_agent(tmp_path, invalid, agent_run(refusal="model_refused"), hour=2)
    expected = "failed again, 1 of 1 finished runs failed, 1 not finished"
    assert result(agent_cases=[agent_case()], runs=load_runs(tmp_path)) == expected


def test_the_table_says_what_a_run_checks():
    text = section(build(chat_cases=[chat_case()]), "New eval cases")
    for part in ("reference answer", "telemetry citation", "different failure"):
        assert part in text


def test_unreadable_reviews_are_mentioned_only_when_there_are_some():
    assert "could not be read: 2" in section(build(unreadable_reviews=2), "Failure rate")
    assert "could not be read" not in build()


def test_an_unfinished_week_says_so():
    assert "so far" not in build()
    text = build(now=AFTER - timedelta(seconds=1))
    assert "2026-12-28 to 2027-01-03, so far, written on 2027-01-03." in text


def test_failures_without_a_case_are_counted():
    reviews = [
        make_review("t1", not_repeatable=True, random=False),
        make_review("t2", not_repeatable=True),
        make_review("t3"),
        make_review("t4", case_id="f001"),
        make_review("t5", good=True),
        make_review("t6", case_declined=True),
    ]
    text = section(build(reviews=reviews), "New eval cases")
    assert "could not become a case, because no known fault was active: 2" in text
    assert "without a case, declined ones too: 2" in text


HOSTILE = (
    "a | b\n# head\r\n| x | `code` <script>x</script> ![i](https://evil.example/x.png) "
    "[l](http://e.example) www.evil.example *b* _u_ ~s~ $m$ \\| &lt; <!-- \u2028\u202e \x1b[2J"
)


def test_a_question_cannot_break_the_table_or_the_page():
    text = build(chat_cases=[chat_case(question=HOSTILE)])
    [row] = [x for x in text.splitlines() if x.startswith("| f001")]
    assert row.count("|") == 5
    question = row.split("|")[2]
    for character in "`<>[]()*_~$\\!:@\u2028\u202e\x1b\r":
        assert character not in question
    assert "www." not in question
    assert len(text.splitlines()) == len(build(chat_cases=[chat_case()]).splitlines())
    assert "a &#124; b &#35; head" in question


# The command


@pytest.fixture
def environment(monkeypatch, full_env, tmp_path):
    for name, value in full_env.items():
        monkeypatch.setenv(name, value)
    for module in (collect_module, review_module):
        monkeypatch.setattr(module, "OUTPUT_DIR", tmp_path / "output")
    for module in (collect_module, review_module, report_module):
        monkeypatch.setattr(module, "REVIEWS", tmp_path / "reviews.jsonl")
    for module in (review_module, report_module):
        monkeypatch.setattr(module, "CHAT_CASES", tmp_path / "feedback_cases.jsonl")
        monkeypatch.setattr(module, "AGENT_CASES", tmp_path / "agent_feedback_cases.jsonl")
    monkeypatch.setattr(report_module, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(report_module, "REPORTS_DIR", tmp_path / "reports")
    monkeypatch.setattr(collect_module, "_now", lambda: NOW)
    monkeypatch.setattr(report_module, "_now", lambda: NOW)

    def use(api):
        monkeypatch.setattr("evals.langfuse_api.LangfuseApi.from_env", lambda env: api)
        return api

    return use


def test_reports_go_to_the_docs():
    assert report_module.REPORTS_DIR.as_posix() == "docs/feedback"
    assert report_module.RUNS_DIR == gate.RUNS_DIR == agent_eval.RUNS_DIR


def test_the_command_writes_the_current_week_and_says_when_it_replaces(
    environment, tmp_path, capsys
):
    api = environment(MetricsApi(costs=COSTS, answers=ANSWERS))
    assert command.main(["report"]) == 0
    path = tmp_path / "reports" / f"{WEEK}.md"
    assert "| `/chat` | 5 | 0.5000 | 0.1000 |" in path.read_text(encoding="utf-8")
    assert api.closed
    out = capsys.readouterr().out
    assert "written" in out
    assert "replaced" not in out
    assert command.main(["report", "--trial"]) == 0
    assert "do not quote" in path.read_text(encoding="utf-8")
    assert "replaced" in capsys.readouterr().out
    assert list(path.parent.iterdir()) == [path]


def test_an_asked_week_is_used(environment, tmp_path):
    environment(MetricsApi())
    assert command.main(["report", "--week", "2026-W52"]) == 0
    assert [p.name for p in (tmp_path / "reports").iterdir()] == ["2026-W52.md"]


@pytest.mark.parametrize(
    ("api", "text"),
    [
        (MetricsApi(error=LangfuseError("HTTP 401")), "HTTP 401"),
        (MetricsApi(error=RuntimeError(SECRET)), "RuntimeError"),
        (MetricsApi(costs=[{"traceName": "x", "sum_totalCost": SECRET}]), "ValueError"),
        (MetricsApi(costs=[{"traceName": "x"}]), "KeyError"),
        (MetricsApi(answers=[{"traceName": "x", "uniq_traceId": "nan"}]), "ValueError"),
    ],
    ids=["refused", "unexpected", "not a number", "no value", "nan"],
)
def test_a_langfuse_problem_is_one_warning_and_the_report_is_written(
    environment, tmp_path, capsys, api, text
):
    environment(api)
    assert command.main(["report"]) == 0
    out, err = capsys.readouterr()
    assert out.count("warning:") == 1
    assert text in out
    report = (tmp_path / "reports" / f"{WEEK}.md").read_text(encoding="utf-8")
    assert "| `/chat` | no data | no data | no data |" in report
    assert "host.example" not in out + err + report


def test_langfuse_that_is_not_set_up_is_a_warning(environment, monkeypatch, tmp_path, capsys):
    assert command.main(["report"]) == 0
    assert "warning: no cost data, TracingConfigError" in capsys.readouterr().out
    assert (tmp_path / "reports" / f"{WEEK}.md").exists()


def test_a_week_that_langfuse_no_longer_holds_in_full_has_no_costs(environment, tmp_path, capsys):
    api = environment(MetricsApi(costs=COSTS, answers=ANSWERS))
    assert command.main(["report", "--week", "2026-W48"]) == 0
    assert api.queries == []
    assert "30 days" in capsys.readouterr().out
    assert "no data" in (tmp_path / "reports" / "2026-W48.md").read_text(encoding="utf-8")


def test_a_broken_case_file_stops_the_report(environment, tmp_path, capsys):
    environment(MetricsApi())
    (tmp_path / "feedback_cases.jsonl").write_text('{"id": "SECRET"')
    assert command.main(["report"]) == 2
    out = capsys.readouterr().out
    assert "feedback_cases.jsonl line 1" in out
    assert "SECRET" not in out
    assert not (tmp_path / "reports").exists()


def test_a_run_record_that_cannot_be_read_stops_the_report(environment, tmp_path, capsys):
    environment(MetricsApi())
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "gate-20261230T010000Z-feedback.json").write_text("{SECRET")
    assert command.main(["report"]) == 2
    out = capsys.readouterr().out
    assert "gate-20261230T010000Z-feedback.json" in out
    assert "SECRET" not in out


def test_the_whole_loop_from_spans_to_a_report(environment, monkeypatch, tmp_path, capsys):
    spans = [
        *chat_trace("good", 0, question="is orders fine?"),
        *chat_trace("bad", 60, question="why does orders | fail?"),
        *chat_trace("measured", 120, environment="eval"),
    ]
    api = environment(MetricsApi(spans, costs=COSTS, answers=ANSWERS))
    corpus = tmp_path / "corpus"
    (corpus / CORPUS_DOCUMENT).parent.mkdir(parents=True)
    (corpus / CORPUS_DOCUMENT).write_text("text")
    settings = SimpleNamespace(ingestion=SimpleNamespace(corpus_dir=corpus))
    monkeypatch.setattr(review_module, "load_settings", lambda: settings)
    ok = TriageVerdict(reason="fine", verdict="ok", problem=None)
    suspect = TriageVerdict(reason="JUDGE REASON", verdict="suspect", problem="unsupported")

    class Judge(FakeLlm):
        def chat_structured(self, messages, response_model, prompt_chars=None):
            super().chat_structured(messages, response_model, prompt_chars)
            return suspect if "orders | fail" in messages[-1]["content"] else ok

    judge = Judge(5, [ok, ok])
    monkeypatch.setattr(collect_module, "_judge", lambda settings: judge)
    assert command.main(["collect"]) == 0

    monkeypatch.setattr(review_module, "_today", NOW.date)
    case_answers = ["n", "retrieval", "MY NOTE", "y", "easy", "1", "The pool is full.", "y"]
    screen = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: screen.append(" ".join(map(str, a))))
    left = {"good": ["y", ""], "bad": list(case_answers)}

    def type_answer(prompt):
        shown = [line for line in screen if "Trace:\n" in line][-1]
        return left["bad" if "bad (chat)" in shown else "good"].pop(0)

    monkeypatch.setattr("builtins.input", type_answer)
    assert command.main(["review"]) == 0
    assert left == {"good": [], "bad": []}

    write_gate(tmp_path / "runs", outcome("f001"))
    sent = list(api.scores)
    assert command.main(["report"]) == 0
    assert api.scores == sent
    assert judge.calls == 2
    text = (tmp_path / "reports" / f"{WEEK}.md").read_text(encoding="utf-8")
    assert "1 of 2" in section(text, "Failure rate")
    assert "Failures it caught: 1 of 1" in section(text, JUDGE)
    assert "| retrieval | 1 |" in section(text, "Causes")
    row = "| f001 | why does orders &#124; fail? | retrieval | failed again |"
    assert row in section(text, "New eval cases")
    for hidden in ("MY NOTE", "JUDGE REASON", "is orders fine", "The pool is full"):
        assert hidden not in text


def test_the_whole_loop_for_an_agent_trace(environment, monkeypatch, tmp_path):
    question = "why does checkout fail?"
    messages = [
        {"role": "user", "content": question},
        tool_request("c1", "query_metrics", '{"service": "payments"}'),
        tool_message("c1", "EVIDENCE errors 0.4"),
    ]
    spans = [
        model_span(messages, "run"),
        root_span("invoke_agent", "run", question=question, stop="answered"),
    ]
    environment(MetricsApi(spans, costs=COSTS, answers=ANSWERS))
    settings = SimpleNamespace(ingestion=SimpleNamespace(corpus_dir=tmp_path))
    monkeypatch.setattr(review_module, "load_settings", lambda: settings)
    ok = TriageVerdict(reason="JUDGE REASON", verdict="ok", problem=None)
    monkeypatch.setattr(collect_module, "_judge", lambda settings: FakeLlm(5, [ok]))
    assert command.main(["collect"]) == 0

    monkeypatch.setattr(review_module, "_today", NOW.date)
    decision = ["n", "tool", "MY NOTE"]
    case = ["y", "2", "MY DIAGNOSIS", "query_metrics", "payments", "", "y"]
    typed = [*decision, *case]
    screen = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: screen.append(" ".join(map(str, a))))
    monkeypatch.setattr("builtins.input", lambda prompt: typed.pop(0))
    assert command.main(["review"]) == 0
    assert typed == []
    [shown] = [text for text in screen if "Trace:\n" in text]
    assert "run (agent)" in shown
    assert 'query_metrics {"service": "payments"}' in shown
    assert "EVIDENCE errors 0.4" in shown
    [written] = load_agent_feedback_cases(tmp_path / "agent_feedback_cases.jsonl")
    assert (written.id, written.question, written.source_trace_id) == ("f001", question, "run")

    write_agent(tmp_path / "runs", agent_run("f001"), agent_run("f001", passed=True))
    assert command.main(["report"]) == 0
    text = (tmp_path / "reports" / f"{WEEK}.md").read_text(encoding="utf-8")
    assert "1 of 1" in section(text, "Failure rate")
    assert "Failures it missed: 1 of 1" in section(text, JUDGE)
    row = f"| f001 | {question} | tool | failed again, 1 of 2 finished runs failed |"
    assert row in section(text, "New eval cases")
    for hidden in ("MY NOTE", "MY DIAGNOSIS", "JUDGE REASON", "EVIDENCE", "The pool is full"):
        assert hidden not in text


def test_a_report_of_reviews_on_disk_uses_the_last_decision(environment, tmp_path):
    environment(MetricsApi())
    append_review(tmp_path / "reviews.jsonl", make_review())
    append_review(tmp_path / "reviews.jsonl", make_review(not_repeatable=True))
    assert command.main(["report"]) == 0
    text = (tmp_path / "reports" / f"{WEEK}.md").read_text(encoding="utf-8")
    assert "1 of 1" in section(text, "Failure rate")
    assert "no known fault was active: 1" in text


@pytest.mark.parametrize("too_old", [False, True])
def test_a_repeated_run_keeps_known_costs(environment, monkeypatch, tmp_path, capsys, too_old):
    api = environment(MetricsApi(costs=COSTS, answers=ANSWERS))
    assert command.main(["report", "--week", WEEK]) == 0
    path = tmp_path / "reports" / f"{WEEK}.md"
    before = section(path.read_text(encoding="utf-8"), "Cost per answer")
    assert "Read from Langfuse on 2026-12-30." in before
    if too_old:
        monkeypatch.setattr(report_module, "_now", lambda: NOW + timedelta(days=60))
    else:
        api.error = LangfuseError("HTTP 401")
    append_review(tmp_path / "reviews.jsonl", make_review())
    capsys.readouterr()
    # Twice, because the kept section has to survive again.
    for _ in range(2):
        assert command.main(["report", "--week", WEEK]) == 0
        assert "kept the costs of the earlier report" in capsys.readouterr().out
        text = path.read_text(encoding="utf-8")
        assert section(text, "Cost per answer") == before
        assert text.count("## Cost per answer") == 1
        assert "1 of 1" in section(text, "Failure rate")


def test_an_earlier_report_without_costs_has_nothing_to_keep(environment, tmp_path, capsys):
    api = environment(MetricsApi(error=LangfuseError("HTTP 401")))
    for _ in range(2):
        assert command.main(["report"]) == 0
        assert "kept" not in capsys.readouterr().out
    api.error = None
    api.rows = {"totalCost": COSTS, "traceId": ANSWERS}
    assert command.main(["report"]) == 0
    text = (tmp_path / "reports" / f"{WEEK}.md").read_text(encoding="utf-8")
    assert "| `/chat` | 5 | 0.5000 | 0.1000 |" in text


def test_skipped_review_lines_are_counted_and_not_shown(environment, tmp_path, capsys):
    environment(MetricsApi())
    append_review(tmp_path / "reviews.jsonl", make_review())
    with (tmp_path / "reviews.jsonl").open("a") as f:
        f.write('\n  \n{"trace_id": "SECRET"\n{}\n')
    assert command.main(["report"]) == 0
    out = capsys.readouterr().out
    text = (tmp_path / "reports" / f"{WEEK}.md").read_text(encoding="utf-8")
    assert "2 unreadable" in out
    assert "could not be read: 2" in text
    assert "SECRET" not in out + text
