import json
from pathlib import Path

import pytest

DASHBOARD = Path(__file__).parents[2] / "docs" / "dashboard.json"
WIDGETS = [
    "Cost per answer",
    "Answers per day",
    "Latency per answer",
    "Tokens per day",
    "Errors",
    "Eval scores",
    "Confirmed failures",
]


def _widgets() -> dict[str, dict]:
    placements = json.loads(DASHBOARD.read_text())["widgets"]
    return {placement["widget"]["name"]: placement["widget"] for placement in placements}


def _environment_filters(query: dict) -> list[tuple[str, list[str]]]:
    return [(f["operator"], f["value"]) for f in query["filters"] if f["column"] == "environment"]


def test_dashboard_has_the_documented_widgets():
    assert list(_widgets()) == WIDGETS


@pytest.mark.parametrize("name", WIDGETS)
def test_only_eval_scores_shows_eval_traffic(name):
    expected = ("any of", ["eval"]) if name == "Eval scores" else ("none of", ["eval"])
    for query in _widgets()[name]["definition"]["config"]["queries"]:
        assert _environment_filters(query) == [expected]


@pytest.mark.parametrize("name", WIDGETS)
def test_older_widget_fields_match_the_definition(name):
    widget = _widgets()[name]
    config = widget["definition"]["config"]
    first = config["queries"][0]
    assert widget["view"] == first["view"]
    assert widget["dimensions"] == first["dimensions"]
    assert widget["filters"] == first["filters"]
    assert widget["metrics"] == [
        {"measure": m["measure"], "agg": m["aggregation"]} for m in first["metrics"]
    ]
    assert widget["chartType"] == config["display"]["chartType"] == widget["chartConfig"]["type"]


def test_cost_per_answer_divides_cost_by_unique_traces():
    config = _widgets()["Cost per answer"]["definition"]["config"]
    metrics = {
        f"{q['id']}.{m['id']}": (m["aggregation"], m["measure"])
        for q in config["queries"]
        for m in q["metrics"]
    }
    numerator, denominator = config["formulas"][0]["expression"].split(" / ")
    assert metrics[numerator] == ("sum", "totalCost")
    assert metrics[denominator] == ("uniq", "traceId")


def test_file_holds_no_key_url_or_project_id():
    text = DASHBOARD.read_text().lower()
    for forbidden in ("pk-lf", "sk-lf", "http", "projectid"):
        assert forbidden not in text


@pytest.mark.parametrize("name", WIDGETS)
def test_no_fixed_time_bucket(name):
    # Langfuse Cloud 4.106.0 rejects the whole file over a bucket such as "day".
    display = _widgets()[name]["definition"]["config"]["display"]
    assert display.get("timeBuckets", "auto") == "auto"


@pytest.mark.parametrize("name", WIDGETS)
def test_no_grouping_that_widgets_reject(name):
    # The metrics API accepts these fields, but Langfuse refuses to save a widget that uses them.
    for query in _widgets()[name]["definition"]["config"]["queries"]:
        fields = {dimension["field"] for dimension in query["dimensions"]}
        assert not fields & {"experimentName", "experimentId", "datasetRunId"}


def test_confirmed_failures_counts_human_ok_zero_outside_eval():
    query = _widgets()["Confirmed failures"]["definition"]["config"]["queries"][0]
    assert query["view"] == "scores-numeric"
    assert [(m["measure"], m["aggregation"]) for m in query["metrics"]] == [("count", "count")]
    assert query["dimensions"] == []
    assert {"type": "number", "column": "value", "operator": "=", "value": 0} in query["filters"]
    assert {
        "type": "stringOptions",
        "column": "name",
        "operator": "any of",
        "value": ["human_ok"],
    } in query["filters"]


def test_widgets_do_not_overlap():
    placements = json.loads(DASHBOARD.read_text())["widgets"]
    cells = set()
    for p in placements:
        area = {
            (x, y)
            for x in range(p["x"], p["x"] + p["x_size"])
            for y in range(p["y"], p["y"] + p["y_size"])
        }
        assert not cells & area
        cells |= area
