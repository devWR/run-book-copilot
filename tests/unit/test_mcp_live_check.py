import pytest

from demo_system.ground_truth import Signal, load_faults
from mcp_servers.live_check import (
    OVERSIZE_CHARS,
    extract_trace_id,
    format_result,
    signal_to_call,
)
from mcp_servers.telemetry.summarise import summarise_traces


def test_signal_to_call_maps_each_kind():
    expected = {
        "promql": "query_metrics",
        "logql": "search_logs",
        "traceql": "find_traces",
    }
    for kind, tool in expected.items():
        assert signal_to_call(Signal("s", kind, "q")) == (
            tool,
            {"query": "q", "lookback_minutes": 15},
        )


def test_signal_to_call_rejects_unknown_kind():
    with pytest.raises(ValueError):
        signal_to_call(Signal("s", "sql", "select 1"))


def test_every_faults_json_signal_maps_to_a_tool():
    for fault in load_faults():
        for signal in fault.proving_signals:
            tool, args = signal_to_call(signal)
            assert tool in {"query_metrics", "search_logs", "find_traces"}
            assert args["query"] == signal.query


def test_extract_trace_id_reads_summarise_traces_output():
    text = summarise_traces(
        [
            {
                "traceID": "5b8efff798038103d269b633813fc60c",
                "rootServiceName": "frontend",
                "rootTraceName": "GET /",
                "durationMs": 12,
            },
            {"traceID": "aaaaaaaaaaaaaaaa", "rootServiceName": "orders"},
        ],
        now_ns=0,
    )
    assert extract_trace_id(text) == "5b8efff798038103d269b633813fc60c"


def test_extract_trace_id_returns_none_without_a_trace():
    assert extract_trace_id("no traces matched the query") is None
    assert extract_trace_id("trace ? root=x") is None


def test_format_result_shows_tool_arguments_text_and_length():
    out = format_result("query_metrics", {"query": "up"}, "hello")
    assert "query_metrics" in out
    assert '"query": "up"' in out
    assert "hello" in out
    assert "5 characters" in out
    assert "OVER" not in out


def test_format_result_flags_oversize_text():
    out = format_result("search_logs", {}, "x" * (OVERSIZE_CHARS + 1))
    assert "OVER" in out
    assert "OVER" not in format_result("search_logs", {}, "x" * OVERSIZE_CHARS)
