from mcp_servers.telemetry.limits import Limits
from mcp_servers.telemetry.summarise import (
    normalise_message,
    summarise_logs,
    summarise_series,
    summarise_trace,
    summarise_traces,
    truncate_result,
)

L = Limits()


def _series(values, **labels):
    return {
        "metric": labels,
        "values": [[1000 + i * 15, str(v)] for i, v in enumerate(values)],
    }


def test_truncate_result_notes_how_much_was_cut():
    out = truncate_result("a" * 10_000, 8000)
    assert len(out) <= 8000
    body, note = out.split("\n[truncated")
    cut = int(note.split(":")[1].split()[0])
    assert len(body) + cut == 10_000
    assert truncate_result("short", 8000) == "short"


def test_series_statistics():
    out = summarise_series([_series([1, 2, 3, 4], service_name="a")], L)
    for expected in ("first=1", "last=4", "min=1", "max=4", "avg=2.5"):
        assert expected in out


def test_series_drops_noise_labels_and_keeps_useful_ones():
    labels = {
        "instance": "i1",
        "job": "j1",
        "service_instance_id": "sid1",
        "service_version": "v9",
        "deployment_environment_name": "prod",
        "service_name": "orders",
        "http_route": "/pay",
    }
    out = summarise_series([_series([1, 2], **labels)], L)
    for noise in (
        "instance",
        "job",
        "service_instance_id",
        "service_version",
        "deployment_environment_name",
    ):
        assert noise not in out
    assert "service_name=orders" in out
    assert "http_route=/pay" in out


def test_series_sample_points_at_most_12_and_evenly_spaced():
    out = summarise_series([_series(range(100), service_name="a")], L)
    samples = out.split("samples=[")[1].split("]")[0].split(", ")
    assert len(samples) == 12
    assert samples[0] == "0"
    assert samples[-1] == "99"


def test_series_cap_counts_the_rest():
    result = [_series([1, 2], service_name=f"s{i}") for i in range(25)]
    out = summarise_series(result, L)
    assert out.count("service_name=") == 20
    assert "5 more series not shown" in out


def test_no_series_says_no_data():
    assert "no data" in summarise_series([], L)


def test_nan_and_inf_values_are_skipped():
    out = summarise_series([_series(["NaN", "+Inf", "2"], service_name="a")], L)
    assert "first=2" in out and "last=2" in out and "max=2" in out
    only_nan = summarise_series([_series(["NaN", "NaN"], service_name="b")], L)
    assert "no finite values" in only_nan


def test_normalise_message_groups_numbers_and_ids():
    a = normalise_message(
        "pool timeout after 30001 ms for order 8f14e45f-ceea-467f-a0e6-1ab2e2c3f3c1"
    )
    b = normalise_message(
        "pool timeout after 250 ms for order 11111111-2222-3333-4444-555555555555"
    )
    assert a == b
    assert "<n>" in a and "<id>" in a
    assert normalise_message("trace deadbeef12345678 failed") == "trace <id> failed"


def _stream(lines):
    return {
        "stream": {"service_name": "orders"},
        "values": [[str(10**18 + i), line] for i, line in enumerate(lines)],
    }


def test_500_identical_lines_become_one_group():
    lines = [f"pool timeout after {i} ms" for i in range(500)]
    out = summarise_logs([_stream(lines)], L)
    assert out.count("500x") == 1
    assert "pool timeout after 499 ms" in out


def test_long_line_cut_at_300_chars_and_line_count_capped():
    out = summarise_logs([_stream(["x" * 1000])], L)
    assert "x" * 300 in out
    assert "x" * 301 not in out
    assert "cut" in out
    many = [
        f"line {'abcdefghij'[i % 10]}{'k' * (i % 7)} unique{chr(97 + i % 26)}" for i in range(300)
    ]
    small = Limits(max_log_lines=5)
    out = summarise_logs([_stream(many)], small)
    raw = out.split("newest lines:")[1].strip().splitlines()
    assert len(raw) <= 5


def test_empty_logs_say_no_lines():
    assert "no log lines" in summarise_logs([], L)
    assert "no log lines" in summarise_logs([{"stream": {}, "values": []}], L)


def test_trace_summary_has_id_root_duration_and_offset():
    now = 2_000_000_000_000
    traces = [
        {
            "traceID": "abc123",
            "rootServiceName": "frontend",
            "rootTraceName": "POST /checkout",
            "startTimeUnixNano": str(now - 90 * 10**9),
            "durationMs": 1234,
        }
    ]
    out = summarise_traces(traces, now)
    assert "abc123" in out and "frontend" in out and "POST /checkout" in out
    assert "1234 ms" in out
    assert "90 s before now" in out
    assert "no traces" in summarise_traces([], now)


def _span(i, dur_ms, **extra):
    start = 10**18
    span = {
        "spanId": f"s{i}",
        "name": f"op{i}",
        "startTimeUnixNano": str(start),
        "endTimeUnixNano": str(start + dur_ms * 10**6),
    }
    span.update(extra)
    return span


def _trace(spans, service="orders"):
    return {
        "batches": [
            {
                "resource": {
                    "attributes": [{"key": "service.name", "value": {"stringValue": service}}]
                },
                "scopeSpans": [{"spans": spans}],
            }
        ]
    }


def test_span_list_slowest_first_and_capped_at_40():
    spans = [_span(i, i + 1, status={"code": "STATUS_CODE_ERROR"}) for i in range(60)]
    out = summarise_trace(_trace(spans), L)
    lines = [ln for ln in out.splitlines() if ln.startswith("span ")]
    assert len(lines) == 40
    assert "op59" in lines[0] and "60 ms" in lines[0]
    assert "orders" in lines[0] and "error" in lines[0]
    assert "20 more spans not shown" in out


def test_span_list_caps_attributes():
    attrs = [{"key": f"k{i}", "value": {"intValue": str(i)}} for i in range(10)]
    out = summarise_trace(_trace([_span(1, 5, attributes=attrs)]), L)
    assert "k0=0" in out
    assert "k9" not in out


def test_span_list_handles_missing_attributes_and_status():
    bare = {"name": "x"}
    out = summarise_trace({"batches": [{"scopeSpans": [{"spans": [bare, {}]}]}]}, L)
    assert "x" in out
    assert "no spans" in summarise_trace({}, L)
    assert "no spans" in summarise_trace({"batches": [{}]}, L)


def test_sample_points_of_one_does_not_crash():
    one = Limits(sample_points=1)
    out = summarise_series([_series([1, 2, 3], service_name="a")], one)
    assert "samples=[3]" in out
    assert "samples=[7]" in summarise_series([_series([7], service_name="a")], one)


def test_non_dict_entries_are_skipped_not_fatal():
    good_series = _series([1, 2], service_name="ok")
    out = summarise_series([None, "x", ["y"], good_series], L)
    assert "service_name=ok" in out
    assert "no data" in summarise_series([None, "x"], L)

    out = summarise_logs([None, "x", [1], _stream(["hello 1"])], L)
    assert "hello" in out

    trace = {"traceID": "t1", "rootServiceName": "web", "rootTraceName": "GET", "durationMs": 5}
    out = summarise_traces([None, "x", [1], trace], 10**18)
    assert "t1" in out
    assert "no traces" in summarise_traces([None], 10**18)


def test_log_group_shows_newest_raw_line():
    lines = [f"pool timeout after {n} ms" for n in (100, 200, 30001)]
    out = summarise_logs([_stream(lines)], L)
    group = next(ln for ln in out.splitlines() if ln.startswith("3x"))
    assert "newest: pool timeout after 30001 ms" in group
