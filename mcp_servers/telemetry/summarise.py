import math
import re
from collections import Counter

from mcp_servers.telemetry.limits import Limits

_NOISE_LABELS = frozenset(
    {
        "instance",
        "job",
        "service_instance_id",
        "service_version",
        "deployment_environment_name",
    }
)
_MAX_LOG_GROUPS = 10
_MAX_SPAN_ATTRIBUTES = 4

_UUID = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# Requiring a letter keeps long plain numbers in the <n> bucket.
_HEX_ID = re.compile(r"\b(?=[0-9a-f]*[a-f])[0-9a-f]{8,}\b")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")


def truncate_result(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    keep = max_chars
    # The note's own length depends on the digits in the count, so settle it by iterating.
    for _ in range(5):
        cut = len(text) - keep
        note = f"\n[truncated: {cut} characters left out]"
        new_keep = max(0, max_chars - len(note))
        if new_keep == keep:
            break
        keep = new_keep
    cut = len(text) - keep
    return text[:keep] + f"\n[truncated: {cut} characters left out]"


def _fmt(value: float) -> str:
    return format(value, ".6g")


def _finite_values(series: dict) -> list[float]:
    out: list[float] = []
    for point in series.get("values") or []:
        try:
            value = float(point[1])
        except (TypeError, ValueError, IndexError):
            continue
        if math.isfinite(value):
            out.append(value)
    return out


def _sample(values: list[float], count: int) -> list[float]:
    if len(values) <= count:
        return values
    if count <= 1:
        return values[-1:]
    last = len(values) - 1
    return [values[round(i * last / (count - 1))] for i in range(count)]


def _labels(metric: dict) -> str:
    kept = {k: v for k, v in metric.items() if k not in _NOISE_LABELS and k != "__name__"}
    return "{" + ", ".join(f"{k}={v}" for k, v in sorted(kept.items())) + "}"


def summarise_series(result: list[dict], limits: Limits) -> str:
    # A malformed backend entry should be skipped, not crash the whole tool call.
    result = [s for s in result if isinstance(s, dict)]
    if not result:
        return "no data: the query returned no series"
    lines = []
    for series in result[: limits.max_series]:
        label = _labels(series.get("metric") or {})
        values = _finite_values(series)
        if not values:
            lines.append(f"{label} no finite values")
            continue
        samples = ", ".join(_fmt(v) for v in _sample(values, limits.sample_points))
        lines.append(
            f"{label} n={len(values)} first={_fmt(values[0])} last={_fmt(values[-1])} "
            f"min={_fmt(min(values))} max={_fmt(max(values))} "
            f"avg={_fmt(sum(values) / len(values))} samples=[{samples}]"
        )
    hidden = len(result) - limits.max_series
    if hidden > 0:
        lines.append(f"{hidden} more series not shown")
    return "\n".join(lines)


def normalise_message(line: str) -> str:
    line = _UUID.sub("<id>", line)
    line = _HEX_ID.sub("<id>", line)
    return _NUMBER.sub("<n>", line)


def _cut_line(line: str, max_chars: int) -> str:
    line = line.replace("\n", " ")
    if len(line) <= max_chars:
        return line
    return f"{line[:max_chars]}...[cut {len(line) - max_chars} chars]"


def summarise_logs(streams: list[dict], limits: Limits) -> str:
    entries: list[tuple[int, str]] = []
    for stream in streams:
        if not isinstance(stream, dict):
            continue
        for value in stream.get("values") or []:
            try:
                entries.append((int(value[0]), str(value[1])))
            except (TypeError, ValueError, IndexError):
                continue
    if not entries:
        return "no log lines matched the query"
    entries.sort(key=lambda e: e[0], reverse=True)

    groups: Counter[str] = Counter()
    newest: dict[str, str] = {}
    for _, line in entries:
        key = normalise_message(line)
        groups[key] += 1
        # Entries are newest first, so the first hit is the newest; the template alone loses values.
        newest.setdefault(key, line)
    out = [f"{len(entries)} log lines in {len(groups)} groups"]
    ranked = groups.most_common()
    for message, count in ranked[:_MAX_LOG_GROUPS]:
        sample = _cut_line(newest[message], limits.max_log_line_chars)
        out.append(f"{count}x {_cut_line(message, limits.max_log_line_chars)} | newest: {sample}")
    if len(ranked) > _MAX_LOG_GROUPS:
        out.append(f"{len(ranked) - _MAX_LOG_GROUPS} more groups not shown")

    out.append("newest lines:")
    for _, line in entries[: limits.max_log_lines]:
        out.append(_cut_line(line, limits.max_log_line_chars))
    return "\n".join(out)


def summarise_traces(traces: list[dict], now_ns: int) -> str:
    traces = [t for t in traces if isinstance(t, dict)]
    if not traces:
        return "no traces matched the query"
    lines = []
    for trace in traces:
        offset = ""
        try:
            started = int(trace["startTimeUnixNano"])
            offset = f" started={max(0, round((now_ns - started) / 1e9))} s before now"
        except (KeyError, TypeError, ValueError):
            pass
        duration = trace.get("durationMs", "?")
        lines.append(
            f"trace {trace.get('traceID', '?')} root={trace.get('rootServiceName', '?')} "
            f"{trace.get('rootTraceName', '?')} duration={duration} ms"
            f"{offset}"
        )
    return "\n".join(lines)


# The helpers below isolate the OTLP-JSON shape so it can be corrected in one place.


def _attr_value(value: dict) -> str | None:
    for key in ("stringValue", "intValue", "doubleValue", "boolValue"):
        if key in value:
            return str(value[key])
    return None


def _attr_map(attributes: list[dict] | None) -> dict[str, str]:
    out: dict[str, str] = {}
    for attr in attributes or []:
        value = _attr_value(attr.get("value") or {})
        if value is not None and "key" in attr:
            out[attr["key"]] = value
    return out


def _status(span: dict) -> str:
    code = (span.get("status") or {}).get("code")
    if code in ("STATUS_CODE_ERROR", 2, "2"):
        return "error"
    if code in ("STATUS_CODE_OK", 1, "1"):
        return "ok"
    return "unset"


def _duration_ms(span: dict) -> float:
    try:
        return (int(span["endTimeUnixNano"]) - int(span["startTimeUnixNano"])) / 1e6
    except (KeyError, TypeError, ValueError):
        return 0.0


def _spans(trace: dict) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    for batch in trace.get("batches") or trace.get("resourceSpans") or []:
        service = _attr_map((batch.get("resource") or {}).get("attributes")).get(
            "service.name", "?"
        )
        scopes = batch.get("scopeSpans") or batch.get("instrumentationLibrarySpans") or []
        for scope in scopes:
            for span in scope.get("spans") or []:
                out.append((service, span))
    return out


def summarise_trace(trace: dict, limits: Limits) -> str:
    spans = _spans(trace)
    if not spans:
        return "no spans in this trace"
    spans.sort(key=lambda s: _duration_ms(s[1]), reverse=True)
    lines = [f"{len(spans)} spans, slowest first"]
    for service, span in spans[: limits.max_spans]:
        attrs = list(_attr_map(span.get("attributes")).items())[:_MAX_SPAN_ATTRIBUTES]
        attr_text = " ".join(f"{k}={_cut_line(v, limits.max_log_line_chars)}" for k, v in attrs)
        lines.append(
            f"span {service} {span.get('name', '?')} {_fmt(_duration_ms(span))} ms "
            f"status={_status(span)}" + (f" {attr_text}" if attr_text else "")
        )
    hidden = len(spans) - limits.max_spans
    if hidden > 0:
        lines.append(f"{hidden} more spans not shown")
    return "\n".join(lines)
