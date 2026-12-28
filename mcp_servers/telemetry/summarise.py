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
# The group line already shows the newest sample, so the block only adds a little variety.
_MAX_EXTRA_LINES_PER_GROUP = 2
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
    return "{" + ", ".join(f"{_one_line(k)}={_one_line(v)}" for k, v in sorted(kept.items())) + "}"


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


def _first_number(line: str) -> str | None:
    """The text of the number that normalise_message turns into the first <n>."""
    stripped = _HEX_ID.sub("<id>", _UUID.sub("<id>", line))
    match = _NUMBER.search(stripped)
    return match.group() if match else None


def _value_range(tokens: list[str]) -> str | None:
    parsed = []
    for token in tokens:
        try:
            value = float(token)
        except ValueError:
            continue
        if math.isfinite(value):
            parsed.append((value, token))
    if not parsed:
        return None
    low = min(parsed, key=lambda p: p[0])
    high = max(parsed, key=lambda p: p[0])
    if low[0] == high[0]:
        return None
    # The original text is kept so large values are not rewritten in exponent form.
    return f"n={low[1]}..{high[1]}"


# Backend text is untrusted: a newline would let it pose as a separate line of our own output.
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]+")
_MAX_NAME_CHARS = 120


def _one_line(value: object, max_chars: int = _MAX_NAME_CHARS) -> str:
    return _cut_line(str(value), max_chars)


def _cut_line(line: str, max_chars: int) -> str:
    line = _CONTROL.sub(" ", line)
    if len(line) <= max_chars:
        return line
    return f"{line[:max_chars]}...[cut {len(line) - max_chars} chars]"


def summarise_logs(streams: list[dict], limits: Limits, now_ns: int | None = None) -> str:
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
    newest: dict[str, tuple[int, str]] = {}
    numbers: dict[str, list[str]] = {}
    keys: list[str] = []
    for ts, line in entries:
        key = normalise_message(line)
        keys.append(key)
        groups[key] += 1
        if "<n>" in key and (token := _first_number(line)) is not None:
            numbers.setdefault(key, []).append(token)
        # Entries are newest first, so the first hit is the newest; the template alone loses values.
        newest.setdefault(key, (ts, line))
    out = [f"{len(entries)} log lines in {len(groups)} groups"]
    ranked = groups.most_common()
    for message, count in ranked[:_MAX_LOG_GROUPS]:
        ts, raw = newest[message]
        sample = _cut_line(raw, limits.max_log_line_chars)
        # Without the age a model cannot tell a live problem from an old one.
        age = "" if now_ns is None else f" {max(0, round((now_ns - ts) / 1e9))} s ago"
        value_range = _value_range(numbers.get(message, []))
        range_text = f" | {value_range}" if value_range else ""
        out.append(
            f"{count}x {_cut_line(message, limits.max_log_line_chars)}{range_text}"
            f" | newest{age}: {sample}"
        )
    if len(ranked) > _MAX_LOG_GROUPS:
        out.append(f"{len(ranked) - _MAX_LOG_GROUPS} more groups not shown")

    # Repeating a group's own sample or an adjacent duplicate only spends the result budget.
    shown = {message for message, _ in ranked[:_MAX_LOG_GROUPS]}
    per_group: Counter[str] = Counter()
    distinct: list[str] = []
    previous = None
    for (_, line), key in zip(entries, keys, strict=True):
        if len(distinct) >= limits.max_log_lines:
            break
        if line == previous or per_group[key] >= _MAX_EXTRA_LINES_PER_GROUP:
            continue
        if key in shown and line == newest[key][1]:
            continue
        previous = line
        per_group[key] += 1
        distinct.append(_cut_line(line, limits.max_log_line_chars))
    if distinct:
        out.append("newest lines:")
        out.extend(distinct)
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
            f"trace {_one_line(trace.get('traceID', '?'))} "
            f"root={_one_line(trace.get('rootServiceName', '?'))} "
            f"{_one_line(trace.get('rootTraceName', '?'))} duration={_one_line(duration)} ms"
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


# Low-value keys that otherwise crowd the per-span attribute budget.
_NOISE_SPAN_ATTRIBUTES = frozenset(
    {
        "url.scheme",
        "network.protocol.version",
        "network.protocol.name",
        "user_agent.original",
        "asgi.event.type",
        "network.peer.address",
        "network.peer.port",
        "db.name",
        "db.user",
        "server.address",
        "server.port",
        "http.flavor",
    }
)
_PRIORITY_SPAN_ATTRIBUTES = (
    "http.response.status_code",
    "http.status_code",
    "url.full",
    "http.route",
    "db.statement",
    "db.system",
)
_MAX_STATEMENT_CHARS = 120
_INTERNAL_SPAN_SUFFIXES = (" http send", " http receive")
_MAX_ERROR_SPANS = 3


def _attribute_rank(key: str) -> int:
    if key == "error" or key.startswith("exception."):
        return 0
    if key in _PRIORITY_SPAN_ATTRIBUTES:
        return 1 + _PRIORITY_SPAN_ATTRIBUTES.index(key)
    return len(_PRIORITY_SPAN_ATTRIBUTES) + 1


def _select_attributes(attributes: dict[str, str], max_chars: int) -> list[tuple[str, str]]:
    kept = [(k, v) for k, v in attributes.items() if k not in _NOISE_SPAN_ATTRIBUTES]
    kept.sort(key=lambda kv: _attribute_rank(kv[0]))  # stable: ties keep original order
    out = []
    for key, value in kept[:_MAX_SPAN_ATTRIBUTES]:
        if key == "db.statement" and len(value) > _MAX_STATEMENT_CHARS:
            value = value[:_MAX_STATEMENT_CHARS] + "..."
        out.append((key, _cut_line(value, max_chars)))
    return out


def _is_noise(span: dict) -> bool:
    return str(span.get("name", "")).endswith(_INTERNAL_SPAN_SUFFIXES)


def _error_detail(span: dict) -> str:
    attrs = _attr_map(span.get("attributes"))
    detail = attrs.get("http.response.status_code") or attrs.get("error.type") or "error"
    return _one_line(detail)


def _root_cause_errors(spans: list[tuple[str, dict]], by_id: dict) -> list[tuple[str, dict]]:
    """Deepest error spans: the places where errors start rather than propagate."""
    has_error_child: set[str] = set()
    for _, span in spans:
        parent_id = span.get("parentSpanId")
        # A send span only mirrors its handler's status, so it must not hide the handler as a cause.
        is_own_parent = parent_id == span.get("spanId")
        if (
            _status(span) == "error"
            and parent_id in by_id
            and not is_own_parent
            and not _is_noise(span)
        ):
            has_error_child.add(parent_id)
    causes = []
    for service, span in spans:
        if _status(span) != "error" or span.get("spanId") in has_error_child:
            continue
        parent = by_id.get(span.get("parentSpanId"))
        if _is_noise(span) and parent and _status(parent[1]) == "error":
            continue
        causes.append((service, span))
    if not causes:
        # A parent cycle of errors leaves no leaf, but the header must still name the errors.
        causes = [(svc, s) for svc, s in spans if _status(s) == "error"]
    causes.sort(key=lambda s: _duration_ms(s[1]), reverse=True)
    return causes


def summarise_trace(trace: dict, limits: Limits) -> str:
    spans = _spans(trace)
    if not spans:
        return "no spans in this trace"
    by_id = {s["spanId"]: (svc, s) for svc, s in spans if s.get("spanId")}
    child_ms: dict[str, float] = {}
    for _, span in spans:
        parent_id = span.get("parentSpanId")
        if parent_id in by_id:
            child_ms[parent_id] = child_ms.get(parent_id, 0.0) + max(0.0, _duration_ms(span))

    def self_ms(span: dict) -> float:
        # Parallel children can sum past the parent, so clamp instead of going negative.
        return max(0.0, _duration_ms(span) - child_ms.get(span.get("spanId"), 0.0))

    spans.sort(key=lambda s: _duration_ms(s[1]), reverse=True)
    listed = [(svc, s) for svc, s in spans if not _is_noise(s)]
    # The header must point at a span the reader can find in the list below.
    top_service, top = max(listed or spans, key=lambda s: self_ms(s[1]))
    lines = [
        f"{len(spans)} spans, slowest first",
        f"largest self time: {_one_line(top_service)} {_one_line(top.get('name', '?'))} "
        f"{_fmt(self_ms(top))} ms",
    ]
    causes = _root_cause_errors(spans, by_id)
    if causes:
        shown = [
            f"{_one_line(svc)} {_one_line(s.get('name', '?'), limits.max_log_line_chars)} "
            f"-> {_error_detail(s)} ({_fmt(_duration_ms(s))} ms)"
            for svc, s in causes[:_MAX_ERROR_SPANS]
        ]
        if len(causes) > _MAX_ERROR_SPANS:
            shown.append(f"+{len(causes) - _MAX_ERROR_SPANS} more")
        lines.append("errors: " + "; ".join(shown))
    omitted = len(spans) - len(listed)
    if omitted:
        lines.append(f"{omitted} send/receive spans omitted")
    for service, span in listed[: limits.max_spans]:
        parent = by_id.get(span.get("parentSpanId"))
        parent_text = (
            f" parent={_one_line(parent[0])} {_one_line(parent[1].get('name', '?'))}"
            if parent
            else ""
        )
        attrs = _select_attributes(_attr_map(span.get("attributes")), limits.max_log_line_chars)
        attr_text = " ".join(f"{_one_line(k)}={v}" for k, v in attrs)
        lines.append(
            f"span {_one_line(service)} {_one_line(span.get('name', '?'))} "
            f"{_fmt(_duration_ms(span))} ms "
            f"self={_fmt(self_ms(span))} ms{parent_text} status={_status(span)}"
            + (f" {attr_text}" if attr_text else "")
        )
    hidden = len(listed) - limits.max_spans
    if hidden > 0:
        lines.append(f"{hidden} more spans not shown")
    return "\n".join(lines)
