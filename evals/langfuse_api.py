"""A small Langfuse REST client for experiments, scores, spans and metrics.

Errors carry only an HTTP status or an exception type name: the text of a connection error holds
the URL, and the headers hold the key.
"""

import json as jsonlib
import math
import time
from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from typing import Any, Self
from urllib.parse import urlsplit

import httpx

from core.tracing import TracingConfigError, otlp_target

EVAL_ENVIRONMENT = "eval"

_HEADERS_VARIABLE = "OTEL_EXPORTER_OTLP_TRACES_HEADERS"
_KEPT_HEADERS = ("authorization", "langfuse-project-id")
_REQUEST_TIMEOUT_S = 10.0
# A page of 1000 spans holds the text of their inputs and outputs, so it can be large.
_SPANS_TIMEOUT = httpx.Timeout(_REQUEST_TIMEOUT_S, read=60.0)
_MAX_TRIES = 3
_DEFAULT_WAIT_S = 1.0
_MAX_WAIT_S = 10.0
_MAX_TEXT = 500
_PAGE_SIZE = 1000
_SPAN_FIELDS = "core,basic,io,metadata"
# Langfuse cuts metadata values to 200 characters unless the key is named, and cut JSON
# would not parse.
_EXPANDED_METADATA = "attributes.copilot.citations,attributes.gen_ai.retrieval.documents"
_REQUESTS_PER_WINDOW = 30
_WINDOW_S = 60.0
# Module-level so that tests patch them and never really wait.
_clock = time.monotonic
_sleep = time.sleep


class LangfuseError(Exception):
    """The text is "HTTP <status>" or an exception type name."""


@dataclass(frozen=True)
class Score:
    id: str
    trace_id: str
    observation_id: str  # the root span: Langfuse averages by experiment only with it
    name: str
    value: float | str  # str is sent as TEXT, anything else as NUMERIC
    environment: str = EVAL_ENVIRONMENT


def _unexpected() -> LangfuseError:
    return LangfuseError("unexpected response")


class LangfuseApi:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client
        self._sent: deque[float] = deque()

    @classmethod
    def from_env(cls, env: Mapping[str, str], transport: httpx.BaseTransport | None = None) -> Self:
        endpoint, parsed = otlp_target(env)
        headers = {k.lower(): v for k, v in parsed.items() if k.lower() in _KEPT_HEADERS}
        if "authorization" not in headers:
            raise TracingConfigError(f"{_HEADERS_VARIABLE} has no Authorization header")
        parts = urlsplit(endpoint)
        # hostname drops the brackets of an IPv6 address and the user info of the URL.
        name = parts.hostname or ""
        host = f"{parts.scheme}://{f'[{name}]' if ':' in name else name}"
        host += f":{parts.port}" if parts.port else ""
        # A redirect would send the key to whichever host it names.
        client = httpx.Client(
            base_url=host, headers=headers, transport=transport, follow_redirects=False
        )
        return cls(client)

    def check_access(self) -> None:
        """Fails early on a wrong key or host. The endpoint requires a start time."""
        since = datetime.now(UTC) - timedelta(days=1)
        self._send(
            "GET",
            "/api/public/experiments",
            params={"limit": 1, "fromStartTime": since.isoformat()},
            retry=True,
        )

    def send_scores(self, scores: Sequence[Score], timeout_s: float = 5.0) -> int:
        """Returns how many scores Langfuse rejected. A failed send is not repeated."""
        body = [_score_body(s) for s in scores]
        response = self._send("POST", "/api/public/scores", json=body, timeout=timeout_s)
        if response.status_code != 207:
            return 0
        body = _json(response)
        rejected = body.get("rejected") if isinstance(body, dict) else None
        if not isinstance(rejected, int) or isinstance(rejected, bool):
            raise _unexpected()
        return rejected

    def list_spans(
        self,
        *,
        start: datetime,
        end: datetime,
        trace_id: str | None = None,
        name: str | None = None,
    ) -> list[dict[str, Any]]:
        """All observations that started in the window, newest first."""
        params: dict[str, Any] = {
            "fromStartTime": start.isoformat(),
            "toStartTime": end.isoformat(),
            "limit": _PAGE_SIZE,
            "fields": _SPAN_FIELDS,
            "expandMetadata": _EXPANDED_METADATA,
        }
        if name is not None:
            params["name"] = name
        if trace_id is not None:
            params["traceId"] = trace_id
        spans: list[dict[str, Any]] = []
        seen: set[str] = set()
        while True:
            self._throttle()
            body = _json(
                self._send(
                    "GET",
                    "/api/public/v2/observations",
                    params=params,
                    timeout=_SPANS_TIMEOUT,
                    retry=True,
                )
            )
            data = body.get("data") if isinstance(body, dict) else None
            if not isinstance(data, list):
                raise _unexpected()
            spans.extend(data)
            meta = body.get("meta")
            cursor = meta.get("cursor") if isinstance(meta, dict) else None
            if not cursor:
                return spans
            # A cursor that comes back again would loop for ever.
            if not isinstance(cursor, str) or cursor in seen:
                raise _unexpected()
            seen.add(cursor)
            params = {**params, "cursor": cursor}

    def query_metrics(self, query: Mapping[str, Any]) -> list[dict[str, Any]]:
        params = {"query": jsonlib.dumps(query)}
        body = _json(self._send("GET", "/api/public/v2/metrics", params=params, retry=True))
        rows = body.get("data") if isinstance(body, dict) else None
        if not isinstance(rows, list) or not all(isinstance(row, dict) for row in rows):
            raise _unexpected()
        return rows

    def _throttle(self) -> None:
        now = _clock()
        while self._sent and now - self._sent[0] >= _WINDOW_S:
            self._sent.popleft()
        if len(self._sent) >= _REQUESTS_PER_WINDOW:
            _sleep(self._sent[0] + _WINDOW_S - now)
            now = _clock()
            while self._sent and now - self._sent[0] >= _WINDOW_S:
                self._sent.popleft()
        self._sent.append(now)

    def close(self) -> None:
        self._client.close()

    def _send(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        params: Mapping[str, Any] | None = None,
        timeout: float | httpx.Timeout = _REQUEST_TIMEOUT_S,
        retry: bool = False,
    ) -> httpx.Response:
        tries = _MAX_TRIES if retry else 1
        for attempt in range(1, tries + 1):
            failure: str | None = None
            try:
                response = self._client.request(
                    method, path, json=json, params=params, timeout=timeout
                )
            # Also an invalid URL and a NaN in the body, which are not HTTP errors.
            except Exception as error:
                failure = type(error).__name__
            if failure is not None:
                # Raised outside the except block so that no chained error keeps the URL.
                raise LangfuseError(failure)
            if response.status_code == 429 and attempt < tries:
                time.sleep(_retry_wait(response))
                continue
            if response.status_code >= 300:
                raise LangfuseError(f"HTTP {response.status_code}")
            return response
        raise AssertionError("unreachable")


def _retry_wait(response: httpx.Response) -> float:
    try:
        wait = float(response.headers.get("Retry-After", _DEFAULT_WAIT_S))
    except ValueError:
        wait = _DEFAULT_WAIT_S
    if math.isnan(wait):
        wait = _DEFAULT_WAIT_S
    return min(max(wait, 0.0), _MAX_WAIT_S)


def _score_body(score: Score) -> dict[str, Any]:
    is_text = isinstance(score.value, str)
    return {
        "id": score.id,
        "traceId": score.trace_id,
        "observationId": score.observation_id,
        "name": score.name,
        "value": score.value[:_MAX_TEXT] if isinstance(score.value, str) else score.value,
        "dataType": "TEXT" if is_text else "NUMERIC",
        "environment": score.environment,
    }


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise _unexpected() from None
