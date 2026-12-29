"""A small Langfuse REST client for datasets and scores.

Errors carry only an HTTP status or an exception type name: the text of a connection error holds
the URL, and the headers hold the key.
"""

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self
from urllib.parse import quote, urlsplit

import httpx

from core.tracing import TracingConfigError, otlp_target

_HEADERS_VARIABLE = "OTEL_EXPORTER_OTLP_TRACES_HEADERS"
_KEPT_HEADERS = ("authorization", "langfuse-project-id")
_DATASET_TIMEOUT_S = 10.0
_MAX_TRIES = 3
_DEFAULT_WAIT_S = 1.0
_MAX_WAIT_S = 10.0
_MAX_TEXT = 500


class LangfuseError(Exception):
    """The text is "HTTP <status>" or an exception type name."""


@dataclass(frozen=True)
class Score:
    id: str
    trace_id: str
    name: str
    value: float | str  # str is sent as TEXT, anything else as NUMERIC


def _unexpected() -> LangfuseError:
    return LangfuseError("unexpected response")


class LangfuseApi:
    def __init__(self, client: httpx.Client) -> None:
        self._client = client

    @classmethod
    def from_env(cls, env: Mapping[str, str], transport: httpx.BaseTransport | None = None) -> Self:
        endpoint, parsed = otlp_target(env)
        headers = {k.lower(): v for k, v in parsed.items() if k.lower() in _KEPT_HEADERS}
        if "authorization" not in headers:
            raise TracingConfigError(f"{_HEADERS_VARIABLE} has no Authorization header")
        parts = urlsplit(endpoint)
        host = f"{parts.scheme}://{parts.hostname}" + (f":{parts.port}" if parts.port else "")
        # A redirect would send the key to whichever host it names.
        client = httpx.Client(
            base_url=host, headers=headers, transport=transport, follow_redirects=False
        )
        return cls(client)

    def ensure_dataset(self, name: str) -> str:
        # The docs do not say whether creating an existing name is accepted, so read first.
        response = self._send(
            "GET", f"/api/public/v2/datasets/{quote(name, safe='')}", retry=True, allow_404=True
        )
        if response.status_code == 404:
            response = self._send(
                "POST", "/api/public/v2/datasets", json={"name": name}, retry=True
            )
        return _field(response, "id")

    def upsert_item(
        self,
        dataset: str,
        item_id: str,
        question: str,
        expected_output: str | None,
        metadata: Mapping[str, str],
    ) -> None:
        body: dict[str, Any] = {
            "datasetName": dataset,
            "id": item_id,
            "input": question,
            "metadata": dict(metadata),
        }
        if expected_output is not None:
            body["expectedOutput"] = expected_output
        self._send("POST", "/api/public/dataset-items", json=body, retry=True)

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

    def close(self) -> None:
        self._client.close()

    def _send(
        self,
        method: str,
        path: str,
        *,
        json: Any = None,
        timeout: float = _DATASET_TIMEOUT_S,
        retry: bool = False,
        allow_404: bool = False,
    ) -> httpx.Response:
        tries = _MAX_TRIES if retry else 1
        for attempt in range(1, tries + 1):
            failure: str | None = None
            try:
                response = self._client.request(method, path, json=json, timeout=timeout)
            except httpx.HTTPError as error:
                failure = type(error).__name__
            if failure is not None:
                # Raised outside the except block so that no chained error keeps the URL.
                raise LangfuseError(failure)
            if response.status_code == 429 and attempt < tries:
                time.sleep(_retry_wait(response))
                continue
            if response.status_code == 404 and allow_404:
                return response
            if response.status_code >= 300:
                raise LangfuseError(f"HTTP {response.status_code}")
            return response
        raise AssertionError("unreachable")


def _retry_wait(response: httpx.Response) -> float:
    try:
        wait = float(response.headers.get("Retry-After", _DEFAULT_WAIT_S))
    except ValueError:
        wait = _DEFAULT_WAIT_S
    return min(max(wait, 0.0), _MAX_WAIT_S)


def _score_body(score: Score) -> dict[str, Any]:
    is_text = isinstance(score.value, str)
    return {
        "id": score.id,
        "traceId": score.trace_id,
        "name": score.name,
        "value": score.value[:_MAX_TEXT] if isinstance(score.value, str) else score.value,
        "dataType": "TEXT" if is_text else "NUMERIC",
        "environment": "eval",
    }


def _json(response: httpx.Response) -> Any:
    try:
        return response.json()
    except ValueError:
        raise _unexpected() from None


def _field(response: httpx.Response, key: str) -> str:
    body = _json(response)
    value = body.get(key) if isinstance(body, dict) else None
    if not isinstance(value, str) or not value:
        raise _unexpected()
    return value
