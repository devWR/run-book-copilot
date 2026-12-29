import re
from collections.abc import Callable, Iterator, Mapping
from itertools import count
from typing import Any, Literal

import httpx

from core.redact import (
    SECRET_MARK,
    is_key_line,
    is_secret_key,
    opens_private_key,
    redact_field,
    redact_secrets,
)
from core.tracing import span
from mcp_servers.telemetry.summarise import one_line

Backend = Literal["prometheus", "loki", "tempo"]

# One pattern per path, matched in full, so a path cannot smuggle in extra segments.
_ALLOWED: dict[str, tuple[re.Pattern[str], ...]] = {
    "prometheus": (
        re.compile(r"/api/v1/query_range"),
        re.compile(r"/api/v1/query"),
        re.compile(r"/api/v1/label/service_name/values"),
    ),
    "loki": (re.compile(r"/loki/api/v1/query_range"),),
    "tempo": (
        re.compile(r"/api/search"),
        re.compile(r"/api/traces/[0-9a-fA-F]{16,32}"),
    ),
}

# Only these accept a server-side timeout, so the backend stops the query itself.
_TIMEOUT_PARAM_PATHS = frozenset({"/api/v1/query_range", "/api/v1/query"})

_BACKEND_MESSAGE_CHARS = 300


class RefusedRequest(Exception):
    """The request is outside what this client may send. Raised before any I/O."""


class BackendError(Exception):
    """The message is safe to show a model: no URL, host or key."""


class ReadOnlyClient:
    def __init__(
        self,
        base_urls: Mapping[Backend, str],
        timeout_s: float,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._base_urls: dict[str, str] = dict(base_urls)
        self._timeout_s = timeout_s
        # trust_env=False so a proxy variable in the environment cannot reroute requests.
        self._client = httpx.Client(
            timeout=timeout_s, follow_redirects=False, transport=transport, trust_env=False
        )

    def close(self) -> None:
        self._client.close()

    def send(
        self,
        method: str,
        backend: str,
        path: str,
        params: Mapping[str, str | int | float] | None = None,
    ) -> httpx.Response:
        if method.upper() != "GET":
            raise RefusedRequest("only GET requests are allowed")
        patterns = _ALLOWED.get(backend)
        base = self._base_urls.get(backend)
        if patterns is None or base is None:
            raise RefusedRequest("unknown backend")
        if not any(p.fullmatch(path) for p in patterns):
            raise RefusedRequest("path is not on the allowlist")

        query: dict[str, str | int | float] = dict(params or {})
        if backend == "prometheus" and path in _TIMEOUT_PARAM_PATHS:
            query.setdefault("timeout", f"{self._timeout_s:g}s")

        # The address stays out of traces. The agent's tool span already has the query.
        attributes = {"http.request.method": "GET", "url.path": path, "copilot.backend": backend}
        try:
            with span(f"GET {backend}", "span", attributes) as current:
                response = self._client.get(base.rstrip("/") + path, params=query)
                current.set_attribute("http.response.status_code", response.status_code)
                return response
        except httpx.TimeoutException:
            raise BackendError("the backend timed out") from None
        except httpx.InvalidURL:
            raise BackendError("the backend address is not configured correctly") from None
        except httpx.HTTPError:
            raise BackendError("the backend could not be reached") from None

    def get_json(
        self,
        backend: str,
        path: str,
        params: Mapping[str, str | int | float] | None = None,
        *,
        redact: bool = True,
    ) -> Any:
        """The answer without the secrets in its texts. A caller has to ask for them to stay."""
        response = self.send("GET", backend, path, params)
        status = response.status_code
        if status == 400:
            raise BackendError(
                f"the backend rejected the query: {_backend_message(response, redact)}"
            )
        if 300 <= status < 400:
            raise BackendError("the backend answered with a redirect, which is not followed")
        if status == 404 and path.startswith("/api/traces/"):
            raise BackendError("not found (the trace may have expired)")
        if status >= 400:
            raise BackendError(f"the backend returned status {status}")
        try:
            body = response.json()
        except ValueError:
            raise BackendError("the backend returned a body that is not JSON") from None
        # Here and not in the summary: a cut or a replaced digit hides a secret from the patterns.
        return _without_secrets(body) if redact else body


def _without_secrets(body: Any) -> Any:
    if not any(opens_private_key(text) for text in _texts(body)):
        return _map_texts(body, redact_secrets)
    # A log collector may store a printed key as one entry per line, and in any order, so no
    # single text shows that it belongs to a key.
    return _map_texts(body, lambda t: SECRET_MARK if is_key_line(t) else redact_secrets(t))


def _texts(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, list):
        for item in value:
            yield from _texts(item)
    elif isinstance(value, dict):
        yield from value
        for item in value.values():
            yield from _texts(item)


def _map_texts(value: Any, clean: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return clean(value)
    if isinstance(value, list):
        return [_map_texts(v, clean) for v in value]
    if not isinstance(value, dict):
        return value
    out: dict[str, Any] = {}
    numbers = count(2)
    # A trace holds an attribute as {"key": "db.password", "value": {"stringValue": "..."}}.
    attribute = value.get("key")
    for key, item in value.items():
        name = clean(key)
        # Two keys can be equal once their secrets are gone. A number keeps both entries.
        while name in out:
            name = f"{name} ({next(numbers)})"
        # The value alone does not look like a secret, so its name has to decide.
        field = attribute if key == "value" and isinstance(attribute, str) else key
        secret = is_secret_key(field)
        out[name] = _hide_values(field, item, clean) if secret else _map_texts(item, clean)
    return out


def _hide_values(field: str, value: Any, clean: Callable[[str], str]) -> Any:
    if isinstance(value, list):
        return [_hide_values(field, v, clean) for v in value]
    if isinstance(value, dict):
        # The keys stay, because the shape of the answer is what the summary reads.
        return {clean(k): _hide_values(field, v, clean) for k, v in value.items()}
    return value if value is None else redact_field(field, value)


def _backend_message(response: httpx.Response, redact: bool) -> str:
    # Prometheus puts the reason in {"error": ...}; Loki and Tempo answer with plain text.
    try:
        body = response.json()
    except ValueError:
        body = None
    text = body.get("error") if isinstance(body, dict) else None
    if not isinstance(text, str):
        text = response.text
    if redact:
        text = redact_secrets(text)
    return one_line(text.strip(), _BACKEND_MESSAGE_CHARS) or "no detail given"
