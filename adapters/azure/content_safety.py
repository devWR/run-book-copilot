import threading
from collections.abc import Mapping, Sequence
from typing import Any
from urllib.parse import urlsplit

import httpx

from core.settings import GuardrailSettings, SettingsError
from core.shield import ShieldError, ShieldVerdict

API_VERSION = "2024-09-01"
MAX_PROMPT_CHARS = 10_000
MAX_DOCUMENTS_CHARS = 10_000
MAX_DOCUMENTS = 5
# A cut that falls inside an attack leaves part of it in each piece. The overlap puts that part
# whole into at least one of them.
OVERLAP_CHARS = 200


def _pieces(text: str) -> list[str]:
    """Never drops text: an attack could sit in whatever was cut off."""
    if len(text) <= MAX_PROMPT_CHARS:
        return [text]
    step = MAX_PROMPT_CHARS - OVERLAP_CHARS
    starts = range(0, len(text) - OVERLAP_CHARS, step)
    return [text[s : s + MAX_PROMPT_CHARS] for s in starts]


def _attack(node: Any) -> bool:
    value = node.get("attackDetected") if isinstance(node, dict) else None
    if not isinstance(value, bool):
        raise ShieldError("MalformedResponse")
    return value


class AzureShield:
    """Azure Content Safety Prompt Shields. One instance per run; threads may share it."""

    def __init__(
        self,
        endpoint: str,
        api_key: str,
        timeout_s: float,
        max_calls: int,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self._url = f"{endpoint.rstrip('/')}/contentsafety/text:shieldPrompt"
        self._max_calls = max_calls
        self._calls = 0
        self._lock = threading.Lock()
        # No redirects: a redirect would send the key to another host.
        self._http = httpx.Client(
            headers={"Ocp-Apim-Subscription-Key": api_key},
            timeout=timeout_s,
            follow_redirects=False,
            transport=transport,
        )

    def check(self, question: str | None, documents: Sequence[str]) -> ShieldVerdict:
        question_pieces = _pieces(question) if question and question.strip() else []
        # (index of the document, piece), so blank documents keep their place and stay unflagged.
        doc_pieces = [(i, p) for i, d in enumerate(documents) if d.strip() for p in _pieces(d)]
        batches = self._batches(doc_pieces)

        question_flagged = False
        flagged = [False] * len(documents)
        for n in range(max(len(question_pieces), len(batches))):
            prompt = question_pieces[n] if n < len(question_pieces) else ""
            batch = batches[n] if n < len(batches) else []
            result = self._call(prompt, [p for _, p in batch])
            if prompt:
                question_flagged |= _attack(result.get("userPromptAnalysis"))
            analysis = result.get("documentsAnalysis", [])
            if not isinstance(analysis, list) or len(analysis) != len(batch):
                raise ShieldError("MalformedResponse")
            for (index, _), item in zip(batch, analysis, strict=True):
                flagged[index] |= _attack(item)
        return ShieldVerdict(question_flagged, tuple(flagged))

    @staticmethod
    def _batches(pieces: list[tuple[int, str]]) -> list[list[tuple[int, str]]]:
        batches: list[list[tuple[int, str]]] = []
        size = 0
        for item in pieces:
            fits = batches and len(batches[-1]) < MAX_DOCUMENTS
            if fits and size + len(item[1]) <= MAX_DOCUMENTS_CHARS:
                batches[-1].append(item)
                size += len(item[1])
            else:
                batches.append([item])
                size = len(item[1])
        return batches

    def _call(self, prompt: str, documents: list[str]) -> dict[str, Any]:
        # Counted before the request, so a failing request still spends the allowance.
        with self._lock:
            if self._calls >= self._max_calls:
                raise ShieldError("CallLimit")
            self._calls += 1
        try:
            response = self._http.post(
                self._url,
                params={"api-version": API_VERSION},
                json={"userPrompt": prompt, "documents": documents},
            )
        except httpx.HTTPError as exc:
            raise ShieldError(type(exc).__name__) from None
        if response.status_code != 200:
            raise ShieldError(f"HTTP{response.status_code}")
        try:
            body = response.json()
        except ValueError:
            raise ShieldError("MalformedResponse") from None
        if not isinstance(body, dict):
            raise ShieldError("MalformedResponse")
        return body


def build_shield(settings: GuardrailSettings, env: Mapping[str, str]) -> AzureShield | None:
    if not (settings.question or settings.runbooks or settings.telemetry):
        return None
    values: dict[str, str] = {}
    for var in ("CONTENT_SAFETY_ENDPOINT", "CONTENT_SAFETY_API_KEY"):
        value = env.get(var, "").strip()
        if not value:
            raise SettingsError(f"missing environment variable {var}")
        values[var] = value
    parts = urlsplit(values["CONTENT_SAFETY_ENDPOINT"])
    if parts.scheme != "https" or not parts.hostname:
        raise SettingsError("CONTENT_SAFETY_ENDPOINT must be an https URL")
    return AzureShield(
        values["CONTENT_SAFETY_ENDPOINT"],
        values["CONTENT_SAFETY_API_KEY"],
        settings.timeout_s,
        settings.max_calls,
    )
