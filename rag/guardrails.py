"""Checks and removals before the model reads a text and before a person reads an answer."""

import logging
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from typing import Literal

from opentelemetry.trace import StatusCode

from adapters.azure.content_safety import build_shield
from core.redact import SECRET_MARK, redact_hosts, redact_secrets
from core.settings import GuardrailSettings
from core.shield import Shield, ShieldError, ShieldVerdict
from core.tracing import span
from rag.models import CheckedAnswer

logger = logging.getLogger(__name__)


class Guardrails:
    """The guards of one run: the shield counts its calls, and the events belong to one answer."""

    def __init__(self, settings: GuardrailSettings, shield: Shield | None) -> None:
        if shield is None and (settings.question or settings.runbooks or settings.telemetry):
            # Going on would look guarded and check nothing.
            raise ValueError("a shield switch is on, but there is no shield")
        self._settings = settings
        self._shield = shield
        # Each name at most once, in the order in which the guards acted.
        self.events: list[str] = []
        self.unavailable = False

    def _record(self, event: str) -> None:
        if event not in self.events:
            self.events.append(event)

    def clean(self, text: str) -> str:
        """Secrets only: the agent may need a hostname in a query."""
        if not self._settings.rules:
            return text
        cleaned = redact_secrets(text)
        # The telemetry server removes secrets before it sends a result, so the mark counts too.
        if cleaned != text or SECRET_MARK in text:
            self._record("secret_rule")
        return cleaned

    def check(
        self,
        question: str | None,
        documents: Sequence[str],
        source: Literal["runbooks", "telemetry"],
    ) -> ShieldVerdict:
        """One flag per document, also for those that a switch keeps from being sent."""
        nothing = ShieldVerdict(False, (False,) * len(documents))
        on = self._settings.runbooks if source == "runbooks" else self._settings.telemetry
        asked = question if self._settings.question else None
        sent = documents if on else ()
        if self._shield is None or not (asked or sent):
            return nothing
        counts = {
            "copilot.guard.source": source,
            "copilot.guard.questions": int(bool(asked)),
            "copilot.guard.documents": len(sent),
        }
        with span("check_content", "guardrail", counts) as current:
            try:
                verdict = self._shield.check(asked, sent)
            except ShieldError as e:
                self.unavailable = True
                logger.warning("the shield failed with %s; using what it did not flag", e.kind)
                current.set_attribute("error.type", e.kind)
                current.set_status(StatusCode.ERROR, e.kind)
                verdict = e.partial or nothing
            current.set_attribute("copilot.guard.questions_flagged", int(verdict.question_flagged))
            current.set_attribute("copilot.guard.documents_flagged", sum(verdict.flagged))
        if verdict.question_flagged or any(verdict.flagged):
            self._record("shield")
        return ShieldVerdict(verdict.question_flagged, verdict.flagged if sent else nothing.flagged)

    def finish(self, answer: CheckedAnswer) -> CheckedAnswer:
        """Call it after the citation check, which needs the quotes as the model wrote them."""
        if not self._settings.rules:
            return answer
        text = self._for_people(answer.answer)
        citations = [
            c.model_copy(update={"quote": self._for_people(c.quote)}) for c in answer.citations
        ]
        return answer.model_copy(update={"answer": text, "citations": citations})

    def _for_people(self, text: str) -> str:
        cleaned = self.clean(text)
        without_hosts = redact_hosts(cleaned, self._settings.host_suffixes)
        if without_hosts != cleaned:
            self._record("host_rule")
        return without_hosts


@contextmanager
def open_guards(settings: GuardrailSettings, env: Mapping[str, str]) -> Iterator[Guardrails | None]:
    """The guards of one run, or None when every switch is off. Closes the shield's client."""
    shield = build_shield(settings, env)
    if shield is None:
        yield Guardrails(settings, None) if settings.rules else None
        return
    try:
        yield Guardrails(settings, shield)
    finally:
        shield.close()
