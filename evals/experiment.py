"""Shows an eval run in Langfuse as an experiment: one dataset item per case, scores on its trace.

The run's own result never depends on Langfuse: scoring and finishing do not raise, and a warning
holds only an HTTP status or an exception type, never a URL, a header or an exception message.
"""

import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from contextlib import AbstractContextManager
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Self
from urllib.parse import urlsplit

from core.tracing import (
    ExperimentItem,
    TracingConfigError,
    configure_tracing,
    experiment_item,
    export_failed,
    flush_tracing,
    otlp_target,
)
from evals.gate_scoring import CaseOutcome
from evals.langfuse_api import LangfuseApi, LangfuseError, Score

if TYPE_CHECKING:
    # agent_eval imports this module.
    from evals.agent_eval import RunRecord

GATE_DATASET, AGENT_DATASET = "retrieval-cases", "agent-cases"

_EVAL_ENVIRONMENT = "eval"
_FLUSH_TIMEOUT_S = 5.0
_REQUEST_TIMEOUT_S = 5.0
# One failed request can be a hiccup. Two in a row mean Langfuse is down, and each further
# request would only make the run wait for a timeout.
_MAX_FAILURES_IN_A_ROW = 2
# Langfuse allows 30 score requests a minute, so queued scores share requests.
_MAX_SCORES_PER_REQUEST = 100
# One wait per retry: a rate limit or a short outage should not lose a batch.
_RETRY_WAITS_S = (1.0, 4.0)
_TRACES_PATH = "/v1/traces"
_SCORE_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_DNS, "evals.runbook-copilot")
_clock = time.monotonic
_sleep = time.sleep


class ExperimentSetupError(Exception):
    """Safe to print."""


@dataclass(frozen=True)
class CaseItem:
    case_id: str
    question: str
    expected_output: str | None
    metadata: Mapping[str, str]  # case type or fault


def start(service_name: str, env: Mapping[str, str]) -> tuple[LangfuseApi, dict[str, str]]:
    """Checks the Langfuse variables and turns tracing on. Returns the client and the environment.

    Spans carry the environment name, so a run is kept apart from real traffic. The caller passes
    the returned environment on to the MCP servers it starts.
    """
    eval_env = {**env, "DEPLOYMENT_ENVIRONMENT": _EVAL_ENVIRONMENT}
    try:
        endpoint, _ = otlp_target(eval_env)
        # The access check uses only the host, so it passes when the traces have nowhere to go.
        if not urlsplit(endpoint).path.endswith(_TRACES_PATH):
            raise TracingConfigError(
                f"the path of OTEL_EXPORTER_OTLP_TRACES_ENDPOINT must end in {_TRACES_PATH}"
            )
        api = LangfuseApi.from_env(eval_env)
    except TracingConfigError as exc:
        raise ExperimentSetupError(str(exc)) from None
    except Exception as exc:
        raise ExperimentSetupError(f"Langfuse setup failed with {type(exc).__name__}") from None
    if not configure_tracing(service_name, eval_env):
        api.close()
        raise ExperimentSetupError(
            "tracing is off, so the run would not show in Langfuse: set the "
            "OTEL_EXPORTER_OTLP_TRACES_* variables and do not set OTEL_SDK_DISABLED"
        )
    return api, eval_env


def stop(api: LangfuseApi) -> None:
    """The end of what `start` began: closes the client and sends the last spans."""
    try:
        api.close()
    except Exception as exc:
        _print(f"closing the client failed with {type(exc).__name__}")
    finally:
        flush_tracing(_FLUSH_TIMEOUT_S)


def experiment_name(command: str, set_name: str, version: str, now: datetime) -> str:
    return f"{command}-{set_name}-{version}-{now.astimezone(UTC):%Y%m%dT%H%M%SZ}"


def gate_scores(outcome: CaseOutcome) -> dict[str, float]:
    if not outcome.answerable:
        return {} if outcome.refused_ok is None else {"refused_ok": float(outcome.refused_ok)}
    scores = {"hit": float(outcome.hit), "answered": float(outcome.answered)}
    optional = {
        "ragas_faithfulness": outcome.ragas_faithfulness,
        "deepeval_faithfulness": outcome.deepeval_faithfulness,
        "correct": None if outcome.correct is None else float(outcome.correct),
    }
    return scores | {name: value for name, value in optional.items() if value is not None}


def agent_scores(record: "RunRecord") -> dict[str, float | str]:
    if record.error is not None:
        # The run record counts it as failed too. Left out, a crashing agent would look better.
        return {"passed": 0.0, "case_error": record.error}
    return {
        "passed": float(record.passed),
        "diagnosis_ok": float(record.diagnosis_ok),
        "tool_fraction": float(record.tool_score["fraction"]),
        "evidence_fraction": record.evidence_fraction,
    }


def _warn(error: Exception) -> str:
    return str(error) if isinstance(error, LangfuseError) else type(error).__name__


class Experiment:
    def __init__(
        self, api: LangfuseApi, name: str, dataset: str, cases: Sequence[CaseItem]
    ) -> None:
        self.name = name
        self._api = api
        self._dataset = dataset
        self._cases = {case.case_id: case for case in cases}
        self._queue: list[Score] = []
        self._failures_in_a_row = 0
        self._incomplete = False

    @classmethod
    def open(cls, api: LangfuseApi, name: str, dataset: str, cases: Sequence[CaseItem]) -> Self:
        try:
            api.check_access()
        except LangfuseError as exc:
            raise ExperimentSetupError(f"Langfuse access check failed: {exc}") from None
        return cls(api, name, dataset, cases)

    def item(self, case_id: str, repeat: int = 0) -> AbstractContextManager[ExperimentItem]:
        case = self._cases[case_id]
        return experiment_item(
            ExperimentItem(
                experiment_id=self.name,
                experiment_name=self.name,
                dataset_id=self._dataset,
                item_id=case_id,
                expected_output=case.expected_output,
                metadata={"repeat": str(repeat), **case.metadata},
            )
        )

    def score(self, item: ExperimentItem, scores: Mapping[str, float | str]) -> None:
        try:
            # Langfuse averages a score by experiment only if it names the root span.
            if not scores:
                return
            if item.trace_id is None or item.observation_id is None:
                self.mark_incomplete(f"{item.item_id} has no trace, so its scores are missing")
                return
            repeat = item.metadata["repeat"]
            batch = [
                Score(
                    _score_id(self.name, item.item_id, repeat, name),
                    item.trace_id,
                    item.observation_id,
                    name,
                    value,
                )
                for name, value in scores.items()
            ]
            if self._failures_in_a_row >= _MAX_FAILURES_IN_A_ROW:
                self._queue.extend(batch)
            elif not self._send(batch, _REQUEST_TIMEOUT_S):
                self._queue.extend(batch)
        except Exception as exc:
            self._incomplete = True
            _print(f"scoring {item.item_id} failed with {type(exc).__name__}")

    def mark_incomplete(self, reason: str) -> None:
        """For a case that the run record has and Langfuse does not."""
        self._incomplete = True
        _print(reason)

    def finish(self, retry_s: float = 30.0) -> bool:
        """Flushes the spans and sends the queued scores. True if everything arrived.

        Spans that an MCP server failed to send are not known here: it exports them itself.
        """
        try:
            if not flush_tracing(_FLUSH_TIMEOUT_S):
                self._incomplete = True
                _print("the spans were not all sent in time")
            if export_failed():
                self._incomplete = True
                _print("some spans were not accepted, so their traces are missing")
            deadline = _clock() + retry_s
            failures = 0
            while self._queue:
                left = deadline - _clock()
                if left <= 0:
                    self._incomplete = True
                    _print(f"{len(self._queue)} scores were not sent in time")
                    break
                batch = self._queue[:_MAX_SCORES_PER_REQUEST]
                del self._queue[:_MAX_SCORES_PER_REQUEST]
                if self._send(batch, min(_REQUEST_TIMEOUT_S, left)):
                    failures = 0
                elif failures < len(_RETRY_WAITS_S):
                    # Back in the queue before the wait, so an interrupt does not lose it. Score
                    # ids are fixed, so a batch that did arrive is not counted twice.
                    self._queue[:0] = batch
                    _sleep(max(0.0, min(_RETRY_WAITS_S[failures], deadline - _clock())))
                    failures += 1
                else:
                    self._incomplete = True
                    _print(f"{len(batch)} scores were not sent")
                    failures = 0
        except Exception as exc:
            self._incomplete = True
            _print(f"finishing failed with {type(exc).__name__}")
        return not self._incomplete

    def _send(self, batch: list[Score], timeout_s: float) -> bool:
        """False if the request failed and the batch can be sent again."""
        try:
            rejected = self._api.send_scores(batch, timeout_s)
        except Exception as exc:
            self._failures_in_a_row += 1
            _print(f"a score request failed: {_warn(exc)}")
            return False
        except BaseException:
            # An interrupt ends the run, but `finish` still runs and must know of these scores.
            self._queue.extend(batch)
            raise
        self._failures_in_a_row = 0
        if rejected:
            # Sent again, it would be rejected again.
            self._incomplete = True
            _print(f"Langfuse rejected {rejected} scores")
        return True


def _score_id(experiment: str, case_id: str, repeat: str, name: str) -> str:
    # NUL cannot be in any part, so different parts never give the same text.
    return str(uuid.uuid5(_SCORE_NAMESPACE, "\0".join((experiment, case_id, repeat, name))))


def _print(text: str) -> None:
    print(f"warning: langfuse: {text}", file=sys.stderr)
