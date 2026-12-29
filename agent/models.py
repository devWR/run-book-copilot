from dataclasses import dataclass, field
from typing import Literal

from core.usage import Usage
from rag.models import CheckedAnswer

StopReason = Literal["answered", "max_calls", "token_budget", "repeat", "model_error", "blocked"]


@dataclass(frozen=True)
class Step:
    call_index: int
    tool: str
    server: str
    args_hash: str
    result_chars: int
    error: bool
    skipped: bool
    cite: str | None
    # Which model call asked for the tool, counted from 1.
    model_call: int = 0
    # The loop made this call by itself, so it says nothing about what the model chose.
    prefetched: bool = False
    # A guard kept back all of the result, or some chunks of a runbook result.
    withheld: bool = False


@dataclass
class AgentResult:
    answer: CheckedAnswer
    stop_reason: StopReason
    steps: list[Step] = field(default_factory=list)
    evidence: dict[str, str] = field(default_factory=dict)
    model_calls: int = 0
    total_tokens: int = 0
    wall_seconds: float = 0.0
    trace_id: str | None = None
    # None when the model client does not count tokens.
    usage: dict[str, Usage] | None = None
    # Which guards acted on this run, by name.
    guard_events: tuple[str, ...] = ()
    # The shield was asked and did not answer, so something was used without its verdict.
    guard_unavailable: bool = False
