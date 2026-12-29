from dataclasses import dataclass, field
from typing import Literal

from rag.models import CheckedAnswer

StopReason = Literal["answered", "max_calls", "token_budget", "repeat", "model_error"]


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
