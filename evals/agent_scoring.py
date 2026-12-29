import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from agent.models import Step
from rag.models import CheckedAnswer

RUNBOOK_SERVER = "runbook_search"
TELEMETRY_SERVER = "telemetry"
MIN_CASES_PER_FAULT = 2
MIN_FAULTS = 3
MIN_REPEATS = 2
# Runbook chunk ids look like "runbooks/a.md#0"; a telemetry cite is "tool_name#call".
_TELEMETRY_CITE = re.compile(r"^[a-z_]+#\d+$")
# What the telemetry tools return when nothing matched. Such a result shows something was not
# seen, which cannot prove a cause, so it must not count as evidence.
_EMPTY_RESULT = re.compile(
    r"^\s*(no data|no log lines matched|no traces matched|no services found)", re.IGNORECASE
)


@dataclass(frozen=True)
class ToolScore:
    fraction: float
    both_servers: bool
    errored: int


def tool_choice(steps: Sequence[Step], expect_tools: Sequence[str]) -> ToolScore:
    """Scores what the model chose. Calls the loop made by itself are neither wanted nor counted."""
    made = [s for s in steps if not s.skipped]
    chosen = [s for s in made if not s.prefetched]
    called = {s.tool for s in chosen}
    # A prefetched runbook search was still read. A prefetched service list is not telemetry use.
    servers = {s.server for s in made if not s.prefetched or s.server == RUNBOOK_SERVER}
    wanted = set(expect_tools) - {s.tool for s in made if s.prefetched}
    return ToolScore(
        fraction=len(wanted & called) / len(wanted) if wanted else 1.0,
        both_servers={RUNBOOK_SERVER, TELEMETRY_SERVER} <= servers,
        errored=sum(s.error for s in made),
    )


def _telemetry_citations(answer: CheckedAnswer, evidence: Mapping[str, str]) -> list[str]:
    return [
        c.chunk_id
        for c in answer.citations
        if _TELEMETRY_CITE.match(c.chunk_id)
        and not _EMPTY_RESULT.match(evidence.get(c.chunk_id, ""))
    ]


def valid_telemetry_citations(answer: CheckedAnswer, evidence: Mapping[str, str]) -> int:
    return len(_telemetry_citations(answer, evidence))


def evidence_found(
    answer: CheckedAnswer, evidence: Mapping[str, str], expect_evidence: Sequence[str]
) -> float:
    cited = " ".join(evidence.get(k, "") for k in _telemetry_citations(answer, evidence)).lower()
    if not cited or not expect_evidence:
        return 0.0
    return sum(e.lower() in cited for e in expect_evidence) / len(expect_evidence)


def case_passes(diagnosis_ok: bool, answer: CheckedAnswer, evidence: Mapping[str, str]) -> bool:
    return diagnosis_ok and valid_telemetry_citations(answer, evidence) >= 1


def fault_results(
    passed: Mapping[tuple[str, str], Sequence[bool]], repeats: int
) -> dict[str, bool]:
    """A case passes only if every one of its repeats ran and passed."""
    per_fault: dict[str, list[bool]] = {}
    for (fault, _case), runs in passed.items():
        per_fault.setdefault(fault, []).append(len(runs) == repeats and all(runs))
    return {f: sum(cases) >= MIN_CASES_PER_FAULT for f, cases in per_fault.items()}


def milestone_met(by_fault: Mapping[str, bool]) -> bool:
    return sum(by_fault.values()) >= MIN_FAULTS
