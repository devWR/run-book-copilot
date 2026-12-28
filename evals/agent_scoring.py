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


@dataclass(frozen=True)
class ToolScore:
    fraction: float
    both_servers: bool
    errored: int


def tool_choice(steps: Sequence[Step], expect_tools: Sequence[str]) -> ToolScore:
    made = [s for s in steps if not s.skipped]
    called = {s.tool for s in made}
    servers = {s.server for s in made}
    wanted = set(expect_tools)
    return ToolScore(
        fraction=len(wanted & called) / len(wanted) if wanted else 1.0,
        both_servers={RUNBOOK_SERVER, TELEMETRY_SERVER} <= servers,
        errored=sum(s.error for s in made),
    )


def _telemetry_citations(answer: CheckedAnswer) -> list[str]:
    return [c.chunk_id for c in answer.citations if _TELEMETRY_CITE.match(c.chunk_id)]


def valid_telemetry_citations(answer: CheckedAnswer) -> int:
    return len(_telemetry_citations(answer))


def evidence_found(
    answer: CheckedAnswer, evidence: Mapping[str, str], expect_evidence: Sequence[str]
) -> float:
    cited = " ".join(evidence.get(key, "") for key in _telemetry_citations(answer)).lower()
    if not cited or not expect_evidence:
        return 0.0
    return sum(e.lower() in cited for e in expect_evidence) / len(expect_evidence)


def case_passes(diagnosis_ok: bool, answer: CheckedAnswer) -> bool:
    return diagnosis_ok and valid_telemetry_citations(answer) >= 1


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
