import json
from datetime import date
from pathlib import Path
from typing import Self

from pydantic import BaseModel, ConfigDict, field_validator, model_validator

from demo_system.ground_truth import load_faults
from evals.cases import parse_jsonl

DATASET = Path(__file__).parent / "agent_cases.jsonl"
FEEDBACK_DATASET = Path(__file__).parent / "agent_feedback_cases.jsonl"
TOOLS = frozenset(
    {"search_runbooks", "list_services", "query_metrics", "search_logs", "find_traces", "get_trace"}
)
CASES_PER_FAULT = 3


class AgentCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    fault: str  # the `switch` of an entry in demo_system/faults.json
    question: str
    expect_tools: tuple[str, ...]
    expect_diagnosis: str
    expect_evidence: tuple[str, ...]
    source_trace_id: str | None = None
    added_on: date | None = None

    @field_validator("expect_tools")
    @classmethod
    def _known_tools(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        unknown = set(v) - TOOLS
        if unknown:
            raise ValueError(f"unknown tool names in expect_tools: {sorted(unknown)}")
        return v

    @field_validator("expect_evidence")
    @classmethod
    def _evidence_not_blank(cls, v: tuple[str, ...]) -> tuple[str, ...]:
        if any(not e.strip() for e in v):
            raise ValueError("expect_evidence entries must not be blank")
        return v

    @model_validator(mode="after")
    def _question_does_not_name_the_fault(self) -> Self:
        q = self.question.lower()
        if self.fault in q or self.fault.replace("_", " ") in q:
            raise ValueError(f"case {self.id}: the question names the fault")
        return self


def load_agent_cases(path: Path = DATASET) -> list[AgentCase]:
    cases = [
        AgentCase.model_validate(json.loads(line))
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    faults = [f.switch for f in load_faults()]
    expected = len(faults) * CASES_PER_FAULT
    if len(cases) != expected:
        raise ValueError(f"expected {expected} cases (15), found {len(cases)}")
    if len({c.id for c in cases}) != len(cases):
        raise ValueError("case ids must be unique")
    for switch in faults:
        if sum(c.fault == switch for c in cases) != CASES_PER_FAULT:
            raise ValueError(f"fault {switch} needs exactly {CASES_PER_FAULT} cases")
    return cases


def load_agent_feedback_cases(path: Path = FEEDBACK_DATASET) -> list[AgentCase]:
    if not path.exists():
        return []
    cases = parse_jsonl(path, AgentCase.model_validate)
    if len({c.id for c in cases}) != len(cases):
        raise ValueError(f"{path.name}: case ids must be unique")
    known = {f.switch for f in load_faults()}
    for c in cases:
        if c.fault not in known:
            raise ValueError(f"{path.name}: case {c.id}: unknown fault {c.fault!r}")
    return cases
