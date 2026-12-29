import json
from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, ValidationError, model_validator

DATASET = Path(__file__).parent / "datasets" / "retrieval_cases.jsonl"
FEEDBACK_DATASET = Path(__file__).parent / "datasets" / "feedback_cases.jsonl"


class EvalCase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    question: str
    type: Literal["easy", "ambiguous", "unanswerable"]
    expected_documents: tuple[str, ...]
    reference_answer: str
    expected_heading: str | None = None
    trap_document: str | None = None
    notes: str
    source_trace_id: str | None = None
    added_on: date | None = None

    @property
    def answerable(self) -> bool:
        return self.type != "unanswerable"

    @model_validator(mode="after")
    def _check_consistency(self) -> Self:
        if self.answerable:
            if not self.expected_documents or not self.reference_answer.strip():
                raise ValueError(
                    "an answerable case needs expected documents and a reference answer"
                )
        elif self.expected_documents or self.reference_answer:
            raise ValueError("an unanswerable case has no expected documents or reference answer")
        if self.trap_document is not None and self.trap_document in self.expected_documents:
            raise ValueError("the trap document cannot also be an expected document")
        return self


def load_cases(path: Path = DATASET) -> list[EvalCase]:
    lines = path.read_text(encoding="utf-8").splitlines()
    return [EvalCase.model_validate(json.loads(line)) for line in lines if line.strip()]


def parse_jsonl[T: BaseModel](path: Path, parse: Callable[[object], T]) -> list[T]:
    """Errors name the line and the field, never the content: the file is public but a line may
    hold text that was not meant for a terminal log."""
    cases: list[T] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            cases.append(parse(json.loads(line)))
        except json.JSONDecodeError:
            raise ValueError(f"{path.name} line {number}: not valid JSON") from None
        except ValidationError as e:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in err['loc']) or 'case'}: {err['msg']}"
                for err in e.errors(include_input=False, include_url=False)
            )
            raise ValueError(f"{path.name} line {number}: {problems}") from None
    return cases


def load_feedback_cases(path: Path = FEEDBACK_DATASET) -> list[EvalCase]:
    if not path.exists():
        return []
    cases = parse_jsonl(path, EvalCase.model_validate)
    if len({c.id for c in cases}) != len(cases):
        raise ValueError(f"{path.name}: case ids must be unique")
    return cases
