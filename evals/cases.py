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


def _describe(e: ValidationError, model: type[BaseModel]) -> str:
    """Only fixed text and the names of known fields: pydantic messages can quote the value."""
    problems = []
    for err in e.errors(include_input=False, include_url=False, include_context=False):
        first = err["loc"][0] if err["loc"] else None
        field = first if first in model.model_fields else None
        if err["type"] == "extra_forbidden":
            problems.append("unknown field")
        elif err["type"] == "value_error":
            problems.append(f"{field or 'case'}: breaks the case rules")
        else:
            problems.append(f"{field or 'case'}: invalid ({err['type']})")
    return "; ".join(problems)


def parse_jsonl[T: BaseModel](
    path: Path,
    model: type[T],
    check: Callable[[T], str | None] = lambda case: None,
) -> list[T]:
    """Errors give the file name, the line number and fixed text. The file is public and its
    values are not to be echoed to a terminal log."""
    cases: list[T] = []
    seen: set[str] = set()
    # split, not splitlines: U+2028 and U+0085 are legal inside a JSON string.
    for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), start=1):
        if not line.strip():
            continue
        where = f"{path.name} line {number}"
        try:
            case = model.model_validate(json.loads(line))
        except json.JSONDecodeError:
            raise ValueError(f"{where}: not valid JSON") from None
        except ValidationError as e:
            raise ValueError(f"{where}: {_describe(e, model)}") from None
        case_id = str(getattr(case, "id"))  # noqa: B009
        if case_id in seen:
            raise ValueError(f"{where}: case id is not unique")
        seen.add(case_id)
        if (problem := check(case)) is not None:
            raise ValueError(f"{where}: {problem}")
        cases.append(case)
    return cases


def load_feedback_cases(path: Path = FEEDBACK_DATASET) -> list[EvalCase]:
    return parse_jsonl(path, EvalCase) if path.exists() else []
