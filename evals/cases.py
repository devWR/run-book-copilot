import json
from pathlib import Path
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, model_validator

DATASET = Path(__file__).parent / "datasets" / "retrieval_cases.jsonl"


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
