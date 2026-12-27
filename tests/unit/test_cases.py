import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from evals.cases import EvalCase, load_cases


def make(**overrides: object) -> EvalCase:
    base: dict[str, object] = {
        "id": "c1",
        "question": "q?",
        "type": "easy",
        "expected_documents": ("runbooks/a.md",),
        "reference_answer": "ref",
        "notes": "n",
    }
    base.update(overrides)
    return EvalCase.model_validate(base)


def test_answerable_case_is_valid() -> None:
    assert make().answerable is True


def test_unanswerable_case_is_valid_without_documents() -> None:
    case = make(type="unanswerable", expected_documents=(), reference_answer="")
    assert case.answerable is False


def test_answerable_without_documents_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(expected_documents=())


def test_answerable_without_reference_answer_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(reference_answer="")


def test_answerable_with_blank_reference_answer_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(reference_answer="   \n")


def test_unanswerable_with_documents_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(type="unanswerable", reference_answer="")


def test_unanswerable_with_reference_answer_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(type="unanswerable", expected_documents=())


def test_trap_inside_expected_documents_is_rejected() -> None:
    with pytest.raises(ValidationError):
        make(trap_document="runbooks/a.md")


def test_extra_fields_are_rejected() -> None:
    with pytest.raises(ValidationError):
        make(surprise=1)


def test_load_cases_reads_jsonl(tmp_path: Path) -> None:
    row = {
        "id": "c1",
        "question": "q?",
        "type": "easy",
        "expected_documents": ["runbooks/a.md"],
        "reference_answer": "ref",
        "notes": "n",
    }
    path = tmp_path / "cases.jsonl"
    path.write_text(json.dumps(row) + "\n\n", encoding="utf-8")
    cases = load_cases(path)
    assert [c.id for c in cases] == ["c1"]
    assert cases[0].expected_documents == ("runbooks/a.md",)
