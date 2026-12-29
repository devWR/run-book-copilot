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


def _row(**overrides: object) -> dict[str, object]:
    row: dict[str, object] = {
        "id": "f1",
        "question": "q?",
        "type": "easy",
        "expected_documents": ["runbooks/a.md"],
        "reference_answer": "ref",
        "notes": "n",
        "source_trace_id": "abc123",
        "added_on": "2026-12-29",
    }
    row.update(overrides)
    return row


def test_the_new_fields_are_optional_and_default_to_none() -> None:
    case = make()
    assert case.source_trace_id is None and case.added_on is None


def test_a_feedback_file_with_one_case_loads(tmp_path: Path) -> None:
    from datetime import date

    from evals.cases import load_feedback_cases

    path = tmp_path / "f.jsonl"
    path.write_text(json.dumps(_row()) + "\n", encoding="utf-8")
    [case] = load_feedback_cases(path)
    assert case.source_trace_id == "abc123" and case.added_on == date(2026, 12, 29)


def test_a_missing_feedback_file_gives_no_cases(tmp_path: Path) -> None:
    from evals.cases import load_feedback_cases

    assert load_feedback_cases(tmp_path / "none.jsonl") == []


def test_duplicate_feedback_ids_are_refused(tmp_path: Path) -> None:
    from evals.cases import load_feedback_cases

    path = tmp_path / "f.jsonl"
    path.write_text(json.dumps(_row()) + "\n" + json.dumps(_row()) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="unique"):
        load_feedback_cases(path)


def test_a_broken_line_names_the_line_and_not_its_content(tmp_path: Path) -> None:
    from evals.cases import load_feedback_cases

    path = tmp_path / "f.jsonl"
    path.write_text(json.dumps(_row()) + "\n{not json SECRET\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 2") as info:
        load_feedback_cases(path)
    assert "SECRET" not in str(info.value)


def test_an_invalid_case_names_the_line(tmp_path: Path) -> None:
    from evals.cases import load_feedback_cases

    path = tmp_path / "f.jsonl"
    path.write_text(json.dumps(_row(expected_documents=[])) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_feedback_cases(path)


SENTINEL = "SENTINEL-9f3a"


def _load_text(tmp_path: Path, *rows: object) -> list[EvalCase]:
    from evals.cases import load_feedback_cases

    path = tmp_path / "f.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return load_feedback_cases(path)


@pytest.mark.parametrize(
    ("row", "text"),
    [
        (_row(**{SENTINEL: 1}), "unknown field"),
        (_row(type=SENTINEL), "type"),
        (_row(expected_documents=[]), "case rules"),
        (_row(trap_document="runbooks/a.md"), "case rules"),
        (_row(added_on=SENTINEL), "added_on"),
    ],
)
def test_loader_errors_never_hold_values_from_the_file(tmp_path: Path, row, text) -> None:
    with pytest.raises(ValueError, match="line 1") as info:
        _load_text(tmp_path, row)
    assert SENTINEL not in str(info.value) and text in str(info.value)


def test_a_duplicate_id_names_the_line_and_not_the_id(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="line 2") as info:
        _load_text(tmp_path, _row(id=SENTINEL), _row(id=SENTINEL))
    assert SENTINEL not in str(info.value)


def test_a_row_with_a_unicode_line_separator_is_one_row(tmp_path: Path) -> None:
    # json.dumps escapes U+2028, so write it raw as an editor would.
    path = tmp_path / "f.jsonl"
    path.write_text(
        json.dumps(_row(question="a\u2028b?"), ensure_ascii=False) + "\n", encoding="utf-8"
    )
    from evals.cases import load_feedback_cases

    [case] = load_feedback_cases(path)
    assert case.question == "a\u2028b?"
