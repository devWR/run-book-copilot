import json
import re
import tomllib
from collections import Counter
from pathlib import Path

import pytest

from evals.cases import DATASET, EvalCase, load_cases
from ingestion.chunker import chunk_document

ROOT = Path(__file__).parents[2]
CORPUS = ROOT / "corpus" / "docs"
SETTINGS = tomllib.loads((ROOT / "config" / "settings.toml").read_text(encoding="utf-8"))
CHUNK_SIZES = SETTINGS["eval"]["chunk_sizes"]


@pytest.fixture(scope="module")
def cases() -> list[EvalCase]:
    return load_cases()


def wrong_documents() -> set[str]:
    manifest = (ROOT / "corpus" / "MANIFEST.md").read_text(encoding="utf-8")
    section = manifest.split("## Outdated or wrong documents", 1)[1].split("\n## ", 1)[0]
    return set(re.findall(r"^\| `([^`]+)`", section, re.MULTILINE))


def sections_with_heading(document: str, heading: str, max_chars: int) -> set[str]:
    text = (CORPUS / document).read_text(encoding="utf-8")
    chunks = chunk_document(document, text, max_chars, max_chars // 10)
    return {c.heading_path for c in chunks if heading in c.heading_path}


def test_manifest_lists_five_wrong_documents() -> None:
    assert len(wrong_documents()) == 5


def test_case_counts_per_type(cases: list[EvalCase]) -> None:
    assert Counter(c.type for c in cases) == {"easy": 20, "ambiguous": 14, "unanswerable": 6}


def test_ids_are_unique(cases: list[EvalCase]) -> None:
    assert len({c.id for c in cases}) == len(cases)


def test_milestone_1_cases_keep_question_and_documents(cases: list[EvalCase]) -> None:
    lines = (DATASET.parent / "m1_questions.jsonl").read_text(encoding="utf-8").splitlines()
    m1 = [json.loads(line) for line in lines if line.strip()]
    by_id = {c.id: c for c in cases}
    assert [row["id"] for row in m1] == [f"q{n:02d}" for n in range(1, 11)]
    for row in m1:
        case = by_id[row["id"]]
        assert case.question == row["question"]
        # Later review may add supporting documents, never drop one.
        assert set(case.expected_documents) >= set(row["expected_documents"])
        assert case.answerable is row["answerable"]


def test_exactly_ten_cases_have_an_expected_heading(cases: list[EvalCase]) -> None:
    assert sum(c.expected_heading is not None for c in cases) == 10


@pytest.mark.parametrize("max_chars", CHUNK_SIZES)
def test_expected_heading_names_one_section(cases: list[EvalCase], max_chars: int) -> None:
    for case in cases:
        if case.expected_heading is None:
            continue
        found = [
            sections_with_heading(document, case.expected_heading, max_chars)
            for document in case.expected_documents
        ]
        assert any(found), f"{case.id}: heading not found"
        assert all(len(paths) <= 1 for paths in found), f"{case.id}: heading is not distinctive"


def test_every_wrong_document_is_a_trap_and_never_expected(cases: list[EvalCase]) -> None:
    wrong = wrong_documents()
    assert {c.trap_document for c in cases if c.trap_document} == wrong
    assert not wrong & {d for c in cases for d in c.expected_documents}


def test_every_named_document_exists(cases: list[EvalCase]) -> None:
    named = {d for c in cases for d in c.expected_documents}
    named |= {c.trap_document for c in cases if c.trap_document}
    assert sorted(d for d in named if not (CORPUS / d).is_file()) == []
