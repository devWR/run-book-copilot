from dataclasses import dataclass

from core.models import SearchMode
from evals.cases import EvalCase
from rag.models import CheckedAnswer

CORRECT_REFUSALS = {"model_refused", "no_documents", "no_valid_citation"}
# Differences up to this many cases are noise on a small dataset, so they do not unseat the
# current setting.
TOLERANCE = 2


@dataclass(frozen=True)
class SettingKey:
    max_chars: int
    mode: SearchMode


@dataclass
class CaseResult:
    case: EvalCase
    hit: bool
    heading_hit: bool | None
    correct: bool | None
    refused_ok: bool | None
    trap_outranked: bool
    retrieved_chunk_ids: tuple[str, ...]
    answer: str
    refusal_reason: str | None
    judge_reason: str
    error: str | None


@dataclass
class SettingResult:
    key: SettingKey
    cases: list[CaseResult]

    @property
    def hits(self) -> int:
        return sum(c.hit is True for c in self.cases)

    @property
    def heading_hits(self) -> int:
        return sum(c.heading_hit is True for c in self.cases)

    @property
    def correct(self) -> int:
        return sum(c.correct is True for c in self.cases)

    @property
    def refused_ok(self) -> int:
        return sum(c.refused_ok is True for c in self.cases)

    @property
    def errors(self) -> int:
        return sum(c.error is not None for c in self.cases)


def _document(chunk_id: str) -> str:
    return chunk_id.split("#", 1)[0]


def document_hit(case: EvalCase, chunk_ids: list[str]) -> bool:
    return any(_document(c) in case.expected_documents for c in chunk_ids)


def heading_hit(case: EvalCase, chunk_ids: list[str], headings: dict[str, str]) -> bool | None:
    if case.expected_heading is None:
        return None
    return any(
        _document(c) in case.expected_documents and case.expected_heading in headings.get(c, "")
        for c in chunk_ids
    )


def trap_outranked(case: EvalCase, chunk_ids: list[str]) -> bool:
    if case.trap_document is None:
        return False
    documents = [_document(c) for c in chunk_ids]
    if case.trap_document not in documents:
        return False
    expected = [i for i, d in enumerate(documents) if d in case.expected_documents]
    return not expected or documents.index(case.trap_document) < expected[0]


def is_correct_refusal(answer: CheckedAnswer) -> bool:
    return (
        not answer.answerable and not answer.citations and answer.refusal_reason in CORRECT_REFUSALS
    )


def choose_winner(results: list[SettingResult], current: SettingKey) -> SettingKey:
    if any(r.errors for r in results):
        raise ValueError("cannot choose a winner while some cases have errors")
    by_key = {r.key: r for r in results}
    if len(by_key) != len(results):
        raise ValueError("duplicate setting keys in the results")
    if current not in by_key:
        raise ValueError("the current setting is missing from the results")

    floor = by_key[current].refused_ok - TOLERANCE
    pool = [r for r in results if r.refused_ok > floor]
    best_correct = max(r.correct for r in pool)
    pool = [r for r in pool if r.correct >= best_correct - TOLERANCE]
    best_hits = max(r.hits for r in pool)
    pool = [r for r in pool if r.hits >= best_hits - TOLERANCE]
    if any(r.key == current for r in pool):
        return current
    return max(pool, key=lambda r: (r.correct, r.hits, r.key.max_chars, r.key.mode == "hybrid")).key
