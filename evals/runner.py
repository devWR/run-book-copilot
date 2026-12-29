import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol, TypedDict

import openai
from azure.core.exceptions import AzureError, HttpResponseError

from adapters.azure.llm_client import ModelOutputError
from core.index import VectorIndex
from core.models import Chunk, SearchMode
from core.settings import ChunkingSettings, GuardrailSettings, SearchSettings
from evals.cases import EvalCase
from evals.judge import judge_answer
from evals.scoring import (
    CaseResult,
    SettingKey,
    SettingResult,
    document_hit,
    heading_hit,
    is_correct_refusal,
    trap_outranked,
)
from ingestion.chunker import chunk_document
from ingestion.pipeline import ingest
from rag.answering import answer_question

MODES: tuple[SearchMode, ...] = ("hybrid", "vector")
# CallLimitExceeded is deliberately absent: it must stop the grid, not fail one case.
_CASE_ERRORS = (openai.APIError, AzureError, ModelOutputError)
# Bad key, no permission, missing deployment or index: no retry or later case can succeed.
_PERMANENT_STATUS = frozenset({401, 403, 404})
DROP_FAILED_NOTE = "drop_index failed: "


class IndexNotReady(RuntimeError):
    pass


class IndexChanged(RuntimeError):
    pass


class IndexDropFailed(RuntimeError):
    pass


class DroppableIndex(VectorIndex, Protocol):
    def drop_index(self) -> None: ...


@dataclass(frozen=True)
class GridConfig:
    corpus_dir: Path
    search: SearchSettings
    chunk_sizes: tuple[int, ...]
    batch_size: int
    answer_prompt: str
    judge_prompt: str
    retrieval_only: bool


def wait_until_ready(
    index: VectorIndex,
    expected: set[str],
    timeout_s: float = 120,
    poll_s: float = 2,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    # Search is eventually consistent: querying before every chunk is visible skews the scores.
    deadline = clock() + timeout_s
    while index.list_chunk_ids() != expected:
        if clock() >= deadline:
            raise IndexNotReady(f"index did not reach {len(expected)} chunks in {timeout_s}s")
        sleep(poll_s)


def unguarded_note(guardrails: GuardrailSettings) -> str | None:
    """These runs call `answer_question` without guards, so a switch that is on would mislead."""
    on = [n for n in ("question", "runbooks", "telemetry", "rules") if getattr(guardrails, n)]
    if not on:
        return None
    return f"guard switches are on ({', '.join(on)}), and this run does not use the guards"


def grid_chunking(max_chars: int) -> ChunkingSettings:
    return ChunkingSettings(max_chars=max_chars, overlap_chars=max_chars // 10)


def _chunks(config: GridConfig, chunking: ChunkingSettings) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(config.corpus_dir.rglob("*.md")):
        document_id = path.relative_to(config.corpus_dir).as_posix()
        text = path.read_text(encoding="utf-8")
        chunks.extend(chunk_document(document_id, text, chunking.max_chars, chunking.overlap_chars))
    return chunks


def _failed(case: EvalCase, error: str, retrieval_only: bool) -> CaseResult:
    return CaseResult(
        case=case,
        hit=False,
        heading_hit=False if case.expected_heading is not None else None,
        correct=False if case.answerable and not retrieval_only else None,
        refused_ok=False if not case.answerable else None,
        trap_outranked=False,
        retrieved_chunk_ids=(),
        answer="",
        refusal_reason=None,
        judge_reason="",
        error=error,
    )


class _RetrievalResult(TypedDict):
    hit: bool
    heading_hit: bool | None
    trap_outranked: bool
    retrieved_chunk_ids: tuple[str, ...]


def _retrieval_result(case: EvalCase, ids: list[str], headings: dict[str, str]) -> _RetrievalResult:
    return {
        "hit": document_hit(case, ids),
        "heading_hit": heading_hit(case, ids, headings),
        "trap_outranked": trap_outranked(case, ids),
        "retrieved_chunk_ids": tuple(ids),
    }


def _run_case(
    case: EvalCase,
    config: GridConfig,
    search: SearchSettings,
    headings: dict[str, str],
    llm,
    judge_llm,
    index: VectorIndex,
) -> CaseResult:
    if config.retrieval_only:
        [vector] = llm.embed([case.question])
        hits = index.search(case.question, vector, search.top_k, search.mode)
        ids = [h.chunk_id for h in hits]
        return CaseResult(
            case=case,
            **_retrieval_result(case, ids, headings),
            correct=None,
            refused_ok=None,
            answer="",
            refusal_reason=None,
            judge_reason="",
            error=None,
        )

    # The grid compares chunk sizes and search modes, so it leaves out the reranking of /chat.
    result = answer_question(case.question, llm, index, search, config.answer_prompt)
    answer = result.answer
    if answer.refusal_reason == "invalid_model_output":
        raise ModelOutputError("invalid_model_output")

    correct: bool | None = None
    refused_ok: bool | None = None
    judge_reason = ""
    if not case.answerable:
        refused_ok = is_correct_refusal(answer)
    elif answer.answerable:
        verdict = judge_answer(case, answer.answer, judge_llm, config.judge_prompt)
        correct, judge_reason = verdict.correct, verdict.reason
    else:
        correct = False
    return CaseResult(
        case=case,
        **_retrieval_result(case, result.retrieved_chunk_ids, headings),
        correct=correct,
        refused_ok=refused_ok,
        answer=answer.answer,
        refusal_reason=answer.refusal_reason,
        judge_reason=judge_reason,
        error=None,
    )


def _is_permanent(error: Exception) -> bool:
    return (
        isinstance(error, openai.APIStatusError | HttpResponseError)
        and error.status_code in _PERMANENT_STATUS
    )


def _filled(result: CaseResult | None) -> CaseResult:
    if result is None:
        raise RuntimeError("a case slot was left unfilled")
    return result


def _run_setting(
    key: SettingKey,
    config: GridConfig,
    cases: list[EvalCase],
    headings: dict[str, str],
    llm,
    judge_llm,
    index: VectorIndex,
) -> SettingResult:
    search = config.search.model_copy(update={"mode": key.mode})
    selected = [c for c in cases if c.answerable or not config.retrieval_only]
    results: list[CaseResult | None] = [None] * len(selected)
    failed: list[int] = []

    def attempt(i: int) -> str | None:
        # Only the exception type is kept: messages can contain endpoints.
        try:
            results[i] = _run_case(selected[i], config, search, headings, llm, judge_llm, index)
        except _CASE_ERRORS as e:
            if _is_permanent(e):
                raise
            return type(e).__name__
        return None

    for i in range(len(selected)):
        if attempt(i) is not None:
            failed.append(i)
    # A retry after the rest gives a throttled or flaky service time to recover.
    for i in failed:
        error = attempt(i)
        if error is not None:
            results[i] = _failed(selected[i], error, config.retrieval_only)
    # Every slot is filled: a case either succeeded or got a failure result above.
    return SettingResult(key=key, cases=[_filled(r) for r in results])


def run_grid(
    config: GridConfig, cases: list[EvalCase], llm, judge_llm, index: DroppableIndex
) -> Iterator[SettingResult]:
    failure: BaseException | None = None
    try:
        for max_chars in config.chunk_sizes:
            chunking = grid_chunking(max_chars)
            chunks = _chunks(config, chunking)
            headings = {c.chunk_id: c.heading_path for c in chunks}
            index.ensure_index(recreate=True)
            ingest(config.corpus_dir, llm, index, chunking, config.batch_size)
            expected = set(headings)
            wait_until_ready(index, expected)
            for mode in MODES:
                key = SettingKey(max_chars=max_chars, mode=mode)
                result = _run_setting(key, config, cases, headings, llm, judge_llm, index)
                # Every run uses the same index name, so a second run could have replaced it.
                if index.list_chunk_ids() != expected:
                    raise IndexChanged("the eval index changed during a setting")
                yield result
    except GeneratorExit:
        # The caller stopped early; there is no error to attach a note to.
        raise
    except BaseException as error:
        failure = error
        raise
    finally:
        try:
            index.drop_index()
        except AzureError as drop_error:
            # Only the type: messages can contain endpoints.
            note = f"{DROP_FAILED_NOTE}{type(drop_error).__name__}"
            if failure is None:
                failure = IndexDropFailed("could not drop the index")
                failure.add_note(note)
                raise failure from drop_error
            failure.add_note(note)
