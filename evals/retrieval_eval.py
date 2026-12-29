"""Retrieval eval: compare chunk size and search mode so the author can pick a setting."""

import argparse
import sys
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import openai
from azure.core.exceptions import AzureError

from adapters.azure.llm_client import (
    CallLimitExceeded,
    LlmClient,
    ModelOutputError,
    build_sdk_client,
)
from adapters.azure.vector_index import AzureVectorIndex, IndexOperationError
from core.settings import Settings, SettingsError, load_settings
from evals.cases import load_cases
from evals.judge import load_judge_prompt
from evals.report import format_details, format_table, write_output
from evals.runner import (
    DROP_FAILED_NOTE,
    GridConfig,
    IndexChanged,
    IndexDropFailed,
    IndexNotReady,
    grid_chunking,
    run_grid,
    unguarded_note,
)
from evals.scoring import SettingKey, SettingResult, choose_winner
from rag.answering import load_prompt

OUTPUT_DIR = Path(__file__).parent / "output"
_STOPPED_BY = (
    CallLimitExceeded,
    IndexChanged,
    IndexDropFailed,
    IndexNotReady,
    IndexOperationError,
    ModelOutputError,
    openai.APIError,
    AzureError,
)


def check_config(settings: Settings) -> None:
    # The grid recreates and drops the eval index, so a name clash would delete the live one.
    # Azure index names are lowercase, so compare case-insensitively.
    if settings.eval.index_name.lower() == settings.search.index_name.lower():
        raise SettingsError("eval.index_name must differ from search.index_name")
    if settings.chunking.max_chars not in settings.eval.chunk_sizes:
        raise SettingsError("chunking.max_chars must be one of eval.chunk_sizes")
    # Otherwise the row marked as current would measure a setting that is not live.
    expected_overlap = grid_chunking(settings.chunking.max_chars).overlap_chars
    if settings.chunking.overlap_chars != expected_overlap:
        raise SettingsError(
            f"chunking.overlap_chars must be {expected_overlap}: the eval uses 10% of max_chars"
        )


@dataclass(frozen=True)
class Wiring:
    config: GridConfig
    current: SettingKey
    llm: LlmClient
    judge_llm: LlmClient
    index: AzureVectorIndex


def wire(settings: Settings, retrieval_only: bool) -> Wiring:
    check_config(settings)
    oai = settings.azure_openai
    sdk = build_sdk_client(oai)
    llm = LlmClient(
        sdk,
        oai.chat_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.eval.max_calls,
        temperature=settings.answer.temperature,
    )
    judge_llm = LlmClient(
        sdk,
        settings.eval.judge_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.eval.judge_max_calls,
        temperature=0.0,
    )
    search = settings.search.model_copy(update={"index_name": settings.eval.index_name})
    config = GridConfig(
        corpus_dir=settings.ingestion.corpus_dir,
        search=search,
        chunk_sizes=settings.eval.chunk_sizes,
        batch_size=settings.ingestion.embed_batch_size,
        answer_prompt=load_prompt(),
        judge_prompt=load_judge_prompt(),
        retrieval_only=retrieval_only,
    )
    return Wiring(
        config=config,
        current=SettingKey(settings.chunking.max_chars, settings.search.mode),
        llm=llm,
        judge_llm=judge_llm,
        index=AzureVectorIndex(search, oai.embedding_dimensions),
    )


def _print_drop_warning(notes: list[str]) -> None:
    for note in notes:
        print(note)
    if notes:
        print("the eval index may still exist; delete it, or re-run the grid to replace it")


def run(
    results: Iterator[SettingResult],
    current: SettingKey,
    retrieval_only: bool,
    output_dir: Path,
) -> int:
    done: list[SettingResult] = []
    stop: BaseException | None = None
    try:
        for result in results:
            done.append(result)
    except BaseException as e:
        # Even Ctrl+C must not lose finished settings: each one cost paid model calls.
        stop = e
    code = _report(done, stop, current, retrieval_only, output_dir)
    if stop is not None and not isinstance(stop, _STOPPED_BY):
        raise stop
    return code


def _report(
    done: list[SettingResult],
    stop: BaseException | None,
    current: SettingKey,
    retrieval_only: bool,
    output_dir: Path,
) -> int:
    # Only the type: messages can contain endpoints.
    stopped = type(stop).__name__ if stop is not None else None
    only_drop_failed = isinstance(stop, IndexDropFailed)
    # Only our own notes: a note added by a library could contain an endpoint.
    drop_notes = [n for n in getattr(stop, "__notes__", []) if n.startswith(DROP_FAILED_NOTE)]

    if not done:
        print(f"nothing finished{f' ({stopped})' if stopped else ''}")
        _print_drop_warning(drop_notes)
        return 1

    print(format_table(done, current, retrieval_only))
    print()
    print(format_details(done, retrieval_only))
    path = write_output(done, output_dir, datetime.now())
    print(f"\nresults written to {path}")

    has_errors = any(r.errors for r in done)
    if only_drop_failed and has_errors:
        print("\nsome cases have errors and the index drop failed; no winner: re-run the grid")
    elif only_drop_failed:
        print("\nevery setting finished; only dropping the eval index failed; no winner")
    elif stopped:
        print(f"\nrun stopped early: {stopped}; no winner")
    elif has_errors:
        print("\nno winner: re-run the grid")
    elif retrieval_only:
        print("\nretrieval-only run: no winner chosen")
    else:
        winner = choose_winner(done, current)
        note = "the current setting" if winner == current else "not the current setting"
        print(f"\nwinner: chunk {winner.max_chars}, {winner.mode} ({note})")
    _print_drop_warning(drop_notes)
    return 1 if stopped or has_errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="score retrieval only, no answers or judge"
    )
    args = parser.parse_args()

    settings = load_settings()
    wiring = wire(settings, args.retrieval_only)
    if note := unguarded_note(settings.guardrails):
        print(f"note: {note}")
    llm, judge_llm = wiring.llm, wiring.judge_llm
    code = 1
    try:
        results = run_grid(wiring.config, load_cases(), llm, judge_llm, wiring.index)
        code = run(results, wiring.current, args.retrieval_only, OUTPUT_DIR)
    finally:
        print(f"llm calls: answers {llm.calls}, judge {judge_llm.calls}")
    sys.exit(code)


if __name__ == "__main__":
    main()
