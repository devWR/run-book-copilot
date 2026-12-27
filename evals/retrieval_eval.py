"""Retrieval eval: compare chunk size and search mode so the author can pick a setting."""

import argparse
import sys
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path

import openai
from azure.core.exceptions import AzureError

from adapters.azure.llm_client import CallLimitExceeded
from core.settings import Settings, SettingsError
from evals.report import format_details, format_table, write_output
from evals.runner import IndexNotReady
from evals.scoring import SettingKey, SettingResult, choose_winner

OUTPUT_DIR = Path(__file__).parent / "output"
_STOPPED_BY = (CallLimitExceeded, IndexNotReady, openai.APIError, AzureError)


def check_config(settings: Settings) -> None:
    # The grid recreates and drops the eval index, so a name clash would delete the live one.
    # Azure index names are lowercase, so compare case-insensitively.
    if settings.eval.index_name.lower() == settings.search.index_name.lower():
        raise SettingsError("eval.index_name must differ from search.index_name")
    if settings.chunking.max_chars not in settings.eval.chunk_sizes:
        raise SettingsError("chunking.max_chars must be one of eval.chunk_sizes")


def run(
    results: Iterator[SettingResult],
    current: SettingKey,
    retrieval_only: bool,
    output_dir: Path,
) -> int:
    done: list[SettingResult] = []
    stopped: str | None = None
    try:
        for result in results:
            done.append(result)
    except _STOPPED_BY as e:
        # Only the type: messages can contain endpoints.
        stopped = type(e).__name__

    if not done:
        print(f"nothing finished{f' ({stopped})' if stopped else ''}")
        return 1

    print(format_table(done, current, retrieval_only))
    print()
    print(format_details(done, retrieval_only))
    path = write_output(done, output_dir, datetime.now())
    print(f"\nresults written to {path}")

    has_errors = any(r.errors for r in done)
    if stopped:
        print(f"\nrun stopped early: {stopped}; no winner")
    elif has_errors:
        print("\nno winner: re-run the grid")
    elif retrieval_only:
        print("\nretrieval-only run: no winner chosen")
    else:
        winner = choose_winner(done, current)
        note = "the current setting" if winner == current else "not the current setting"
        print(f"\nwinner: chunk {winner.max_chars}, {winner.mode} ({note})")
    return 1 if stopped or has_errors else 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--retrieval-only", action="store_true", help="score retrieval only, no answers or judge"
    )
    args = parser.parse_args()

    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from adapters.azure.vector_index import AzureVectorIndex
    from core.settings import load_settings
    from evals.cases import load_cases
    from evals.judge import load_judge_prompt
    from evals.runner import GridConfig, run_grid
    from rag.answering import load_prompt

    settings = load_settings()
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
    index = AzureVectorIndex(search, oai.embedding_dimensions)
    config = GridConfig(
        corpus_dir=settings.ingestion.corpus_dir,
        search=search,
        chunk_sizes=settings.eval.chunk_sizes,
        batch_size=settings.ingestion.embed_batch_size,
        answer_prompt=load_prompt(),
        judge_prompt=load_judge_prompt(),
        retrieval_only=args.retrieval_only,
    )
    current = SettingKey(settings.chunking.max_chars, settings.search.mode)
    code = 1
    try:
        results = run_grid(config, load_cases(), llm, judge_llm, index)
        code = run(results, current, args.retrieval_only, OUTPUT_DIR)
    finally:
        print(f"llm calls: answers {llm.calls}, judge {judge_llm.calls}")
    sys.exit(code)


if __name__ == "__main__":
    main()
