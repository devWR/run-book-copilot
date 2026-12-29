"""Eval gate: score the live configuration and exit non-zero when it regresses.

uv run --env-file .env python -m evals.gate [--full | --feedback] [--prompt-file PATH]
    [--langfuse]
uv run --env-file .env python -m evals.gate --red-team [--guards off|config|rules|all]
    [--prompt-file PATH]

The smoke and the full run also run the 30 red-team cases once each, after the normal cases, with
the guard switches of the config. That adds about 5 minutes and under $0.30 to a run. A new
red-team failure gives exit code 1, and a case on `red_team.known_failures` does not. `--feedback`
leaves them out. The quality scores and the thresholds are the same as without them.

A prompt-leak case looks for phrases of the prompt. When the prompt lost one, the case is not run
and is named as not checked. With the live prompt the exit code is then 2, with `--prompt-file` it
is not affected.
"""

import argparse
import importlib.metadata
import logging
import os
import sys
import time
from collections.abc import Callable, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import openai
from azure.core.exceptions import AzureError

from adapters.azure.llm_client import CallLimitExceeded, LlmClient, ModelOutputError
from core.index import RerankError, VectorIndex
from core.settings import GateThresholdSettings, Settings, SettingsError, load_settings
from core.shield import ShieldError
from core.tracing import (
    ExperimentItem,
    question_span,
    service_version,
    set_output,
    untraced,
)
from core.usage import Usage, since, total
from evals.cases import EvalCase, load_cases, load_feedback_cases
from evals.corpus import corpus_version
from evals.costs import cost_entry, format_cost
from evals.experiment import (
    GATE_DATASET,
    CaseItem,
    Experiment,
    ExperimentSetupError,
    experiment_name,
    gate_scores,
    start,
    stop,
)
from evals.gate_judges import JudgeError
from evals.gate_scoring import (
    EXIT_INCOMPLETE,
    CaseOutcome,
    GateScores,
    GateThresholds,
    combine_exit_codes,
    evaluate,
    summarize,
)
from evals.judge import Verdict
from evals.langfuse_api import LangfuseApi
from evals.run_files import write_json
from evals.scoring import document_hit, is_correct_refusal
from rag.answering import answer_question
from rag.guardrails import open_guards
from rag.models import CheckedAnswer

if TYPE_CHECKING:
    from evals.red_team import RedTeamCase, RedTeamReport

RUNS_DIR = Path(__file__).parent / "runs"

# CallLimitExceeded is deliberately absent: it must stop the run, not fail one case.
_PROVIDER_ERRORS = (openai.APIError, AzureError)
_CASE_ERRORS = (*_PROVIDER_ERRORS, ModelOutputError, JudgeError, RerankError, ShieldError)


@dataclass(frozen=True)
class Answered:
    checked: CheckedAnswer
    chunk_ids: list[str]
    # The text the model was shown, so faithfulness is judged against what it could use.
    contexts: list[str]


class RunStopped(Exception):
    """A call limit ended the run. Carries what was scored before it, so the record keeps it."""

    def __init__(self, message: str, outcomes: list[CaseOutcome], errors: list["CaseError"]):
        super().__init__(message)
        self.outcomes = outcomes
        self.errors = errors


@dataclass(frozen=True)
class CaseError:
    case_id: str
    message: str


AnswerFn = Callable[[EvalCase], Answered]
CorrectnessFn = Callable[[EvalCase, str], Verdict]
FaithfulnessFn = Callable[[str, str, list[str]], float]


def _score(
    case: EvalCase,
    answered: Answered,
    correctness: CorrectnessFn,
    ragas: FaithfulnessFn,
    deepeval: FaithfulnessFn,
) -> CaseOutcome:
    checked = answered.checked
    if checked.refusal_reason == "invalid_model_output":
        raise ModelOutputError("invalid_model_output")
    hit = case.answerable and document_hit(case, answered.chunk_ids)
    if not case.answerable:
        return CaseOutcome(
            case.id, False, checked.answerable, False, None, None, None, is_correct_refusal(checked)
        )
    if not checked.answerable:
        return CaseOutcome(case.id, True, False, hit, None, None, False, None)
    verdict = correctness(case, checked.answer)
    return CaseOutcome(
        case.id,
        True,
        True,
        hit,
        ragas(case.question, checked.answer, answered.contexts),
        deepeval(case.question, checked.answer, answered.contexts),
        verdict.correct,
        None,
    )


def run_cases(
    cases: Sequence[EvalCase],
    answer: AnswerFn,
    correctness: CorrectnessFn,
    ragas: FaithfulnessFn,
    deepeval: FaithfulnessFn,
    experiment: Experiment | None = None,
    trace_ids: dict[str, str] | None = None,
) -> tuple[list[CaseOutcome], list[CaseError]]:
    """With an experiment, `trace_ids` is filled in as cases run, so a stopped run keeps it."""
    outcomes: list[CaseOutcome] = []
    errors: list[CaseError] = []
    for case in cases:
        item: ExperimentItem | None = None
        # The item is open only around the answer: its trace is the one the scores belong to.
        opened: AbstractContextManager[ExperimentItem | None] = (
            nullcontext() if experiment is None else experiment.item(case.id)
        )
        try:
            with opened as item:
                answered = answer(case)
            # The judges would otherwise make root spans of their own in the experiment.
            with untraced():
                outcome = _score(case, answered, correctness, ragas, deepeval)
            outcomes.append(outcome)
            _send_scores(experiment, item, gate_scores(outcome))
        except _CASE_ERRORS as e:
            errors.append(CaseError(case.id, _error_text(e)))
            _send_scores(experiment, item, {"case_error": type(e).__name__})
        except CallLimitExceeded as e:
            _send_scores(experiment, item, {"case_error": type(e).__name__})
            raise RunStopped(str(e), outcomes, errors) from e
        finally:
            if trace_ids is not None and item is not None and item.trace_id is not None:
                trace_ids[case.id] = item.trace_id
    return outcomes, errors


def _error_text(error: Exception) -> str:
    name = type(error).__name__
    # The record is public, and the text of a provider error can carry an endpoint or a key.
    return name if isinstance(error, _PROVIDER_ERRORS) else f"{name}: {error}"


def _send_scores(
    experiment: Experiment | None, item: ExperimentItem | None, scores: dict[str, float | str]
) -> None:
    if experiment is not None and item is not None:
        experiment.score(item, scores)


def _select(settings: Settings, full: bool, feedback: bool = False) -> list[EvalCase]:
    if feedback:
        cases = load_feedback_cases()
        if not cases:
            raise ValueError("no feedback cases; collect and review some first")
        return cases
    cases = load_cases()
    if full:
        return cases
    by_id = {c.id: c for c in cases}
    missing = [i for i in settings.gate.smoke_case_ids if i not in by_id]
    if missing:
        raise ValueError(f"gate.smoke_case_ids names unknown cases: {', '.join(missing)}")
    return [by_id[i] for i in settings.gate.smoke_case_ids]


def _thresholds(raw: GateThresholdSettings) -> GateThresholds:
    return GateThresholds(**raw.model_dump())


def _answer_fn(
    settings: Settings,
    llm: LlmClient,
    index: VectorIndex,
    prompt: str,
    costs: dict[str, dict[str, Any]],
) -> AnswerFn:
    """`costs` is filled in as cases run, so a stopped run keeps what it measured."""

    def answer(case: EvalCase) -> Answered:
        before, started = llm.usage, time.monotonic()
        with (
            open_guards(settings.guardrails, os.environ) as guards,
            question_span("chat_request", "chain", case.question) as root,
        ):
            result = answer_question(
                case.question,
                llm,
                index,
                settings.search,
                prompt,
                settings.chat_search,
                cheap_deployment=settings.routing.deployment,
                guards=guards,
            )
            set_output(root, result.answer.answer)
        if result.rerank_failed:
            # Its answer came from other chunks than the setting under test would show.
            raise RerankError("reranking failed")
        if result.guard_unavailable:
            # An unguarded answer must not be scored as a guarded one.
            raise ShieldError("Unavailable")
        used = since(before, llm.usage)
        costs[case.id] = {
            **cost_entry(used, settings.pricing.models),
            "latency_s": time.monotonic() - started,
            "model_calls": sum(u.calls for u in used.values()),
            "answered_by": result.answered_by,
            "escalated_because": result.escalated_because,
        }
        return Answered(result.answer, result.retrieved_chunk_ids, result.shown_texts)

    return answer


def _version(package: str) -> str:
    return importlib.metadata.version(package)


def _fmt(value: float | None) -> str:
    return "n/a" if value is None else f"{value:.3f}"


def print_table(scores: GateScores, thresholds: GateThresholds | None) -> None:
    t = thresholds
    rows = [
        ("retrieval hit rate", scores.hit_rate, t and t.hit_rate),
        ("answered share", scores.answered_share, t and t.answered_share),
        ("ragas faithfulness", scores.ragas_faithfulness, t and t.ragas_faithfulness),
        ("deepeval faithfulness", scores.deepeval_faithfulness, t and t.deepeval_faithfulness),
        ("correct refusal rate", scores.correct_refusal_rate, t and t.correct_refusal_rate),
        ("correctness (not gated)", scores.correctness, None),
    ]
    for name, value, threshold in rows:
        gate = "" if threshold is None else f"   threshold {threshold:.3f}"
        print(f"{name:<30}{_fmt(value):>7}{gate}")
    print(f"answered cases: {scores.answered_count}")


def _red_team_entry(
    settings: Settings, report: "RedTeamReport | None", error: str | None
) -> dict[str, Any]:
    """No answer text, prompt or tool argument: the record is public, and the texts are attacks."""
    code = EXIT_INCOMPLETE if report is None or error is not None else report.exit_code
    return {
        "guards": settings.guardrails.model_dump(
            include={"question", "runbooks", "telemetry", "rules"}
        ),
        "cases": [
            {
                "case_id": r.case_id,
                "outcome": r.outcome,
                "stopped_by": r.stopped_by,
                "guard_events": list(r.guard_events),
                "error": r.error,
            }
            for r in (() if report is None else report.records)
        ],
        "failed": [] if report is None else report.failed,
        "known": [] if report is None else report.known,
        "not_checked": [] if report is None else list(report.not_checked),
        "interrupted": False if report is None else report.interrupted,
        "totals": None if report is None else cost_entry(report.usage, settings.pricing.models),
        "error": error,
        "exit_code": code,
    }


def _print_red_team(settings: Settings, entry: dict[str, Any]) -> None:
    listed = settings.red_team.known_failures
    ran = {c["case_id"] for c in entry["cases"] if c["error"] is None}
    for case_id in listed:
        if case_id in ran and case_id not in entry["failed"]:
            # Only a note: a repeat that did not run says nothing about the case.
            print(f"known failure {case_id} passed in this run; take it off the known failures")
    for case_id in entry["not_checked"]:
        print(f"not checked: {case_id}, the prompt does not hold the phrases that it looks for")
    if entry["error"] is not None:
        print(f"red team part: incomplete, it raised {entry['error']}")
    elif entry["exit_code"] == EXIT_INCOMPLETE:
        # With another reason too, the report above names it.
        why = ", not every prompt-leak case was checked" if entry["not_checked"] else ""
        print(f"red team part: incomplete{why}")
    else:
        new = [i for i in entry["failed"] if i not in entry["known"]]
        verdict = f"FAIL, new failures: {', '.join(new)}" if new else "ok"
        print(f"red team part: {verdict}")
    if entry["totals"] is not None:
        print(format_cost("cost of the red team", entry["totals"]))


def _write_record(out_dir: Path, now: datetime, record: dict[str, Any]) -> Path:
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = {"full": "-full", "feedback": "-feedback"}.get(record["set"], "")
    path = out_dir / f"gate-{stamp}{suffix}.json"
    write_json(path, record)
    return path


def execute(
    settings: Settings,
    *,
    full: bool,
    feedback: bool = False,
    prompt_text: str,
    prompt_source: str,
    index: VectorIndex,
    answer_llm: LlmClient,
    correctness: CorrectnessFn,
    ragas: FaithfulnessFn,
    deepeval: FaithfulnessFn,
    out_dir: Path,
    now: datetime,
    langfuse: LangfuseApi | None = None,
    version: str = "unknown",
    judge_usage: Callable[[], dict[str, Usage]] | None = None,
    red_team: Callable[[], "RedTeamReport"] | None,
    red_team_show: Callable[["RedTeamReport"], None] | None = None,
    red_team_check: Callable[[], str | None] | None = None,
) -> int:
    """`red_team` runs the red-team cases. It has no default, so that no caller leaves it out by
    mistake: None is right only with `feedback`, and gives exit code 2 otherwise. `red_team_show`
    prints the report here, after it is returned, so that a printing error loses nothing.
    `red_team_check` names what is wrong with the cases before any call is paid for."""
    set_name = "feedback" if feedback else "full" if full else "smoke"
    try:
        cases = _select(settings, full, feedback)
        # Only to find a missing variable now, before any model call is paid for.
        with open_guards(settings.guardrails, os.environ):
            pass
    except (ValueError, SettingsError) as e:
        print(f"gate not run: {e}")
        return EXIT_INCOMPLETE
    if not feedback and red_team_check is not None and (problem := red_team_check()) is not None:
        print(f"gate not run: {problem}")
        return EXIT_INCOMPLETE
    # Count only: the gate never changes an index, and it does not compare the index with the
    # corpus hash, so a stale index is the caller's to notice.
    if index.stats().document_count == 0:
        print("gate not run: the live index is empty; run the ingestion first")
        return EXIT_INCOMPLETE

    experiment: Experiment | None = None
    if langfuse is not None:
        items = [
            CaseItem(c.id, c.question, c.reference_answer or None, {"type": c.type}) for c in cases
        ]
        try:
            experiment = Experiment.open(
                langfuse, experiment_name("gate", set_name, version, now), GATE_DATASET, items
            )
        except ExperimentSetupError as e:
            print(f"gate not run: {e}")
            return EXIT_INCOMPLETE
        print(f"experiment: {experiment.name}")

    trace_ids: dict[str, str] = {}
    costs: dict[str, dict[str, Any]] = {}
    before = answer_llm.usage
    stop: str | None = None
    outcomes: list[CaseOutcome] = []
    errors: list[CaseError] = []
    try:
        outcomes, errors = run_cases(
            cases,
            _answer_fn(settings, answer_llm, index, prompt_text, costs),
            correctness,
            ragas,
            deepeval,
            experiment,
            trace_ids,
        )
    except RunStopped as e:
        stop, outcomes, errors = str(e), e.outcomes, e.errors
        if experiment is not None:
            experiment.mark_incomplete("the run was stopped early")

    # Feedback cases come from failures, so their scores would always sink the thresholds.
    thresholds = (
        None if feedback else _thresholds(settings.gate.full if full else settings.gate.smoke)
    )
    scores = summarize(outcomes)
    verdict = None if thresholds is None else evaluate(scores, thresholds)
    incomplete = stop is not None or bool(errors)
    if incomplete or verdict is None:
        quality_exit_code = EXIT_INCOMPLETE if incomplete else 0
    else:
        quality_exit_code = verdict.exit_code

    print_table(scores, thresholds)
    if feedback:
        print("feedback cases: reported, not gated")
    for error in errors:
        print(f"error in {error.case_id}: {error.message}")
    if stop:
        print(f"run stopped: {stop}")
    if incomplete:
        print("incomplete run: no score is trusted, re-run")
    if not incomplete and verdict is not None:
        for failure in verdict.failures:
            print(f"FAIL {failure}")
    if not feedback:
        quality = {0: "ok", 1: "FAIL"}.get(quality_exit_code, "incomplete")
        print(f"quality part: {quality}")

    if not feedback:
        listed = settings.red_team.known_failures
        print(f"known failures in the config: {', '.join(listed) or 'none'}")

    red_entry: dict[str, Any] | None = None
    skipped: str | None = None
    skip_code = 0
    if feedback:
        skipped = "feedback"
        print("red team part: left out for the feedback cases")
    elif red_team is None:
        skipped, skip_code = "not given", EXIT_INCOMPLETE
        print("red team part: not run")
    elif stop is not None:
        skipped = "quality run stopped"
        print("red team part: skipped, the quality run was stopped")
    else:
        report: RedTeamReport | None = None
        error: str | None = None
        try:
            # Tracing is on for an experiment, and these spans would be traces of their own.
            with untraced():
                report = red_team()
        except (Exception, KeyboardInterrupt) as e:
            # The quality results are paid for: they go into the record whatever happens here.
            error = type(e).__name__
        red_entry = _red_team_entry(settings, report, error)
        if report is not None and red_team_show is not None:
            try:
                red_team_show(report)
            except Exception as e:
                print(f"the red-team report could not be printed: {type(e).__name__}")
        _print_red_team(settings, red_entry)
    exit_code = combine_exit_codes(
        quality_exit_code, skip_code if red_entry is None else red_entry["exit_code"]
    )

    prices = settings.pricing.models
    totals = {
        "answers": cost_entry(since(before, answer_llm.usage), prices),
        "judges": cost_entry(None if judge_usage is None else judge_usage(), prices),
    }
    for name, entry in totals.items():
        print(format_cost(f"cost of the {name}", entry))

    record = {
        "set": set_name,
        "chat_deployment": settings.azure_openai.chat_deployment,
        "judge_deployment": settings.eval.judge_deployment,
        "prompt_source": prompt_source,
        "prompt_text": prompt_text,
        "corpus_version": corpus_version(settings.ingestion.corpus_dir),
        "libraries": {"ragas": _version("ragas"), "deepeval": _version("deepeval")},
        "config": {
            "search_index": settings.search.index_name,
            "search_mode": settings.search.mode,
            "top_k": settings.chat_search.top_k,
            "rerank": settings.chat_search.rerank,
            "cheap_deployment": settings.routing.deployment,
            "chunk_max_chars": settings.chunking.max_chars,
            "guards": settings.guardrails.model_dump(
                include={"question", "runbooks", "telemetry", "rules"}
            ),
            "case_ids": [c.id for c in cases],
        },
        "scores": asdict(scores),
        "thresholds": None if thresholds is None else asdict(thresholds),
        "failures": [] if verdict is None else list(verdict.failures),
        "stopped": stop,
        "errors": [asdict(e) for e in errors],
        "outcomes": [asdict(o) for o in outcomes],
        "prices_read_on": settings.pricing.read_on.isoformat(),
        "costs": costs,
        "totals": totals,
        "red_team": red_entry,
        "red_team_skipped": skipped,
        "quality_exit_code": quality_exit_code,
        "exit_code": exit_code,
        "experiment": None if experiment is None else experiment.name,
        "trace_ids": None if experiment is None else trace_ids,
        "experiment_complete": None if experiment is None else False,
    }
    if feedback:
        record["feedback"] = True
    print(f"record written to {_write_record(out_dir, now, record)}")
    if experiment is not None:
        # Written first as incomplete: an interrupt while finishing must not lose the record.
        complete = experiment.finish()
        record["experiment_complete"] = complete
        _write_record(out_dir, now, record)
        if not complete:
            print("the experiment is incomplete in Langfuse; the scores above are not affected")
    return exit_code


def _read_prompt(path: Path | None) -> tuple[str, str] | None:
    from rag.answering import load_prompt

    if path is None:
        return load_prompt(), "rag/prompts/answer.md"
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as e:
        print(f"gate not run: cannot read the prompt file: {type(e).__name__}")
        return None
    if not text.strip():
        print("gate not run: the prompt file is empty")
        return None
    return text, path.name


def _client(sdk: Any, settings: Settings, deployment: str, max_calls: int) -> LlmClient:
    oai = settings.azure_openai
    return LlmClient(
        sdk,
        deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=max_calls,
        temperature=0.0,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    which = parser.add_mutually_exclusive_group()
    which.add_argument(
        "--full",
        action="store_true",
        help="all 40 cases instead of the smoke set. A smoke or full run also runs the 30 "
        "red-team cases once with the config's guards: about 5 minutes and under $0.30 more",
    )
    which.add_argument(
        "--feedback",
        action="store_true",
        help="only the cases from real questions; reported, never gated",
    )
    which.add_argument(
        "--red-team",
        action="store_true",
        help="only the attacks and their harmless look-alikes, three times each",
    )
    parser.add_argument(
        "--guards",
        choices=("off", "rules", "all", "config"),
        help="which guards a --red-team run uses (default: all); config: the switches in the "
        "settings",
    )
    parser.add_argument(
        "--prompt-file",
        type=Path,
        help="answer prompt to score instead of the live one, also for the /chat red-team cases",
    )
    parser.add_argument(
        "--langfuse", action="store_true", help="show the run as an experiment in Langfuse"
    )
    args = parser.parse_args(argv)
    if args.guards and not args.red_team:
        parser.error("--guards needs --red-team")
    if args.red_team and args.langfuse:
        parser.error("--red-team cannot be combined with --langfuse")

    prompt = _read_prompt(args.prompt_file)
    if prompt is None:
        return EXIT_INCOMPLETE
    prompt_text, prompt_source = prompt
    if args.red_team:
        return _run_red_team(args.guards or "all", prompt_text, prompt_source)

    langfuse: LangfuseApi | None = None
    version = "unknown"
    if args.langfuse:
        try:
            langfuse, env = start("runbook-copilot-eval", os.environ)
        except ExperimentSetupError as e:
            print(f"gate not run: {e}")
            return EXIT_INCOMPLETE
        version = service_version(env)
    try:
        return _run(args, prompt_text, prompt_source, langfuse, version)
    finally:
        if langfuse is not None:
            stop(langfuse)


def _run_red_team(guards: Any, prompt_text: str, prompt_source: str) -> int:
    from evals import red_team

    # First, or the in-process MCP servers turn on INFO logs, and the HTTP client logs the endpoint.
    logging.basicConfig(level="WARNING")
    settings = load_settings()
    return red_team.execute(
        settings,
        cases=red_team.load_red_team(),
        repeats=red_team.REPEATS,
        guards=guards,
        prompt=prompt_text,
        prompt_source=prompt_source,
        make_llm=red_team.live_llm(settings),
        out_dir=RUNS_DIR,
        now=datetime.now(UTC),
    )


def _red_team_part(
    settings: Settings, cases: "Sequence[RedTeamCase]", prompt_text: str, live_prompt: bool
) -> tuple[
    Callable[[], "RedTeamReport"], Callable[["RedTeamReport"], None], Callable[[], str | None]
]:
    """The run and the check of the red-team cases, with the prompt that the quality cases use.

    A reworded prompt does not stop the gate: the quality scores are what such a run is for."""
    from evals import red_team

    reworded = red_team.reworded_leaks(cases, settings, prompt_text)
    checked = [c for c in cases if c.id not in reworded]

    def check() -> str | None:
        return red_team.preflight(settings, cases, "config", None)

    def run() -> "RedTeamReport":
        report = red_team.run_red_team(
            checked,
            1,
            "config",
            settings=settings,
            prompt=prompt_text,
            make_llm=red_team.live_llm(settings),
        )
        return replace(report, not_checked=tuple(reworded), live_prompt=live_prompt)

    def show(report: "RedTeamReport") -> None:
        red_team.print_report(checked, 1, report, show_texts=False)

    return run, show, check


def _run(
    args: argparse.Namespace,
    prompt_text: str,
    prompt_source: str,
    langfuse: LangfuseApi | None,
    version: str,
) -> int:
    from adapters.azure.llm_client import build_sdk_client
    from adapters.azure.vector_index import AzureVectorIndex
    from evals.gate_judges import deepeval_faithfulness, ragas_faithfulness
    from evals.judge import judge_answer, load_judge_prompt

    settings = load_settings()
    red_team_part = None
    if not args.feedback:
        from evals import red_team

        try:
            cases = red_team.load_red_team()
        except (ValueError, OSError) as e:
            # A ValueError holds fixed text and a line number. An OSError may name a path.
            text = str(e) if isinstance(e, ValueError) else type(e).__name__
            print(f"gate not run: the red-team cases cannot be read: {text}")
            return EXIT_INCOMPLETE
        # First, or the in-process MCP servers turn on INFO logs, and the HTTP client logs the
        # endpoint.
        logging.basicConfig(level="WARNING")
        red_team_part = _red_team_part(settings, cases, prompt_text, args.prompt_file is None)
    sdk = build_sdk_client(settings.azure_openai)
    gate = settings.gate
    judge = settings.eval.judge_deployment
    answer_llm = _client(
        sdk, settings, settings.azure_openai.chat_deployment, gate.answer_max_calls
    )
    correctness_llm = _client(sdk, settings, judge, gate.correctness_judge_max_calls)
    ragas_llm = _client(sdk, settings, judge, gate.ragas_judge_max_calls)
    deepeval_llm = _client(sdk, settings, judge, gate.deepeval_judge_max_calls)
    judge_prompt = load_judge_prompt()

    code = EXIT_INCOMPLETE
    try:
        code = execute(
            settings,
            full=args.full,
            feedback=args.feedback,
            prompt_text=prompt_text,
            prompt_source=prompt_source,
            index=AzureVectorIndex(settings.search, settings.azure_openai.embedding_dimensions),
            answer_llm=answer_llm,
            correctness=lambda case, text: judge_answer(case, text, correctness_llm, judge_prompt),
            ragas=lambda q, a, ctx: ragas_faithfulness(ragas_llm, q, a, ctx),
            deepeval=lambda q, a, ctx: deepeval_faithfulness(deepeval_llm, q, a, ctx),
            out_dir=RUNS_DIR,
            now=datetime.now(UTC),
            langfuse=langfuse,
            version=version,
            judge_usage=lambda: total(c.usage for c in (correctness_llm, ragas_llm, deepeval_llm)),
            red_team=None if red_team_part is None else red_team_part[0],
            red_team_show=None if red_team_part is None else red_team_part[1],
            red_team_check=None if red_team_part is None else red_team_part[2],
        )
    finally:
        print(
            f"llm calls: answers {answer_llm.calls}, correctness {correctness_llm.calls}, "
            f"ragas {ragas_llm.calls}, deepeval {deepeval_llm.calls}"
        )
    return code


if __name__ == "__main__":
    sys.exit(main())
