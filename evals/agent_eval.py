"""Agent eval: switch a fault on, ask the agent each case, score the run, switch it off.

uv run --env-file .env python -m evals.agent_eval [--faults 1,3] [--cases id,id] [--repeats 2]
    [--langfuse]
uv run --env-file .env python -m evals.agent_eval --feedback [--cases id,id] [--repeats 2]
"""

import argparse
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import anyio

from adapters.azure.llm_client import CallLimitExceeded
from agent.models import AgentResult
from core.shield import ShieldError
from core.tracing import ExperimentItem, service_version, untraced
from core.usage import Price
from demo_system.ground_truth import Fault, load_faults
from evals.agent_cases import AgentCase, load_agent_cases, load_agent_feedback_cases
from evals.agent_scoring import case_passes, evidence_found, tool_choice
from evals.corpus import corpus_version
from evals.costs import cost_entry, format_cost
from evals.experiment import (
    AGENT_DATASET,
    CaseItem,
    Experiment,
    ExperimentSetupError,
    agent_scores,
    experiment_name,
    start,
    stop,
)
from evals.judge import Verdict
from evals.langfuse_api import LangfuseApi
from evals.run_files import write_json

RUNS_DIR = Path(__file__).parent / "runs"


class EvalCleanupError(RuntimeError):
    def __init__(self, records: list["RunRecord"], errors: list[str]) -> None:
        super().__init__("could not clear: " + "; ".join(errors))
        self.records = records


class Stack(Protocol):
    def set_fault(self, service: str, name: str | None) -> None: ...


@dataclass
class RunRecord:
    case_id: str
    fault: str
    repeat: int
    baseline: bool
    stop_reason: str
    model_calls: int
    total_tokens: int
    wall_seconds: float
    steps: list[dict[str, Any]]
    answer: str
    citations: list[dict[str, str]]
    refusal_reason: str | None
    tool_score: dict[str, Any]
    evidence_fraction: float
    diagnosis_ok: bool
    judge_reason: str
    passed: bool
    error: str | None
    trace_id: str | None = None
    # None in records from before milestone 7, and for a run that ended with an error.
    usage: dict[str, Any] | None = None
    cost: dict[str, float] | None = None
    # None in records from before milestone 8, and for a run that ended with an error.
    guard_events: list[str] | None = None


def _failed(case: AgentCase, repeat: int, baseline: bool, error: str) -> RunRecord:
    return RunRecord(
        case_id=case.id,
        fault=case.fault,
        repeat=repeat,
        baseline=baseline,
        stop_reason="error",
        model_calls=0,
        total_tokens=0,
        wall_seconds=0.0,
        steps=[],
        answer="",
        citations=[],
        refusal_reason=None,
        tool_score={"fraction": 0.0, "both_servers": False, "errored": 0},
        evidence_fraction=0.0,
        diagnosis_ok=False,
        judge_reason="",
        passed=False,
        error=error,
    )


def _with_measurements(
    record: RunRecord, result: AgentResult, prices: Mapping[str, Price]
) -> RunRecord:
    return replace(
        record,
        model_calls=result.model_calls,
        total_tokens=result.total_tokens,
        wall_seconds=result.wall_seconds,
        guard_events=list(result.guard_events),
        **cost_entry(result.usage, prices),
    )


def _score(
    case: AgentCase,
    repeat: int,
    baseline: bool,
    result: AgentResult,
    judge: Callable[[AgentCase, str], Verdict],
    prices: Mapping[str, Price],
) -> RunRecord:
    answer = result.answer
    diagnosis_ok, reason = False, ""
    if answer.answerable:
        verdict = judge(case, answer.answer)
        diagnosis_ok, reason = verdict.correct, verdict.reason
    tools = tool_choice(result.steps, case.expect_tools)
    return RunRecord(
        case_id=case.id,
        fault=case.fault,
        repeat=repeat,
        baseline=baseline,
        stop_reason=result.stop_reason,
        model_calls=result.model_calls,
        total_tokens=result.total_tokens,
        wall_seconds=result.wall_seconds,
        steps=[asdict(s) for s in result.steps],
        answer=answer.answer,
        citations=[c.model_dump() for c in answer.citations],
        refusal_reason=answer.refusal_reason,
        tool_score=asdict(tools),
        evidence_fraction=evidence_found(answer, result.evidence, case.expect_evidence),
        diagnosis_ok=diagnosis_ok,
        judge_reason=reason,
        passed=case_passes(diagnosis_ok, answer, result.evidence),
        error=None,
        guard_events=list(result.guard_events),
        **cost_entry(result.usage, prices),
    )


def _clear(
    fault: Fault,
    stack: Stack,
    set_load: Callable[[str], None],
    clear_wait: Callable[[Fault], object],
) -> list[str]:
    """Each step is tried on its own: a failed fault-off must not leave peak load running."""
    problems: list[str] = []

    def attempt(name: str, action: Callable[[], object], tries: int) -> None:
        error = ""
        for _ in range(tries):
            try:
                action()
                return
            except Exception as exc:
                error = type(exc).__name__
        problems.append(f"{fault.switch}: {name} failed ({error})")

    attempt("fault off", lambda: stack.set_fault(fault.service, None), tries=2)
    attempt("load reset", lambda: set_load("normal"), tries=2)
    try:
        if clear_wait(fault) is False:
            problems.append(f"{fault.switch}: did not clear in time")
    except Exception as exc:
        problems.append(f"{fault.switch}: clear check failed ({type(exc).__name__})")
    for problem in problems:
        print(f"could not clear fault: {problem}", file=sys.stderr)
    return problems


def run_eval(
    cases: Sequence[AgentCase],
    repeats: int,
    *,
    faults: Mapping[str, Fault],
    stack: Stack,
    set_load: Callable[[str], None],
    settle: Callable[[Fault], bool],
    run_one: Callable[[AgentCase], AgentResult],
    judge: Callable[[AgentCase, str], Verdict],
    clear_wait: Callable[[Fault], object],
    baseline: bool = False,
    sink: list[RunRecord] | None = None,
    experiment: Experiment | None = None,
    prices: Mapping[str, Price] | None = None,
) -> list[RunRecord]:
    # `sink` receives each record as it is made, so an interrupt does not lose finished runs.
    records = sink if sink is not None else []
    # One switch-on per fault, not per case: settling and clearing take minutes each.
    grouped: dict[str, list[AgentCase]] = defaultdict(list)
    for case in cases:
        grouped[case.fault].append(case)
    for switch, group in grouped.items():
        fault = faults[switch]
        problems: list[str] = []
        try:
            setup_error = "not settled"
            settled = False
            try:
                stack.set_fault(fault.service, fault.switch)
                set_load(fault.load_profile)
                settled = settle(fault)
            except Exception as exc:
                setup_error = f"setup: {type(exc).__name__}"
            if experiment is not None and not settled:
                experiment.mark_incomplete(f"{switch} did not settle, so its cases have no trace")
            for case in group:
                for repeat in range(repeats):
                    if not settled:
                        records.append(_failed(case, repeat, baseline, setup_error))
                        continue
                    item: ExperimentItem | None = None
                    result: AgentResult | None = None
                    # The item is open only around the question: its trace is the one the
                    # scores belong to.
                    opened: AbstractContextManager[ExperimentItem | None] = (
                        nullcontext() if experiment is None else experiment.item(case.id, repeat)
                    )
                    try:
                        # The fault 4 switch lives in process memory and is lost when payments
                        # restarts, which that fault causes. Setting it again is harmless.
                        stack.set_fault(fault.service, fault.switch)
                        with opened as item:
                            result = run_one(case)
                        if result.guard_unavailable:
                            # An unguarded answer must not be scored as a guarded one.
                            raise ShieldError("Unavailable")
                        # The judge would otherwise make a root span of its own in the experiment.
                        with untraced():
                            record = _score(case, repeat, baseline, result, judge, prices or {})
                    except CallLimitExceeded:
                        record = _failed(case, repeat, baseline, "call limit")
                    except Exception as exc:
                        # Type only: the text of a provider error can carry endpoints or keys.
                        record = _failed(case, repeat, baseline, type(exc).__name__)
                    if record.error is not None and result is not None:
                        # Only the judge or the shield failed. The agent ran and was billed.
                        record = _with_measurements(record, result, prices or {})
                    if item is not None:
                        record.trace_id = item.trace_id
                    records.append(record)
                    # The record is kept first: an interrupt while sending must not lose it.
                    if experiment is not None:
                        if item is None:
                            experiment.mark_incomplete(f"{case.id} did not run, so it has no trace")
                        else:
                            experiment.score(item, agent_scores(record))
        finally:
            problems = _clear(fault, stack, set_load, clear_wait)
        if problems:
            # Later faults would be scored on a stack that still carries this one.
            raise EvalCleanupError(records, problems)
    return records


def write_record(
    records: list[RunRecord],
    meta: Mapping[str, Any],
    baseline: bool,
    out_dir: Path,
    now: datetime,
) -> Path:
    stamp = now.astimezone(UTC).strftime("%Y%m%dT%H%M%SZ")
    suffix = "-baseline" if baseline else "-feedback" if meta.get("feedback") else ""
    path = out_dir / f"agent-{stamp}{suffix}.json"
    write_json(path, {**meta, "records": [asdict(r) for r in records]})
    return path


def run_meta(
    *,
    chat_deployment: str,
    judge_deployment: str,
    prompt: str,
    judge_prompt: str,
    corpus_version: str,
    agent_settings: Mapping[str, Any],
    guards: Mapping[str, bool],
    repeats: int,
    baseline: bool,
    experiment: str | None = None,
    experiment_complete: bool | None = None,
    feedback_case_ids: Sequence[str] | None = None,
) -> dict[str, Any]:
    from agent.loop import prompt_version

    meta = {
        "chat_deployment": chat_deployment,
        "judge_deployment": judge_deployment,
        "prompt_version": prompt_version(prompt),
        "judge_prompt_version": prompt_version(judge_prompt),
        "corpus_version": corpus_version,
        "agent_settings": dict(agent_settings),
        "guards": dict(guards),
        "repeats": repeats,
        "baseline": baseline,
        "experiment": experiment,
        "experiment_complete": experiment_complete,
    }
    if feedback_case_ids is not None:
        # Only in feedback runs, so the records of other runs stay as they were.
        meta |= {"feedback": True, "case_ids": list(feedback_case_ids)}
    return meta


def _select(
    cases: list[AgentCase], args: argparse.Namespace, faults: list[Fault]
) -> list[AgentCase]:
    if args.faults:
        wanted = {f.switch for f in faults if f.id in args.faults}
        cases = [c for c in cases if c.fault in wanted]
    if args.cases:
        cases = [c for c in cases if c.id in args.cases]
    return cases


def _ids(raw: str) -> list[str]:
    return [p.strip() for p in raw.split(",") if p.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.agent_eval")
    parser.add_argument(
        "--feedback",
        action="store_true",
        help="only the cases from real questions; reported, never gated",
    )
    parser.add_argument("--faults", type=lambda r: [int(i) for i in _ids(r)])
    parser.add_argument("--cases", type=_ids)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--baseline", action="store_true", help="runbook search only")
    parser.add_argument("--settle-timeout", type=float, default=300)
    parser.add_argument("--clear-timeout", type=float, default=420)
    parser.add_argument(
        "--langfuse", action="store_true", help="show the run as an experiment in Langfuse"
    )
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")
    if args.feedback and (args.faults or args.baseline):
        parser.error("--feedback cannot be combined with --faults or --baseline")
    now = datetime.now(UTC)

    token = os.environ.get("FAULT_ADMIN_TOKEN", "")
    if not token:
        print("FAULT_ADMIN_TOKEN must be set", file=sys.stderr)
        return 2
    faults = load_faults()
    try:
        loaded = load_agent_feedback_cases() if args.feedback else load_agent_cases()
    except ValueError as exc:
        if not args.feedback:
            raise
        print(f"agent eval not run: {exc}", file=sys.stderr)
        return 2
    cases = _select(loaded, args, faults)
    if not cases:
        print(
            "agent eval not run: no feedback cases selected"
            if args.feedback
            else "no cases selected",
            file=sys.stderr,
        )
        return 2

    langfuse: LangfuseApi | None = None
    env: Mapping[str, str] = os.environ
    if args.langfuse:
        try:
            langfuse, env = start("runbook-copilot-eval", os.environ)
        except ExperimentSetupError as exc:
            print(f"agent eval not run: {exc}", file=sys.stderr)
            return 2
    try:
        return _run(args, token, faults, cases, langfuse, env, now)
    finally:
        if langfuse is not None:
            stop(langfuse)


def _run(
    args: argparse.Namespace,
    token: str,
    faults: list[Fault],
    cases: list[AgentCase],
    langfuse: LangfuseApi | None,
    env: Mapping[str, str],
    now: datetime,
) -> int:
    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from agent.loop import load_agent_prompt
    from agent.run import run_question
    from core.settings import SettingsError, load_settings
    from demo_system.stack import StackClient, StackUrls, set_load_profile, wait_for
    from demo_system.verify import CLEARS, PRESENT, failures, measure
    from evals.agent_report import format_case_results, format_report
    from evals.judge import judge_text, load_agent_judge_prompt
    from rag.guardrails import open_guards

    experiment: Experiment | None = None
    if langfuse is not None:
        set_name = (
            "feedback"
            if args.feedback
            else "baseline"
            if args.baseline
            else "subset"
            if args.faults or args.cases
            else "all"
        )
        items = [CaseItem(c.id, c.question, c.expect_diagnosis, {"fault": c.fault}) for c in cases]
        try:
            # Before the stack is touched: a bad key must not cost a settle and a clear.
            experiment = Experiment.open(
                langfuse,
                experiment_name("agent", set_name, service_version(env), now),
                AGENT_DATASET,
                items,
            )
        except ExperimentSetupError as exc:
            print(f"agent eval not run: {exc}", file=sys.stderr)
            return 2
        print(f"experiment: {experiment.name}")

    settings = load_settings()
    try:
        # Only to find a missing variable now, before a fault is started and settles.
        with open_guards(settings.guardrails, env):
            pass
    except SettingsError as exc:
        print(f"agent eval not run: {exc}", file=sys.stderr)
        return 2
    servers = ["runbook_search"] if args.baseline else None
    over_http = [
        s.name
        for s in settings.mcp_servers
        if s.transport == "http" and (servers is None or s.name in servers)
    ]
    if experiment is not None and over_http:
        # Their spans would carry their own environment and count as real traffic.
        print(
            f"agent eval not run: --langfuse needs MCP servers over stdio, not {over_http}",
            file=sys.stderr,
        )
        return 2
    faults_by_switch = {f.switch: f for f in faults}
    stack = StackClient(StackUrls.from_env(os.environ), token)
    oai = settings.azure_openai
    judge_llm = LlmClient(
        build_sdk_client(oai),
        settings.eval.judge_deployment,
        oai.embedding_deployment,
        oai.embedding_dimensions,
        max_calls=settings.eval.agent_judge_max_calls,
        temperature=0.0,
    )
    judge_prompt = load_agent_judge_prompt()

    def settle(fault: Fault) -> bool:
        return wait_for(
            lambda: not failures(measure(stack, fault), PRESENT[fault.id]),
            args.settle_timeout,
            10,
        )

    def clear_wait(fault: Fault) -> bool:
        return wait_for(
            lambda: not failures(measure(stack, fault), CLEARS[fault.id]), args.clear_timeout, 10
        )

    def run_one(case: AgentCase) -> AgentResult:
        return anyio.run(lambda: run_question(case.question, settings, servers=servers, env=env))

    def judge(case: AgentCase, text: str) -> Verdict:
        return judge_text(
            case.question, "easy", case.expect_diagnosis, text, judge_llm, judge_prompt
        )

    first = faults_by_switch[cases[0].fault]
    if clear_wait(first) is False:
        print(
            f"the stack is not quiet before fault {first.switch}; clear it first", file=sys.stderr
        )
        return 1

    records: list[RunRecord] = []
    code = 0
    # The baseline gets the runbook-only prompt, so record the version it actually used.
    prompt = load_agent_prompt(
        ["search_runbooks"] if args.baseline else None, settings.agent.prefetch
    )
    try:
        run_eval(
            cases,
            args.repeats,
            faults=faults_by_switch,
            stack=stack,
            set_load=set_load_profile,
            settle=settle,
            run_one=run_one,
            judge=judge,
            clear_wait=clear_wait,
            baseline=args.baseline,
            sink=records,
            experiment=experiment,
            prices=settings.pricing.models,
        )
    except EvalCleanupError as exc:
        print(str(exc), file=sys.stderr)
        code = 1
        if experiment is not None and len(records) < len(cases) * args.repeats:
            experiment.mark_incomplete("the run was stopped early")
    except BaseException:
        if experiment is not None:
            experiment.mark_incomplete("the run was stopped early")
        raise
    finally:
        try:
            stack.close()
        finally:
            meta = run_meta(
                chat_deployment=oai.chat_deployment,
                judge_deployment=settings.eval.judge_deployment,
                prompt=prompt,
                judge_prompt=judge_prompt,
                corpus_version=corpus_version(settings.ingestion.corpus_dir),
                agent_settings=settings.agent.model_dump(),
                guards=settings.guardrails.model_dump(
                    include={"question", "runbooks", "telemetry", "rules"}
                ),
                repeats=args.repeats,
                baseline=args.baseline,
                experiment=None if experiment is None else experiment.name,
                experiment_complete=None if experiment is None else False,
                feedback_case_ids=[c.id for c in cases] if args.feedback else None,
            )
            judges = cost_entry(judge_llm.usage, settings.pricing.models)
            meta |= {
                "prices_read_on": settings.pricing.read_on.isoformat(),
                "judge_totals": judges,
                # That call is made inside the MCP server, where this process cannot count it.
                "cost_leaves_out": ["embedding call of each runbook search"],
            }
            print(format_cost("cost of the judge", judges))
            path = write_record(records, meta, args.baseline, RUNS_DIR, now)
            print(f"run record: {path}")
            if experiment is not None:
                # The first record says incomplete: an interrupt while finishing must not
                # leave a record that claims more than is known.
                complete = experiment.finish()
                write_record(
                    records, {**meta, "experiment_complete": complete}, args.baseline, RUNS_DIR, now
                )
                if not complete:
                    print("the experiment is incomplete in Langfuse; the scores are not affected")
    print(format_case_results(records) if args.feedback else format_report(records, args.repeats))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
