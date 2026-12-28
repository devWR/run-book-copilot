"""Agent eval: switch a fault on, ask the agent each case, score the run, switch it off.

uv run --env-file .env python -m evals.agent_eval [--faults 1,3] [--cases id,id] [--repeats 2]
"""

import argparse
import json
import os
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Protocol

import anyio

from adapters.azure.llm_client import CallLimitExceeded
from agent.models import AgentResult
from demo_system.ground_truth import Fault, load_faults
from evals.agent_cases import AgentCase, load_agent_cases
from evals.agent_scoring import case_passes, evidence_found, tool_choice
from evals.corpus import corpus_version
from evals.judge import Verdict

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


def _score(
    case: AgentCase,
    repeat: int,
    baseline: bool,
    result: AgentResult,
    judge: Callable[[AgentCase, str], Verdict],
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
            for case in group:
                for repeat in range(repeats):
                    if not settled:
                        records.append(_failed(case, repeat, baseline, setup_error))
                        continue
                    try:
                        # The fault 4 switch lives in process memory and is lost when payments
                        # restarts, which that fault causes. Setting it again is harmless.
                        stack.set_fault(fault.service, fault.switch)
                        result = run_one(case)
                        records.append(_score(case, repeat, baseline, result, judge))
                    except CallLimitExceeded:
                        records.append(_failed(case, repeat, baseline, "call limit"))
                    except Exception as exc:
                        # Type only: the text of a provider error can carry endpoints or keys.
                        records.append(_failed(case, repeat, baseline, type(exc).__name__))
        finally:
            problems = _clear(fault, stack, set_load, clear_wait)
        if problems:
            # Later faults would be scored on a stack that still carries this one.
            raise EvalCleanupError(records, problems)
    return records


def write_record(
    records: list[RunRecord], meta: Mapping[str, Any], baseline: bool, out_dir: Path
) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    path = out_dir / f"agent-{stamp}{'-baseline' if baseline else ''}.json"
    path.write_text(
        json.dumps({**meta, "records": [asdict(r) for r in records]}, indent=2) + "\n",
        encoding="utf-8",
    )
    return path


def run_meta(
    *,
    chat_deployment: str,
    judge_deployment: str,
    prompt: str,
    judge_prompt: str,
    corpus_version: str,
    agent_settings: Mapping[str, Any],
    repeats: int,
    baseline: bool,
) -> dict[str, Any]:
    from agent.loop import prompt_version

    return {
        "chat_deployment": chat_deployment,
        "judge_deployment": judge_deployment,
        "prompt_version": prompt_version(prompt),
        "judge_prompt_version": prompt_version(judge_prompt),
        "corpus_version": corpus_version,
        "agent_settings": dict(agent_settings),
        "repeats": repeats,
        "baseline": baseline,
    }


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
    from adapters.azure.llm_client import LlmClient, build_sdk_client
    from agent.loop import load_agent_prompt
    from agent.run import run_question
    from core.settings import load_settings
    from demo_system.stack import StackClient, StackUrls, set_load_profile, wait_for
    from demo_system.verify import CLEARS, PRESENT, failures, measure
    from evals.agent_report import format_report
    from evals.judge import judge_text, load_agent_judge_prompt

    parser = argparse.ArgumentParser(prog="python -m evals.agent_eval")
    parser.add_argument("--faults", type=lambda r: [int(i) for i in _ids(r)])
    parser.add_argument("--cases", type=_ids)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--baseline", action="store_true", help="runbook search only")
    parser.add_argument("--settle-timeout", type=float, default=300)
    parser.add_argument("--clear-timeout", type=float, default=420)
    args = parser.parse_args(argv)
    if args.repeats < 1:
        parser.error("--repeats must be at least 1")

    token = os.environ.get("FAULT_ADMIN_TOKEN", "")
    if not token:
        print("FAULT_ADMIN_TOKEN must be set", file=sys.stderr)
        return 2
    settings = load_settings()
    faults = load_faults()
    cases = _select(load_agent_cases(), args, faults)
    if not cases:
        print("no cases selected", file=sys.stderr)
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
    servers = ["runbook_search"] if args.baseline else None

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
        return anyio.run(
            lambda: run_question(case.question, settings, servers=servers, env=os.environ)
        )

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
    prompt = load_agent_prompt(["search_runbooks"] if args.baseline else None)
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
        )
    except EvalCleanupError as exc:
        print(str(exc), file=sys.stderr)
        code = 1
    finally:
        stack.close()
        path = write_record(
            records,
            run_meta(
                chat_deployment=oai.chat_deployment,
                judge_deployment=settings.eval.judge_deployment,
                prompt=prompt,
                judge_prompt=judge_prompt,
                corpus_version=corpus_version(settings.ingestion.corpus_dir),
                agent_settings=settings.agent.model_dump(),
                repeats=args.repeats,
                baseline=args.baseline,
            ),
            args.baseline,
            RUNS_DIR,
        )
        print(f"run record: {path}")
    print(format_report(records, args.repeats))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
