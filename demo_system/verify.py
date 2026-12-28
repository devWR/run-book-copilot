"""Live check that each fault leaves the signals the runbooks describe, and that they clear.

Run by hand against the compose stack, like evals.m1_check. Thresholds live here and not in
faults.json on purpose: 3c reads the file, and it must not depend on how strict this check is.
"""

import argparse
import os
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

from demo_system.ground_truth import Fault, load_faults
from demo_system.stack import LOCAL_URLS, StackClient, set_load_profile, wait_for

WINDOW_SECONDS = 120


@dataclass(frozen=True)
class Rule:
    signal: str
    op: str  # gt, lt, ge_signal, lt_signal
    value: float | str


class Stack(Protocol):
    def promql(self, query: str) -> float: ...
    def logql(self, query: str, window_seconds: int) -> int: ...
    def traceql(self, query: str, window_seconds: int) -> int: ...
    def set_fault(self, service: str, name: str | None) -> None: ...


# Seconds and bytes per second, as the queries return them. Tuned against the live stack.
PRESENT: dict[int, list[Rule]] = {
    1: [
        Rule("orders p95 latency is high", "gt", 0.4),
        Rule("slow orders traces", "gt", 0),
        Rule("the pool is not full", "lt", 10),
    ],
    2: [
        Rule("payments 5xx rate", "gt", 0),
        Rule("processor error logs", "gt", 0),
        Rule("orders payment call logs", "gt", 0),
    ],
    3: [
        Rule("database query p95", "gt", 0.2),
        Rule("slow query log line", "gt", 0),
        Rule("long database spans", "gt", 0),
    ],
    4: [
        Rule("payments memory grows", "gt", 0),
        Rule("memory error before exit", "gt", 0),
    ],
    5: [
        Rule("pool connections in use", "ge_signal", "pool maximum"),
        Rule("requests waiting for a connection", "gt", 0),
        Rule("waiting log line", "gt", 0),
    ],
}

CLEARS: dict[int, list[Rule]] = {
    1: [Rule("orders p95 latency is high", "lt", 0.4)],
    2: [Rule("payments 5xx rate", "lt", 0.005)],
    3: [Rule("database query p95", "lt", 0.2)],
    4: [Rule("payments memory grows", "lt", 50_000)],
    5: [Rule("pool connections in use", "lt_signal", "pool maximum")],
}


@dataclass(frozen=True)
class FaultResult:
    fault: Fault
    present_ok: bool
    cleared_ok: bool
    problems: list[str]


def measure(stack: Stack, fault: Fault, window_seconds: int = WINDOW_SECONDS) -> dict[str, float]:
    values: dict[str, float] = {}
    for signal in fault.proving_signals:
        if signal.kind == "promql":
            values[signal.name] = stack.promql(signal.query)
        elif signal.kind == "logql":
            values[signal.name] = float(stack.logql(signal.query, window_seconds))
        else:
            values[signal.name] = float(stack.traceql(signal.query, window_seconds))
    return values


def failures(values: dict[str, float], rules: list[Rule]) -> list[str]:
    problems = []
    for rule in rules:
        got = values[rule.signal]
        if rule.op == "gt":
            ok, shown = got > rule.value, f"> {rule.value}"
        elif rule.op == "lt":
            ok, shown = got < rule.value, f"< {rule.value}"
        elif rule.op == "ge_signal":
            other = values[str(rule.value)]
            ok, shown = got >= other, f">= {rule.value} ({other})"
        else:
            other = values[str(rule.value)]
            ok, shown = got < other, f"< {rule.value} ({other})"
        if not ok:
            problems.append(f"{rule.signal}: {got} is not {shown}")
    return problems


def run_fault_check(
    stack: Stack,
    fault: Fault,
    present_timeout: float,
    clear_timeout: float,
    interval: float,
    sleep: Callable[[float], None] = time.sleep,
) -> FaultResult:
    problems: list[str] = []
    stack.set_fault(fault.service, fault.switch)
    try:

        def present() -> bool:
            nonlocal problems
            problems = failures(measure(stack, fault), PRESENT[fault.id])
            return not problems

        present_ok = wait_for(present, present_timeout, interval, sleep=sleep)
        shown = [] if present_ok else [f"present: {p}" for p in problems]
    finally:
        stack.set_fault(fault.service, None)

    def cleared() -> bool:
        nonlocal problems
        problems = failures(measure(stack, fault), CLEARS[fault.id])
        return not problems

    cleared_ok = wait_for(cleared, clear_timeout, interval, sleep=sleep)
    if not cleared_ok:
        shown += [f"after clearing: {p}" for p in problems]
    return FaultResult(fault, present_ok, cleared_ok, shown)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, action="append", help="fault id, repeatable")
    parser.add_argument("--present-timeout", type=float, default=300)
    parser.add_argument("--clear-timeout", type=float, default=240)
    parser.add_argument("--interval", type=float, default=15)
    args = parser.parse_args(argv)

    token = os.environ.get("FAULT_ADMIN_TOKEN", "")
    if not token:
        print("FAULT_ADMIN_TOKEN must be set", file=sys.stderr)
        return 2
    stack = StackClient(LOCAL_URLS, token)
    failed = False
    try:
        for fault in load_faults():
            if args.only and fault.id not in args.only:
                continue
            set_load_profile(fault.load_profile)
            result = run_fault_check(
                stack, fault, args.present_timeout, args.clear_timeout, args.interval
            )
            ok = result.present_ok and result.cleared_ok
            failed = failed or not ok
            print(f"fault {fault.id} {fault.switch}: {'ok' if ok else 'FAILED'}")
            for problem in result.problems:
                print(f"  {problem}")
    finally:
        set_load_profile("normal")
        stack.close()
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
