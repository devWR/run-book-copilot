"""Live check that each fault leaves the signals the runbooks describe, and that they clear.

Run by hand against the compose stack, like evals.m1_check. Thresholds live here and not in
faults.json on purpose: 3c reads the file, and it must not depend on how strict this check is.
"""

import argparse
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Protocol

import httpx

from demo_system.ground_truth import Fault, load_faults
from demo_system.stack import StackClient, StackUrls, set_load_profile, wait_for

WINDOW_SECONDS = 120
# The leak rate is a 5 minute regression, so it keeps showing growth for up to 5 minutes after
# the fault is off. The timeout must outlast that window or a healthy stack fails the check.
DEFAULT_CLEAR_TIMEOUT = 420


@dataclass(frozen=True)
class Rule:
    signal: str
    op: str
    value: float | str
    # A healthy service has no 5xx series at all, so "no data" is the cleared state there.
    no_data_ok: bool = False


class Stack(Protocol):
    def promql(self, query: str) -> float: ...
    def logql(self, query: str, window_seconds: int) -> int: ...
    def traceql(self, query: str, window_seconds: int) -> int: ...
    def set_fault(self, service: str, name: str | None) -> None: ...


# Private to this check on purpose: 3c reads faults.json and must not depend on how strict these
# are. Units are what the queries return (seconds, bytes per second). Tuned against the live
# stack, where a healthy baseline sits far below every "present" value and above every "clear" one.
# Rule ops: gt and lt compare to a number; ge_signal and lt_signal compare to another signal.
MEMORY_LEAK_BYTES_PER_SECOND = 100_000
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
        Rule("payments memory grows", "gt", MEMORY_LEAK_BYTES_PER_SECOND),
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
    2: [Rule("payments 5xx rate", "lt", 0.005, no_data_ok=True)],
    3: [Rule("database query p95", "lt", 0.2)],
    4: [Rule("payments memory grows", "lt", MEMORY_LEAK_BYTES_PER_SECOND / 2)],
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
        if math.isnan(got):
            if rule.no_data_ok:
                got = 0.0
            else:
                problems.append(f"{rule.signal}: no data")
                continue
        if rule.op in ("ge_signal", "lt_signal") and math.isnan(values[str(rule.value)]):
            problems.append(f"{rule.signal}: no data for {rule.value}")
            continue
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


def check_rule_coverage(faults: list[Fault]) -> list[str]:
    """Mismatches between faults.json and the rules, found before a 30 minute run starts."""
    problems = []
    for fault in faults:
        if fault.id not in PRESENT or fault.id not in CLEARS:
            problems.append(f"fault {fault.id} has no present or clear rules")
            continue
        names = {s.name for s in fault.proving_signals}
        for rule in PRESENT[fault.id] + CLEARS[fault.id]:
            wanted = {rule.signal} | ({str(rule.value)} if rule.op.endswith("_signal") else set())
            for missing in sorted(wanted - names):
                problems.append(f"fault {fault.id}: rule names unknown signal {missing!r}")
    return problems


def run_fault_check(
    stack: Stack,
    fault: Fault,
    present_timeout: float,
    clear_timeout: float,
    interval: float,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.time,
) -> FaultResult:
    problems: list[str] = []

    def quiet() -> bool:
        nonlocal problems
        problems = failures(measure(stack, fault), CLEARS[fault.id])
        return not problems

    # Rate windows and the previous fault's tail would otherwise satisfy the present rules.
    if not wait_for(quiet, clear_timeout, interval, sleep=sleep, clock=clock):
        return FaultResult(fault, False, False, [f"before: {p}" for p in problems])

    stack.set_fault(fault.service, fault.switch)
    started = clock()
    try:

        def present() -> bool:
            nonlocal problems
            # Count logs and traces only since the switch, never what came before it.
            window = min(WINDOW_SECONDS, max(1, math.ceil(clock() - started)))
            problems = failures(measure(stack, fault, window), PRESENT[fault.id])
            return not problems

        present_ok = wait_for(present, present_timeout, interval, sleep=sleep, clock=clock)
        shown = [] if present_ok else [f"present: {p}" for p in problems]
    finally:
        stack.set_fault(fault.service, None)

    cleared_ok = wait_for(quiet, clear_timeout, interval, sleep=sleep, clock=clock)
    if not cleared_ok:
        shown += [f"after clearing: {p}" for p in problems]
    return FaultResult(fault, present_ok, cleared_ok, shown)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", type=int, action="append", help="fault id, repeatable")
    parser.add_argument("--present-timeout", type=float, default=300)
    parser.add_argument("--clear-timeout", type=float, default=DEFAULT_CLEAR_TIMEOUT)
    parser.add_argument("--interval", type=float, default=15)
    args = parser.parse_args(argv)

    token = os.environ.get("FAULT_ADMIN_TOKEN", "")
    if not token:
        print("FAULT_ADMIN_TOKEN must be set", file=sys.stderr)
        return 2
    faults = load_faults()
    problems = check_rule_coverage(faults)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 2
    stack = StackClient(StackUrls.from_env(os.environ), token)
    failed = False
    try:
        for fault in faults:
            if args.only and fault.id not in args.only:
                continue
            try:
                set_load_profile(fault.load_profile)
                result = run_fault_check(
                    stack, fault, args.present_timeout, args.clear_timeout, args.interval
                )
                ok = result.present_ok and result.cleared_ok
                problems = result.problems
            except (httpx.HTTPError, subprocess.CalledProcessError, OSError) as error:
                # One unreachable service should not throw away the rest of a 30 minute run.
                ok, problems = False, [f"error: {error!r}"]
                _best_effort_clear(stack, fault)
            failed = failed or not ok
            print(f"fault {fault.id} {fault.switch}: {'ok' if ok else 'FAILED'}")
            for problem in problems:
                print(f"  {problem}")
    finally:
        _best_effort(lambda: set_load_profile("normal"), "reset the load profile")
        stack.close()
    return 1 if failed else 0


def _best_effort_clear(stack: Stack, fault: Fault) -> None:
    _best_effort(lambda: stack.set_fault(fault.service, None), f"clear {fault.switch}")


def _best_effort(action: Callable[[], object], what: str) -> None:
    try:
        action()
    except (httpx.HTTPError, subprocess.CalledProcessError, OSError) as error:
        print(f"could not {what}: {error!r}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
