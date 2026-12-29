"""Compares cost, latency and passes of two run records of the same cases.

uv run python -m evals.cost_report BEFORE.json AFTER.json
"""

import json
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean
from typing import Any


@dataclass(frozen=True)
class Run:
    passed: bool
    billed: float | None
    full_price: float | None
    seconds: float | None
    calls: int | None


Runs = Mapping[str, list[Run]]


def _run(
    passed: bool, cost: Mapping[str, float] | None, seconds: float | None, calls: int | None
) -> Run:
    billed, full = (None, None) if cost is None else (cost["billed_usd"], cost["full_price_usd"])
    return Run(passed, billed, full, seconds, calls)


def _runs(record: Mapping[str, Any]) -> Runs:
    out: dict[str, list[Run]] = defaultdict(list)
    if "records" in record:
        for r in record["records"]:
            # A run that failed before it finished holds zeros, which would look like a fast run.
            ran = r.get("error") is None or r["model_calls"] > 0
            seconds, calls = (r["wall_seconds"], r["model_calls"]) if ran else (None, None)
            run = _run(r["passed"], r.get("cost"), seconds, calls)
            out[r["case_id"]].append(run)
        return out
    costs = record.get("costs", {})
    for o in record["outcomes"]:
        cost = costs.get(o["case_id"], {})
        passed = bool(o["correct"] or o["refused_ok"])
        out[o["case_id"]].append(
            _run(passed, cost.get("cost"), cost.get("latency_s"), cost.get("model_calls"))
        )
    return out


def _mean(runs: Sequence[Run], value: Callable[[Run], float | None]) -> float | None:
    values = [value(r) for r in runs]
    known = [v for v in values if v is not None]
    # A mean without the unknown runs would compare different sets of questions.
    return fmean(known) if known and len(known) == len(values) else None


def _change(before: float | None, after: float | None, form: str, missing: str) -> str:
    def show(value: float | None) -> str:
        return missing if value is None else form.format(value)

    text = f"{show(before)} before, {show(after)} after"
    if before and after is not None:
        text += f" ({(after - before) / before:+.1%})"
    return text


def format_comparison(before: Runs, after: Runs) -> str:
    old = [r for runs in before.values() for r in runs]
    new = [r for runs in after.values() for r in runs]

    def line(name: str, value: Callable[[Run], float | None], form: str, missing: str) -> str:
        return f"{name}: {_change(_mean(old, value), _mean(new, value), form, missing)}"

    lines = [
        line("billed cost per answer", lambda r: r.billed, "${:.5f}", "no cost"),
        line("cost without cached input", lambda r: r.full_price, "${:.5f}", "no cost"),
        line("seconds per answer", lambda r: r.seconds, "{:.1f}", "unknown"),
        line("model calls per answer", lambda r: r.calls, "{:.1f}", "unknown"),
        f"passed: {sum(r.passed for r in old)} of {len(old)} before, "
        f"{sum(r.passed for r in new)} of {len(new)} after",
        "",
    ]
    for case in sorted(before):
        a, b = before[case], after[case]
        cost = _change(
            _mean(a, lambda r: r.billed), _mean(b, lambda r: r.billed), "${:.5f}", "no cost"
        )
        passes = sum(r.passed for r in a), sum(r.passed for r in b)
        changed = f"  pass {passes[0]} to {passes[1]}" if passes[0] != passes[1] else ""
        lines.append(f"{case:<24} {cost}{changed}")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    paths = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if len(paths) != 2:
        print("usage: python -m evals.cost_report BEFORE.json AFTER.json", file=sys.stderr)
        return 2
    before, after = (json.loads(p.read_text(encoding="utf-8")) for p in paths)
    if ("records" in before) != ("records" in after):
        print("both records must come from the same eval", file=sys.stderr)
        return 2
    dates = before.get("prices_read_on"), after.get("prices_read_on")
    if None not in dates and dates[0] != dates[1]:
        print(
            f"warning: prices were read on {dates[0]} and {dates[1]}, "
            "so a cost change can be a price change",
            file=sys.stderr,
        )
    old, new = _runs(before), _runs(after)
    if {c: len(r) for c, r in old.items()} != {c: len(r) for c, r in new.items()}:
        print("the records hold different cases or repeats", file=sys.stderr)
        return 2
    print(format_comparison(old, new))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
