"""Plain-text report for an agent eval run.

uv run python -m evals.agent_report evals/runs/agent-X.json [evals/runs/agent-Y-baseline.json]
"""

import json
import sys
from collections import Counter, defaultdict
from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

from evals.agent_eval import RunRecord
from evals.agent_scoring import MIN_REPEATS, fault_results, milestone_met


def _mark(r: RunRecord) -> str:
    return "pass" if r.passed else "fail"


def _by_case(records: Sequence[RunRecord]) -> dict[tuple[str, str], list[RunRecord]]:
    grouped: dict[tuple[str, str], list[RunRecord]] = defaultdict(list)
    for r in sorted(records, key=lambda r: (r.fault, r.case_id, r.repeat)):
        grouped[(r.fault, r.case_id)].append(r)
    return grouped


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def format_report(records: Sequence[RunRecord], repeats: int) -> str:
    grouped = _by_case(records)
    lines = ["case                          repeats      tools  evidence  calls  tokens  seconds"]
    for (_fault, case_id), runs in grouped.items():
        marks = " ".join(_mark(r) for r in runs)
        errors = sorted({r.error for r in runs if r.error})
        lines.append(
            f"{case_id:<29} {marks:<12} "
            f"{_mean([r.tool_score['fraction'] for r in runs]):>5.0%}  "
            f"{_mean([r.evidence_fraction for r in runs]):>8.0%}  "
            f"{_mean([r.model_calls for r in runs]):>5.1f}  "
            f"{_mean([r.total_tokens for r in runs]):>6.0f}  "
            f"{_mean([r.wall_seconds for r in runs]):>7.0f}"
            + (f"  error: {', '.join(errors)}" if errors else "")
        )
    by_fault = fault_results({k: [r.passed for r in v] for k, v in grouped.items()}, repeats)
    lines.append("")
    lines += [f"fault {name}: {'pass' if ok else 'fail'}" for name, ok in by_fault.items()]
    met = milestone_met(by_fault) and repeats >= MIN_REPEATS
    lines.append(
        f"{'milestone met' if met else 'milestone not met'}: "
        f"{sum(by_fault.values())} of {len(by_fault)} faults pass "
        f"(needs 3 of 5, each with 2 of 3 cases passing in all {repeats} repeats)"
    )
    if repeats < MIN_REPEATS:
        lines.append(f"the rule needs at least {MIN_REPEATS} repeats; this run used {repeats}")
    stops = Counter(r.stop_reason for r in records)
    lines.append("stop reasons: " + ", ".join(f"{k} {v}" for k, v in sorted(stops.items())))
    lines.append("the diagnosis judge is uncalibrated (D14)")
    return "\n".join(lines)


def format_case_results(records: Sequence[RunRecord]) -> str:
    # No fault or milestone verdict: those need 2 passing cases per fault, which a handful of
    # feedback cases can never give.
    lines = ["case                          fault                 repeats      calls  seconds"]
    for (fault, case_id), runs in _by_case(records).items():
        errors = sorted({r.error for r in runs if r.error})
        lines.append(
            f"{case_id:<29} {fault:<21} {' '.join(_mark(r) for r in runs):<12} "
            f"{_mean([r.model_calls for r in runs]):>5.1f}  "
            f"{_mean([r.wall_seconds for r in runs]):>7.0f}"
            + (f"  error: {', '.join(errors)}" if errors else "")
        )
    lines.append("")
    lines.append("feedback cases: reported, not gated")
    return "\n".join(lines)


def format_comparison(agent: Sequence[RunRecord], baseline: Sequence[RunRecord]) -> str:
    def tally(records: Sequence[RunRecord]) -> dict[str, tuple[int, int]]:
        out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for r in records:
            # A baseline has no telemetry tools and cannot meet the telemetry citation rule, so the
            # comparison is about the diagnosis only.
            out[r.fault][0] += r.diagnosis_ok
            out[r.fault][1] += 1
        return {k: (v[0], v[1]) for k, v in out.items()}

    full, base = tally(agent), tally(baseline)
    lines = ["fault                 runs diagnosed correctly: with telemetry   runbook search only"]
    for fault in sorted(set(full) | set(base)):
        a, b = full.get(fault, (0, 0)), base.get(fault, (0, 0))
        lines.append(f"{fault:<21} {a[0]}/{a[1]:<26} {b[0]}/{b[1]}")
    return "\n".join(lines)


def load_records(path: Path) -> tuple[list[RunRecord], int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    known = {f.name for f in fields(RunRecord)}
    return [RunRecord(**{k: v for k, v in r.items() if k in known}) for r in data["records"]], int(
        data["repeats"]
    )


def main(argv: Sequence[str] | None = None) -> int:
    paths = [Path(a) for a in (sys.argv[1:] if argv is None else argv)]
    if not 1 <= len(paths) <= 2:
        print(
            "usage: python -m evals.agent_report AGENT_RUN.json [BASELINE_RUN.json]",
            file=sys.stderr,
        )
        return 2
    feedback = [json.loads(p.read_text(encoding="utf-8")).get("feedback") for p in paths]
    if len(paths) == 2 and any(feedback):
        # Feedback cases are not the 15 cases, so a comparison would mix two different sets.
        print("a feedback record cannot be compared with another run", file=sys.stderr)
        return 2
    records, repeats = load_records(paths[0])
    if feedback[0]:
        print(format_case_results(records))
        return 0
    print(format_report(records, repeats))
    if len(paths) == 2:
        print("\n" + format_comparison(records, load_records(paths[1])[0]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
