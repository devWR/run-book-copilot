"""Writes the weekly report: costs, the failure rate, the judge and the new eval cases.

The report goes into a public repository, so it holds counts, costs and the questions of confirmed
cases, but no note and no other text of a trace.
"""

import json
import math
import os
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

from evals import agent_cases, cases
from evals.agent_cases import AgentCase, load_agent_feedback_cases
from evals.cases import EvalCase, load_feedback_cases
from evals.feedback.reviews import REVIEWS, Review, escape, load_reviews
from evals.feedback.select import EVAL_ENVIRONMENT
from evals.langfuse_api import LangfuseApi, LangfuseError

CHAT_CASES = cases.FEEDBACK_DATASET
AGENT_CASES = agent_cases.FEEDBACK_DATASET
RUNS_DIR = Path(__file__).parents[1] / "runs"
REPORTS_DIR = Path("docs/feedback")

_NO_DATA = "no data"
_NOT_RUN = "not run yet"
_NOT_FINISHED = "not finished"
_ENTRY_POINTS = {"chat_request": "`/chat`", "invoke_agent": "Agent"}
_LANGFUSE_KEEPS = timedelta(days=30)
_WEEK = re.compile(r"([0-9]{4})-W([0-9]{2})")
# As entities and not with backslashes: renderers disagree about a backslash before a pipe in a
# table. An entity is always text.
_MARKDOWN = {ord(c): f"&#{ord(c)};" for c in "\\`*_{}[]()<>#!|~&:@$"}


@dataclass(frozen=True)
class Cost:
    answers: int
    usd: float | None


def week_bounds(week: str) -> tuple[datetime, datetime]:
    match = _WEEK.fullmatch(week)
    if match is None:
        raise ValueError("a week looks like 2027-W01")
    try:
        monday = date.fromisocalendar(int(match[1]), int(match[2]), 1)
        start = datetime(monday.year, monday.month, monday.day, tzinfo=UTC)
        return start, start + timedelta(days=7)
    except (ValueError, OverflowError):
        raise ValueError("there is no such week; a week looks like 2027-W01") from None


def read_costs(api: LangfuseApi, week: str) -> dict[str, Cost]:
    """Per trace name, with the queries of the dashboard's "Cost per answer" widget."""
    start, end = week_bounds(week)

    def ask(measure: str, aggregation: str) -> dict[str, float]:
        rows = api.query_metrics(
            {
                "view": "observations",
                "dimensions": [{"field": "traceName"}],
                "metrics": [{"measure": measure, "aggregation": aggregation}],
                "filters": [
                    {
                        "type": "stringOptions",
                        "column": "environment",
                        "operator": "none of",
                        "value": [EVAL_ENVIRONMENT],
                    }
                ],
                "fromTimestamp": f"{start:%Y-%m-%dT%H:%M:%SZ}",
                "toTimestamp": f"{end:%Y-%m-%dT%H:%M:%SZ}",
            }
        )
        found: dict[str, float] = {}
        for row in rows:
            # A missing name can come as null and as an empty text.
            name, value = row["traceName"] or "", row[f"{aggregation}_{measure}"]
            if value is not None:
                found[name] = found.get(name, 0.0) + _number(value)
        return found

    usd = ask("totalCost", "sum")
    answers = ask("traceId", "uniq")
    return {n: Cost(int(answers.get(n, 0)), usd.get(n)) for n in usd.keys() | answers.keys()}


def _number(value: Any) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError
    return number


def load_runs(directory: Path) -> list[dict[str, Any]]:
    """The newest feedback record of the gate and of the agent eval, if there is one."""
    runs = []
    for kind in ("gate", "agent"):
        # The names hold the time, so they sort by age.
        paths = sorted(directory.glob(f"{kind}-*-feedback.json"))
        if paths:
            try:
                runs.append(json.loads(paths[-1].read_text(encoding="utf-8")))
            except (OSError, ValueError) as exc:
                raise ValueError(f"{paths[-1].name}: {type(exc).__name__}") from None
    return runs


def build_report(
    *,
    week: str,
    trial: bool,
    costs: Mapping[str, Cost] | None,
    reviews: Mapping[str, Review],
    chat_cases: Sequence[EvalCase],
    agent_cases: Sequence[AgentCase],
    runs: Sequence[Mapping[str, Any]],
) -> str:
    """`costs` is None when Langfuse could not be read."""
    start, end = week_bounds(week)
    first, last = start.date(), end.date() - timedelta(days=1)
    of_week = [r for r in reviews.values() if first <= r.reviewed_on <= last]
    sample = [r for r in of_week if r.random]
    new_cases = [
        (case, result(case.id, runs))
        for group, result in ((chat_cases, _chat_result), (agent_cases, _agent_result))
        for case in group
        if case.added_on is not None and first <= case.added_on <= last
    ]
    kind = (
        "**Trial round.** The questions were asked to test the loop, so do not quote the failure "
        "rate."
        if trial
        else "Real use."
    )
    lines = [
        f"# Feedback report {week}",
        "",
        f"{first} to {last}. {kind}",
        "",
        "Written by `python -m evals.feedback report`. Do not edit: a new run for this week "
        "replaces it.",
        "",
        *_cost_section(costs),
        *_rate_section(of_week, sample),
        *_cause_section(of_week),
        *_judge_section(sample),
        *_case_section(of_week, new_cases, reviews),
    ]
    return "\n".join(lines).rstrip("\n") + "\n"


def _table(*rows: Sequence[object]) -> list[str]:
    head, *body = ["| " + " | ".join(str(cell) for cell in row) + " |" for row in rows]
    return [head, "|" + "---|" * len(rows[0]), *body, ""]


def _of(count: int, total: int) -> str:
    return f"{count} of {total}" if total else _NO_DATA


def _cost_section(costs: Mapping[str, Cost] | None) -> list[str]:
    rows: list[Sequence[object]] = [
        ("Entry point", "Answers", "Cost (USD)", "Cost per answer (USD)")
    ]
    for name, label in _ENTRY_POINTS.items():
        if costs is None:
            rows.append((label, _NO_DATA, _NO_DATA, _NO_DATA))
            continue
        cost = costs.get(name, Cost(0, None))
        if cost.answers and cost.usd is not None:
            usd, each = f"{cost.usd:.4f}", f"{cost.usd / cost.answers:.4f}"
        else:
            usd = each = _NO_DATA
        rows.append((label, cost.answers, usd, each))
    lines = [
        "## Cost per answer",
        "",
        *_table(*rows),
        "Questions asked in this week, UTC, refusals included. Eval traffic is left out.",
        "",
    ]
    elsewhere = sum(c.usd or 0.0 for n, c in (costs or {}).items() if n not in _ENTRY_POINTS)
    if elsewhere > 0:
        lines += [
            f"Another {elsewhere:.4f} USD belongs to traces that have neither name. Whatever "
            "part of it comes from answers makes the cost per answer above too low.",
            "",
        ]
    return lines


def _rate_section(of_week: Sequence[Review], sample: Sequence[Review]) -> list[str]:
    failures = sum(not r.good for r in sample)
    return [
        "## Failure rate",
        "",
        f"Failures in the random group: {_of(failures, len(sample))}",
        "",
        f"Traces reviewed in this week: {len(of_week)}. The ones that were only flagged are not in "
        "the rate, because they were chosen for looking bad.",
        "",
    ]


def _cause_section(of_week: Sequence[Review]) -> list[str]:
    causes = Counter(r.cause for r in of_week if r.cause is not None)
    lines = ["## Causes", ""]
    if not causes:
        return [*lines, "no failures" if of_week else _NO_DATA, ""]
    ranked = sorted(causes.items(), key=lambda item: (-item[1], item[0]))
    return [
        *lines,
        "All failures of the week, flagged ones too.",
        "",
        *_table(("Cause", "Failures"), *ranked),
    ]


def _judge_section(sample: Sequence[Review]) -> list[str]:
    judged = [r for r in sample if r.judge is not None]
    failures = [r for r in judged if not r.good]
    good = [r for r in judged if r.good]
    caught = sum(r.judge == "suspect" for r in failures)
    alarms = sum(r.judge == "suspect" for r in good)
    return [
        "## The judge on the random group",
        "",
        f"- Failures it caught: {_of(caught, len(failures))}",
        f"- Failures it missed: {_of(len(failures) - caught, len(failures))}",
        f"- Good answers it suspected (false alarms): {_of(alarms, len(good))}",
        f"- Not judged, so left out: {len(sample) - len(judged)}",
        "",
        "The judge compares an answer only with the evidence the model saw. It cannot notice that "
        "retrieval missed the right document or that the agent never asked for the right data.",
        "",
    ]


def _case_section(
    of_week: Sequence[Review],
    new_cases: Sequence[tuple[EvalCase | AgentCase, str]],
    reviews: Mapping[str, Review],
) -> list[str]:
    lines = ["## New eval cases", ""]
    if new_cases:
        rows = []
        for case, result in new_cases:
            review = reviews.get(case.source_trace_id or "")
            cause = (review and review.cause) or "unknown"
            rows.append((_plain(case.id), _plain(case.question), cause, result))
        lines += [
            *_table(("Case", "Question", "Cause", "Newest run"), *rows),
            "The last column comes from the newest `--feedback` run of the gate and of the agent "
            "eval.",
        ]
    else:
        lines.append("none")
    without = [r for r in of_week if not r.good and r.case_id is None]
    unrepeatable = sum(r.not_repeatable for r in without)
    return [
        *lines,
        "",
        f"- Failures that could not become a case, because no known fault was active: "
        f"{unrepeatable}",
        f"- Failures without a case for another reason: {len(without) - unrepeatable}",
        "",
    ]


def _chat_result(case_id: str, runs: Sequence[Mapping[str, Any]]) -> str:
    # Not from `case_ids`: a stopped run also lists there the cases that it never reached.
    for run in runs:
        for outcome in run.get("outcomes", ()):
            if outcome["case_id"] == case_id:
                right = outcome["correct"] if outcome["answerable"] else outcome["refused_ok"]
                return "not reproduced" if right else "failed again"
        if any(error["case_id"] == case_id for error in run.get("errors", ())):
            return _NOT_FINISHED
    return _NOT_RUN


def _agent_result(case_id: str, runs: Sequence[Mapping[str, Any]]) -> str:
    records = [r for run in runs for r in run.get("records", ()) if r["case_id"] == case_id]
    if not records:
        return _NOT_RUN
    finished = [r for r in records if not r["error"]]
    if not finished:
        return _NOT_FINISHED
    failed = sum(not r["passed"] for r in finished)
    counts = f"{failed} of {len(finished)} finished runs failed"
    if len(finished) < len(records):
        counts += f", {len(records) - len(finished)} not finished"
    return f"{'failed again' if failed else 'not reproduced'} ({counts})"


def _plain(text: str) -> str:
    """One line that a markdown renderer shows as it is."""
    shown = escape(" ".join(text.split())).translate(_MARKDOWN)
    # GitHub makes a link of a bare address that starts like this.
    return re.sub(r"(?i)(www)\.", r"\1&#46;", shown)


def _now() -> datetime:
    return datetime.now(UTC)


def _costs(week: str, now: datetime) -> tuple[dict[str, Cost] | None, str | None]:
    """The costs, or None and the reason, which never holds the text of an error."""
    if week_bounds(week)[0] < now - _LANGFUSE_KEEPS:
        # A part of the week would look like the whole week.
        return None, "Langfuse keeps traces for 30 days and this week began earlier"
    api: LangfuseApi | None = None
    try:
        api = LangfuseApi.from_env(os.environ)
        return read_costs(api, week), None
    except LangfuseError as exc:
        return None, str(exc)
    except Exception as exc:
        return None, type(exc).__name__
    finally:
        if api is not None:
            api.close()


def main(week: str | None, trial: bool) -> int:
    now = _now()
    if week is None:
        year, number, _ = now.isocalendar()
        week = f"{year}-W{number:02d}"
    try:
        chat, agent = load_feedback_cases(CHAT_CASES), load_agent_feedback_cases(AGENT_CASES)
        runs = load_runs(RUNS_DIR)
    except ValueError as exc:
        # Both loaders name the file and hold none of its text.
        print(f"report not run: {exc}")
        return 2
    costs, problem = _costs(week, now)
    if problem is not None:
        print(f"warning: no cost data, {problem}")
    text = build_report(
        week=week,
        trial=trial,
        costs=costs,
        reviews=load_reviews(REVIEWS),
        chat_cases=chat,
        agent_cases=agent,
        runs=runs,
    )
    path = REPORTS_DIR / f"{week}.md"
    replaced = path.exists()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"report written to {path}" + (", replaced the earlier one" if replaced else ""))
    return 0
