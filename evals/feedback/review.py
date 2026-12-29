"""One person decides in the terminal whether each collected answer was good.

The judge's verdict and the reason a trace was picked stay hidden until the person's answer is
stored, so they cannot influence it. A confirmed failure can become an eval case.
"""

import json
import os
import random
import re
import uuid
from collections.abc import Callable, Mapping, Set
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from core.settings import SettingsError, load_settings
from demo_system.ground_truth import load_faults
from evals import agent_cases, cases
from evals.agent_cases import AgentCase, load_agent_feedback_cases, names_fault
from evals.cases import EvalCase, load_feedback_cases
from evals.feedback.batch import Batch, BatchItem, load_newest
from evals.feedback.collect import OUTPUT_DIR
from evals.feedback.reviews import (
    REVIEWS,
    Cause,
    Review,
    append_line,
    append_review,
    escape,
    json_line,
    load_reviews,
)
from evals.langfuse_api import LangfuseApi, Score

CHAT_CASES = cases.FEEDBACK_DATASET
AGENT_CASES = agent_cases.FEEDBACK_DATASET

_YES_NO = {"y": True, "n": False, "yes": True, "no": False}
_CAUSES: dict[str, Cause] = {
    "r": "retrieval",
    "p": "prompt",
    "t": "tool",
    "m": "model",
    "retrieval": "retrieval",
    "prompt": "prompt",
    "tool": "tool",
    "model": "model",
}
_TYPES = {
    "e": "easy",
    "a": "ambiguous",
    "u": "unanswerable",
    "easy": "easy",
    "ambiguous": "ambiguous",
    "unanswerable": "unanswerable",
}
_MAX_SIMILAR = 10
_CASE_ID = re.compile(r"f([0-9]+)")
_SCORE_NAMESPACE = uuid.UUID("5b0c7f0e-3a53-4c1c-9a53-0d6a3f1f6c2e")


class _Stop(Exception):
    pass


class _Terminal:
    def __init__(self, input_fn: Callable[[str], str], print_fn: Callable[[str], None]) -> None:
        self._input = input_fn
        self._print = print_fn

    def say(self, text: str) -> None:
        # Everything is escaped here, so no caller can forget it for the text of a trace.
        self._print(escape(text))

    def ask(self, prompt: str) -> str:
        # A terminal with another encoding can give lone surrogates, which no file can hold.
        typed = self._input(prompt).encode("utf-8", "replace").decode("utf-8").strip()
        if typed.lower() == "q":
            raise _Stop
        return typed

    def ask_text(self, prompt: str) -> str:
        while not (typed := self.ask(prompt)):
            self.say("This cannot be empty.")
        return typed

    def choose[T](self, prompt: str, options: Mapping[str, T]) -> T:
        while (typed := self.ask(prompt).lower()) not in options:
            self.say(f"Enter one of: {', '.join(options)}")
        return options[typed]

    def pick(self, prompt: str, offered: tuple[str, ...], known: Set[str], kind: str) -> list[str]:
        """Numbers of the offered names, or names, separated by commas."""
        numbers = {str(n): name for n, name in enumerate(offered, 1)}
        for number, name in numbers.items():
            self.say(f"  {number}. {name}")
        if not offered:
            self.say("  (none)")
        while True:
            typed = [part.strip() for part in self.ask(prompt).split(",") if part.strip()]
            names = list(dict.fromkeys(numbers.get(part, part) for part in typed))
            unknown = [name for name in names if name not in known]
            if names and not unknown:
                return names
            for name in unknown:
                self.say(f"{name}: not {kind}")
                similar = sorted(k for k in known if name.lower() in k.lower())[:_MAX_SIMILAR]
                if similar:
                    self.say("  Similar names:\n    " + "\n    ".join(similar))
            if not names:
                self.say("Name at least one.")


def review(
    batch: Batch,
    *,
    reviews_path: Path,
    chat_cases_path: Path,
    agent_cases_path: Path,
    corpus_dir: Path,
    api: LangfuseApi | None,
    input_fn: Callable[[str], str],
    print_fn: Callable[[str], None],
    today: date,
) -> int:
    terminal = _Terminal(input_fn, print_fn)
    stored = load_reviews(reviews_path)
    used_ids = {r.case_id for r in stored.values() if r.case_id}
    writer = _CaseWriter(terminal, chat_cases_path, agent_cases_path, corpus_dir, today, used_ids)
    try:
        writer.existing()
    except ValueError as exc:
        # The loaders name the file and the line. A new case would not make the file readable.
        terminal.say(f"review not run: {exc}")
        return 2
    here = {i.trace.trace_id for i in batch.items}
    lost = sum(_is_open(r) for trace_id, r in stored.items() if trace_id not in here)
    if lost:
        terminal.say(f"{lost} failure(s) of earlier batches can no longer become cases here.")
    pending = [i for i in _order(batch) if _is_open(stored.get(i.trace.trace_id))]
    if not pending:
        terminal.say("nothing left to review")
        return 0
    scores = _Scores(terminal, api)
    terminal.say(f"{len(pending)} to review. Enter q at any prompt to stop.")
    try:
        for number, item in enumerate(pending, 1):
            terminal.say(f"\n===== {number} of {len(pending)} =====\n")
            terminal.say(_screen(item))
            decided = stored.get(item.trace.trace_id)
            if decided is None:
                decided = _decide(terminal, item, today)
                append_review(reviews_path, decided)
                terminal.say(_verdict(item))
                scores.send(item, decided)
            else:
                terminal.say(f"You already called this a failure, cause: {decided.cause}.")
                terminal.say(_verdict(item))
            if not decided.good:
                outcome = writer.add(item, decided)
                if outcome:
                    append_review(reviews_path, decided.model_copy(update=outcome))
    except (_Stop, KeyboardInterrupt, EOFError):
        terminal.say("\nstopped: every stored answer is kept, run review again to continue")
    return 0


def _order(batch: Batch) -> list[BatchItem]:
    # The batch lists the flagged traces first, which would give the group away.
    items = list(batch.items)
    random.Random(batch.seed).shuffle(items)
    return items


def _is_open(stored: Review | None) -> bool:
    if stored is None:
        return True
    return not (stored.good or stored.case_id or stored.not_repeatable)


def _screen(item: BatchItem) -> str:
    """Leaves out the error, the refusal reason and the stop reason: they are what flags a trace."""
    trace = item.trace
    if trace.citations is None:
        citations = "(not recorded in this trace)"
    else:
        citations = "\n".join(f"{c.chunk_id}: {c.quote}" for c in trace.citations)
    # Long evidence pushes what is above it off the screen, so the answer comes after it.
    blocks = [("Trace", f"{trace.trace_id} ({trace.source})"), ("Question", trace.question)]
    if trace.source == "agent":
        blocks.append(("Tool calls", "\n".join(trace.tool_calls)))
    blocks += [
        ("Evidence", trace.evidence),
        ("Question, again", trace.question),
        ("Answer", trace.answer or ""),
        ("Citations", citations),
    ]
    return "\n\n".join(f"{name}:\n{_indent(text or '(none)')}" for name, text in blocks) + "\n"


def _indent(text: str) -> str:
    # The text of a trace could otherwise look like a heading or a message of this program.
    return "  " + text.replace("\n", "\n  ")


def _decide(terminal: _Terminal, item: BatchItem, today: date) -> Review:
    good = terminal.choose("Is the answer good? [y/n]: ", _YES_NO)
    cause = None
    if not good:
        cause = terminal.choose("Cause? [r]etrieval, [p]rompt, [t]ool or [m]odel: ", _CAUSES)
    note = terminal.ask(
        "Note, optional. The file is PUBLIC, so copy nothing from the trace and name nothing "
        "internal: "
    )
    return Review(
        trace_id=item.trace.trace_id,
        reviewed_on=today,
        source=item.trace.source,
        flagged=item.picked.flagged,
        random=item.picked.random,
        judge=item.triage.verdict if item.triage else None,
        problem=item.triage.problem if item.triage else None,
        good=good,
        cause=cause,
        note=note,
        case_id=None,
        not_repeatable=False,
    )


def _verdict(item: BatchItem) -> str:
    if item.triage is None:
        judge = f"not judged, {item.triage_error or 'nothing to compare'}"
    else:
        judge = ", ".join(filter(None, (item.triage.verdict, item.triage.problem)))
        judge += "\n" + _indent(item.triage.reason)
    groups = [
        name
        for name, member in (("flagged", item.picked.flagged), ("random", item.picked.random))
        if member
    ]
    group = " and ".join(groups) or "none, collect was cut short"
    trace = item.trace
    ended = [
        f"{name}: {value}"
        for name, value in (
            ("error", trace.error),
            ("refusal reason", trace.refusal_reason),
            ("stop reason", trace.stop_reason),
        )
        if value
    ]
    return "\n".join(["", f"Judge: {judge}", f"Group: {group}", *ended])


class _CaseWriter:
    def __init__(
        self,
        terminal: _Terminal,
        chat_path: Path,
        agent_path: Path,
        corpus_dir: Path,
        today: date,
        used_ids: Set[str],
    ) -> None:
        self._terminal = terminal
        self._chat_path = chat_path
        self._agent_path = agent_path
        self._corpus_dir = corpus_dir
        self._today = today
        self._used_ids = used_ids

    def existing(self) -> list[EvalCase | AgentCase]:
        return [
            *load_feedback_cases(self._chat_path),
            *load_agent_feedback_cases(self._agent_path),
        ]

    def add(self, item: BatchItem, decided: Review) -> dict[str, Any]:
        """Returns what changes in the review. Nothing if there is no case yet."""
        trace = item.trace
        existing = self.existing()
        for case in existing:
            # A stop between the two writes leaves a case that its review does not name.
            if case.source_trace_id == trace.trace_id:
                return {"case_id": case.id}
        if not trace.question.strip():
            self._terminal.say("The trace has no question, so it cannot become an eval case.")
            return {}
        if not self._terminal.choose("Make it an eval case? [y/n]: ", _YES_NO):
            return {}
        fields = self._chat(item, decided) if trace.source == "chat" else self._agent(item)
        if fields is None:
            self._terminal.say("Without a known fault the runner cannot repeat it. Counted only.")
            return {"not_repeatable": True}
        case_id = _next_id({c.id for c in existing} | self._used_ids)
        line = json_line(
            {
                "id": case_id,
                "question": trace.question,
                **fields,
                "source_trace_id": trace.trace_id,
                "added_on": self._today.isoformat(),
            }
        )
        try:
            (EvalCase if trace.source == "chat" else AgentCase).model_validate(json.loads(line))
        except ValidationError as exc:
            for error in exc.errors(include_input=False, include_url=False):
                self._terminal.say(f"No case written: {error['msg']}")
            return {}
        self._terminal.say(f"\n{line}\n")
        if not self._terminal.choose(
            "This line goes into a PUBLIC repository. Does it hold no real or internal data, and "
            "should it be written? [y/n]: ",
            _YES_NO,
        ):
            self._terminal.say("No case written.")
            return {}
        append_line(self._chat_path if trace.source == "chat" else self._agent_path, line)
        self._terminal.say(f"Case {case_id} written.")
        return {"case_id": case_id}

    def _chat(self, item: BatchItem, decided: Review) -> dict[str, Any]:
        kind = self._terminal.choose("Type? [e]asy, [a]mbiguous or [u]nanswerable: ", _TYPES)
        documents: list[str] = []
        answer = ""
        if kind != "unanswerable":
            # Compared as names and never opened as paths, so "../" cannot leave the corpus.
            corpus = {
                p.relative_to(self._corpus_dir).as_posix() for p in self._corpus_dir.rglob("*.md")
            }
            self._terminal.say("Retrieved documents:")
            documents = self._terminal.pick(
                "Expected documents, as numbers or paths with commas: ",
                item.trace.documents,
                corpus,
                "a document of the corpus",
            )
            answer = self._terminal.ask_text("Reference answer, in your own words: ")
        return {
            "type": kind,
            "expected_documents": documents,
            "reference_answer": answer,
            "notes": decided.note or f"cause: {decided.cause}",
        }

    def _agent(self, item: BatchItem) -> dict[str, Any] | None:
        faults = load_faults()
        self._terminal.say("Which fault was active?")
        # Without its cause: that would suggest the diagnosis.
        for fault in faults:
            self._terminal.say(f"  {fault.id}. {fault.switch} ({fault.service})")
        self._terminal.say("  0. none or unknown")
        options = {str(f.id): f.switch for f in faults} | {"0": None}
        while True:
            switch = self._terminal.choose("Fault number: ", options)
            if switch is None:
                return None
            if not names_fault(item.trace.question, switch):
                break
            self._terminal.say("The question names it, so it cannot be used with this fault.")
        diagnosis = self._terminal.ask_text("Expected diagnosis, in your own words: ")
        self._terminal.say("Tools:")
        tools = self._terminal.pick(
            "Expected tools, as numbers or names with commas: ",
            tuple(sorted(agent_cases.TOOLS)),
            agent_cases.TOOLS,
            "a tool",
        )
        # One at a time, because a piece of evidence can hold a comma.
        evidence = [self._terminal.ask_text("Text that the cited evidence must hold: ")]
        while more := self._terminal.ask("Another one, or Enter to go on: "):
            evidence.append(more)
        return {
            "fault": switch,
            "expect_tools": tools,
            "expect_diagnosis": diagnosis,
            "expect_evidence": evidence,
        }


def _next_id(used: Set[str]) -> str:
    # A case that was moved to the main set is only known from its review.
    numbers = [int(m[1]) for case_id in used if (m := _CASE_ID.fullmatch(case_id))]
    return f"f{max(numbers, default=0) + 1:03d}"


class _Scores:
    """Best effort: the reviews file is the source of truth."""

    def __init__(self, terminal: _Terminal, api: LangfuseApi | None) -> None:
        self._terminal = terminal
        self._api = api
        self._warned = False
        if api is None:
            self._warn("Langfuse is not set up")

    def send(self, item: BatchItem, decided: Review) -> None:
        if self._api is None:
            return
        values = {"human_ok": float(decided.good)}
        if decided.judge is not None:
            values["judge_ok"] = float(decided.judge == "ok")
        trace = item.trace
        scores = [
            Score(
                # The same id each time, so that a repeated review replaces its score.
                str(uuid.uuid5(_SCORE_NAMESPACE, f"{trace.trace_id}\0{name}")),
                trace.trace_id,
                trace.root_span_id,
                name,
                value,
                environment=trace.environment,
            )
            for name, value in values.items()
        ]
        try:
            rejected = self._api.send_scores(scores)
        except Exception as exc:
            self._warn(type(exc).__name__)
            return
        if rejected:
            self._warn("Langfuse rejected a score")

    def _warn(self, reason: str) -> None:
        if not self._warned:
            self._terminal.say(f"warning: scores not sent, {reason}. The review goes on.")
        self._warned = True


def _langfuse() -> LangfuseApi | None:
    try:
        return LangfuseApi.from_env(os.environ)
    except Exception:
        # `review` says that no scores are sent. The text of a client error can hold the URL.
        return None


def _today() -> date:
    # The weeks of the report are UTC weeks.
    return datetime.now(UTC).date()


def main() -> int:
    try:
        batch = load_newest(OUTPUT_DIR)
    except FileNotFoundError:
        print("review not run: no batch yet, run `collect` first")
        return 2
    except (OSError, ValueError) as exc:
        # The text of a validation error can hold the text of a trace.
        print(f"review not run: the newest batch cannot be read, {type(exc).__name__}")
        return 2
    try:
        corpus_dir = load_settings().ingestion.corpus_dir
    except SettingsError as exc:
        print(f"review not run: {exc}")
        return 2
    api = _langfuse()
    try:
        return review(
            batch,
            reviews_path=REVIEWS,
            chat_cases_path=CHAT_CASES,
            agent_cases_path=AGENT_CASES,
            corpus_dir=corpus_dir,
            api=api,
            input_fn=input,
            print_fn=print,
            today=_today(),
        )
    finally:
        if api is not None:
            api.close()
