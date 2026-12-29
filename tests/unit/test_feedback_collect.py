import json
import random
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace

import httpx
import openai
import pytest
from feedback_spans import T0, FakeApi, chat_trace, newest_batch, root_span, search_span

from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError
from core.settings import FeedbackSettings, load_settings
from evals.feedback import __main__ as command
from evals.feedback import collect as collect_module
from evals.feedback.batch import load_batches
from evals.feedback.collect import collect, load_known_questions
from evals.feedback.review import review
from evals.feedback.reviews import REVIEWS, Review, append_review, load_reviews
from evals.feedback.traces import rebuild
from evals.feedback.triage import TriageVerdict
from evals.langfuse_api import LangfuseError
from fakes import FakeLlm

OK = TriageVerdict(reason="fine", verdict="ok", problem=None)
SUSPECT = TriageVerdict(reason="SECRET REASON", verdict="suspect", problem="unsupported")
SETTINGS = FeedbackSettings(flagged_max=10, random_size=10, judge_max_calls=25)
NOW = T0 + timedelta(hours=5)
SECRET = "https://host.example.com key=abc"


def provider_error() -> openai.APIError:
    return openai.APIConnectionError(message=SECRET, request=httpx.Request("POST", SECRET[:24]))


def collected(api, llm, out_dir, **options):
    defaults = {
        "days": 7,
        "seed": 3,
        "reviewed": set(),
        "known_questions": set(),
        "out_dir": out_dir,
        "now": NOW,
    }
    return collect(api, llm, "PROMPT", SETTINGS, **defaults | options)


def run(api, llm, out_dir, **options):
    result = collected(api, llm, out_dir, **options)
    return result.batch, result.stopped is None


def traces(count: int) -> list[dict]:
    return [
        s
        for n in range(count)
        for s in chat_trace(f"t{n}", n * 60, question=f"question {n}", error="E")
    ]


def test_picked_traces_are_judged_and_saved(tmp_path):
    api = FakeApi([*traces(2), *chat_trace("e1", 500, environment="eval")])
    batch, finished = run(api, FakeLlm(5, [SUSPECT, OK]), tmp_path, reviewed={"t0"})
    assert finished
    assert sorted(api.names_read) == ["chat_request", "invoke_agent"]
    assert api.traces_read == ["t1"]
    assert (batch.listed, batch.skipped, batch.days, batch.seed) == (2, 1, 7, 3)
    assert batch.created_at == NOW
    [item] = batch.items
    assert item.triage == SUSPECT
    assert item.triage_error is None
    assert (item.picked.flagged, item.picked.random) == (True, True)
    assert "check the connection pool" in item.trace.evidence
    assert newest_batch(tmp_path) == batch


def test_the_newest_batch_is_loaded(tmp_path):
    run(FakeApi(traces(1)), FakeLlm(5, [OK]), tmp_path)
    later = NOW + timedelta(days=1)
    newest, _ = run(FakeApi(traces(2)), FakeLlm(5, [OK, OK]), tmp_path, now=later)
    assert newest_batch(tmp_path) == newest


def test_only_the_asked_days_are_listed(tmp_path):
    batch, _ = run(FakeApi(traces(1)), FakeLlm(5), tmp_path, now=T0 + timedelta(days=8))
    assert batch.listed == 0


@pytest.mark.parametrize(
    "spans",
    [
        [root_span(answer=None, error="APIError")],
        [search_span(), root_span()],
        chat_trace(question=""),
    ],
    ids=["no answer", "no evidence", "no question"],
)
def test_a_trace_that_cannot_be_rebuilt_gets_no_judge_call(tmp_path, spans):
    llm = FakeLlm(5)
    batch, finished = run(FakeApi(spans), llm, tmp_path)
    assert finished
    assert llm.calls == 0
    assert (batch.items[0].triage, batch.items[0].triage_error) == (None, None)


@pytest.mark.parametrize("error", [provider_error(), ModelOutputError(SECRET), IndexError(SECRET)])
def test_a_judge_error_is_stored_as_its_type_and_the_next_is_judged(tmp_path, error):
    batch, finished = run(FakeApi(traces(2)), FakeLlm(5, [error, OK]), tmp_path)
    assert finished
    assert [i.triage_error for i in batch.items] == [type(error).__name__, None]
    assert [i.triage for i in batch.items] == [None, OK]
    [path] = tmp_path.iterdir()
    assert "host.example.com" not in path.read_text()


def broken_rebuild(root, spans):
    if root.trace_id == "t1":
        raise RecursionError(SECRET)
    return rebuild(root, spans)


@pytest.mark.parametrize("error", ["HTTP 500", "RecursionError"])
def test_a_trace_that_cannot_be_read_is_left_out_and_the_next_goes_on(tmp_path, monkeypatch, error):
    if error == "RecursionError":
        monkeypatch.setattr(collect_module, "rebuild", broken_rebuild)
    api = FakeApi(traces(2), unreadable=["t1"] if error == "HTTP 500" else [])
    result = collected(api, FakeLlm(5, [OK]), tmp_path)
    assert result.stopped is None
    assert ids(result.batch) == {"t0"}
    assert result.batch.items[0].triage == OK
    assert result.unread == {error: 1}


def test_the_call_limit_keeps_what_was_judged(tmp_path):
    batch, finished = run(FakeApi(traces(3)), FakeLlm(2, [OK, SUSPECT]), tmp_path)
    assert not finished
    assert [i.triage for i in batch.items] == [OK, SUSPECT]
    assert [(i.picked.flagged, i.picked.random) for i in batch.items] == [(True, False)] * 2
    assert newest_batch(tmp_path) == batch


class InterruptedLlm(FakeLlm):
    """Ctrl+C during the second call. FakeLlm raises only what is an Exception."""

    def chat_structured(self, messages, response_model, prompt_chars=None):
        if self.calls == 1:
            raise KeyboardInterrupt
        return super().chat_structured(messages, response_model, prompt_chars)


def test_an_interrupt_keeps_what_was_judged(tmp_path):
    result = collected(FakeApi(traces(3)), InterruptedLlm(5, [SUSPECT]), tmp_path)
    assert result.stopped == "interrupted"
    [item] = newest_batch(tmp_path).items
    assert item.triage == SUSPECT
    assert (item.picked.flagged, item.picked.random) == (True, False)


def test_a_cut_collect_after_a_reviewed_one_names_no_start_of_the_random_group(tmp_path):
    first, _ = run(FakeApi(traces(1)), FakeLlm(5, [OK]), tmp_path)
    api = FakeApi([*traces(1), *chat_trace("n1", AFTER_FIRST), *chat_trace("n2", AFTER_FIRST + 60)])
    options = {"now": LATER, "reviewed": ids(first)}
    cut, finished = run(api, FakeLlm(1, [OK]), tmp_path, **options)
    assert not finished
    assert (drawn(cut), cut.random_after) == (set(), None)
    whole, finished = run(api, FakeLlm(5, [OK, OK]), tmp_path, **options)
    assert finished
    assert (drawn(whole), whole.random_after) == ({"n1", "n2"}, NOW)


def test_an_empty_batch_does_not_hide_the_one_before(tmp_path):
    batch, finished = run(FakeApi([]), FakeLlm(5), tmp_path)
    assert finished
    assert batch.items == ()
    assert list(tmp_path.iterdir()) == []


def windows(*starts, count=20):
    """Unjudged traces, one a minute from each start. Every fourth one is a failure."""
    return [
        root_span(
            trace_id=f"w{number}-{n}",
            seconds=start + n * 60,
            question=f"question {number} {n}",
            answer=None,
            error="E" if n % 4 == 0 else None,
        )
        for number, start in enumerate(starts)
        for n in range(count)
    ]


def drawn(batch):
    return {i.trace.trace_id for i in batch.items if i.picked.random}


def ids(batch):
    return {i.trace.trace_id for i in batch.items}


LATER = NOW + timedelta(days=1)
AFTER_FIRST = (NOW - T0).total_seconds() + 60


def test_a_second_collect_draws_no_random_trace_from_the_window_of_the_first(tmp_path):
    spans = [*windows(0), root_span(trace_id="late", seconds=3000, error="E")]
    first, _ = run(FakeApi(windows(0)), FakeLlm(5), tmp_path)
    second, _ = run(FakeApi(spans), FakeLlm(5), tmp_path, now=LATER, reviewed=ids(first))
    assert drawn(first) and not drawn(second)
    # It started before the first collect, and it is still worth a look.
    assert [(i.trace.trace_id, i.picked.flagged) for i in second.items] == [("late", True)]
    assert second.random_after == NOW


def test_new_traces_after_a_reviewed_collect_are_drawn_failures_included(tmp_path):
    first, _ = run(FakeApi(windows(0)), FakeLlm(5), tmp_path)
    api = FakeApi(windows(0, AFTER_FIRST, count=10))
    second, _ = run(api, FakeLlm(5), tmp_path, now=LATER, reviewed=ids(first))
    assert drawn(second) == {f"w1-{n}" for n in range(10)}


def test_a_collect_that_nobody_reviewed_sets_no_cutoff(tmp_path):
    first, _ = run(FakeApi(windows(0)), FakeLlm(5), tmp_path)
    again, _ = run(FakeApi(windows(0)), FakeLlm(5), tmp_path, now=LATER)
    assert drawn(again) == drawn(first)
    assert again.random_after is None


@pytest.mark.parametrize("content", [None, "{SECRET", b"\xff", '{"created_at": 1}'])
def test_without_a_readable_batch_the_newest_reviewed_trace_is_the_cutoff(tmp_path, content):
    if content is not None:
        data = content if isinstance(content, bytes) else content.encode()
        (tmp_path / "batch-20261228T150000Z.json").write_bytes(data)
    batch, _ = run(FakeApi(windows(0)), FakeLlm(5), tmp_path, reviewed={"w0-3", "w0-14", "gone"})
    assert batch.random_after == T0 + timedelta(minutes=14)
    assert drawn(batch) == {f"w0-{n}" for n in range(15, 20)}


def test_a_cutoff_before_the_window_changes_nothing(tmp_path):
    first, _ = run(FakeApi(windows(0)), FakeLlm(5), tmp_path)
    api = FakeApi(windows(0, AFTER_FIRST + 10 * 86400))
    now = NOW + timedelta(days=11)
    batch, _ = run(api, FakeLlm(5), tmp_path, now=now, reviewed=ids(first))
    assert batch.listed == 20
    assert len(drawn(batch)) == 10
    assert batch.random_after is None


def test_the_random_failure_rate_of_two_collects_is_the_true_rate(tmp_path):
    true_rate, failures, total = 0.25, 0, 0
    for seed in range(100):
        chance = random.Random(seed)
        spans = [
            root_span(
                trace_id=f"{start}-{n}",
                seconds=start + n * 60,
                question=f"question {start} {n}",
                answer=None,
                error="E" if chance.random() < true_rate else None,
            )
            for start in (0, AFTER_FIRST)
            for n in range(30)
        ]
        out_dir, reviewed = tmp_path / str(seed), set()
        for now in (NOW, LATER):
            batch, _ = run(
                FakeApi(spans), FakeLlm(5), out_dir, now=now, seed=seed, reviewed=reviewed
            )
            reviewed |= ids(batch)
            sample = [i for i in batch.items if i.picked.random]
            total += len(sample)
            failures += sum(i.trace.error is not None for i in sample)
    assert total == 2000
    assert failures / total == pytest.approx(true_rate, abs=0.03)


def review_up_to(limit, out_dir, reviews_path, bad):
    """A person who is always right stops after `limit` traces."""
    shown, done = [], []

    def show(text):
        shown.extend(line.split()[0] for line in text.split("Trace:\n")[1:])

    def answer(prompt):
        if prompt.startswith("Is the answer good"):
            if len(done) == limit:
                return "q"
            done.append(shown[-1])
            return "n" if shown[-1] in bad else "y"
        return {"Cause": "tool", "Make ": "n"}.get(prompt[:5], "")

    assert not review(
        load_batches(out_dir)[0],
        reviews_path=reviews_path,
        chat_cases_path=out_dir / "chat.jsonl",
        agent_cases_path=out_dir / "agent.jsonl",
        corpus_dir=out_dir,
        api=None,
        input_fn=answer,
        print_fn=show,
        today=NOW.date(),
    )


def test_a_half_finished_review_before_the_next_collect_keeps_the_rate_true(tmp_path):
    true_rate, failures, total = 0.25, 0, 0
    for seed in range(40):
        chance = random.Random(seed)
        names = [(start, n) for start in (0, AFTER_FIRST) for n in range(30)]
        bad = {f"{start}-{n}" for start, n in names if chance.random() < true_rate}
        spans = [
            root_span(
                trace_id=f"{start}-{n}",
                seconds=start + n * 60,
                question=f"question {start} {n}",
                answer=None,
                error="E" if f"{start}-{n}" in bad else None,
            )
            for start, n in names
        ]
        out_dir, reviews_path = tmp_path / str(seed), tmp_path / f"{seed}.jsonl"
        first, _ = run(FakeApi(spans), FakeLlm(5), out_dir, seed=seed)
        review_up_to(len(first.items) // 2, out_dir, reviews_path, bad)
        reviewed = load_reviews(reviews_path).keys()
        assert len(reviewed) == len(first.items) // 2
        run(FakeApi(spans), FakeLlm(5), out_dir, now=LATER, seed=seed, reviewed=reviewed)
        review_up_to(None, out_dir, reviews_path, bad)
        sample = [r for r in load_reviews(reviews_path).values() if r.random]
        total += len(sample)
        failures += sum(not r.good for r in sample)
    assert total == 800
    assert failures / total == pytest.approx(true_rate, abs=0.04)


def test_known_questions_come_from_all_three_eval_files():
    known = load_known_questions()
    assert len(known) >= 40
    m1 = Path("evals/datasets/m1_questions.jsonl").read_text(encoding="utf-8").splitlines()
    retrieval = Path("evals/datasets/retrieval_cases.jsonl").read_text(encoding="utf-8")
    agent = Path("evals/agent_cases.jsonl").read_text(encoding="utf-8").splitlines()
    for line in (*m1, *retrieval.splitlines(), *agent):
        assert json.loads(line)["question"] in known


@pytest.fixture
def environment(monkeypatch, full_env, tmp_path):
    """The command with fake clients. `use` sets what they return."""
    for name, value in full_env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(collect_module, "OUTPUT_DIR", tmp_path)
    monkeypatch.setattr(collect_module, "REVIEWS", tmp_path / "none" / "reviews.jsonl")
    monkeypatch.setattr(collect_module, "_now", lambda: NOW)

    def use(api, llm):
        monkeypatch.setattr(collect_module.LangfuseApi, "from_env", lambda env: api)
        monkeypatch.setattr(collect_module, "_judge", lambda settings: llm)

    return use


def test_batches_go_to_the_ignored_directory():
    assert collect_module.OUTPUT_DIR.as_posix().endswith("evals/output/feedback")


def test_the_command_prints_only_totals(environment, tmp_path, capsys):
    unread = chat_trace("t4", 400, question="question 4")
    no_evidence = [root_span(trace_id="t3", seconds=300, question="question 3")]
    api = FakeApi([*traces(3), *no_evidence, *unread], unreadable=["t4"])
    environment(api, FakeLlm(5, [SUSPECT, provider_error(), OK]))
    assert command.main(["collect"]) == 0
    out, err = capsys.readouterr()
    for total in (
        "listed 5, skipped 0, collected 4",
        "judged: 2",
        "not judged, no evidence: 1",
        "failed, APIConnectionError: 1",
        "could not be read, HTTP 500: 1",
        str(tmp_path),
    ):
        assert total in out
    # `review` shows the trace id, so a line per trace here would give the verdict away.
    shown = (out + err).replace(str(tmp_path), "")
    for hidden in ("t0", "t1", "t2", "t3", "t4", "suspect", "ok", "unsupported", "flagged"):
        assert hidden not in shown
    for hidden in ("random", "question 1", "The pool is full", "REASON", "host.example", "key"):
        assert hidden not in shown
    assert len(list(tmp_path.iterdir())) == 1


def test_the_command_skips_reviewed_traces(environment, monkeypatch, tmp_path, capsys):
    assert collect_module.REVIEWS != REVIEWS
    monkeypatch.setattr(collect_module, "REVIEWS", tmp_path / "reviews" / "reviews.jsonl")
    reviewed = Review(
        trace_id="t0",
        reviewed_on=NOW.date(),
        source="chat",
        flagged=True,
        random=False,
        judge=None,
        problem=None,
        good=True,
        cause=None,
        note="",
        case_id=None,
        not_repeatable=False,
    )
    append_review(collect_module.REVIEWS, reviewed)
    api = FakeApi(traces(2))
    environment(api, FakeLlm(5, [OK]))
    assert command.main(["collect"]) == 0
    assert "listed 2, skipped 1, collected 1" in capsys.readouterr().out
    assert api.traces_read == ["t1"]


def test_the_command_says_from_when_the_random_group_was_drawn(
    environment, monkeypatch, tmp_path, capsys
):
    environment(FakeApi(traces(3)), FakeLlm(5, [OK, OK, OK]))
    assert command.main(["collect"]) == 0
    assert "started after" not in capsys.readouterr().out
    monkeypatch.setattr(collect_module, "load_reviews", lambda path: {"t0": None})
    environment(FakeApi(traces(3)), FakeLlm(5, [OK, SUSPECT]))
    assert command.main(["collect"]) == 0
    out = capsys.readouterr().out
    [line] = [x for x in out.splitlines() if "random" in x]
    assert line == "random group: only traces that started after 2026-12-28 15:00:00 UTC"
    for hidden in ("suspect", "flagged", "t1", "t2"):
        assert hidden not in out.replace(str(tmp_path), "")


def test_the_command_exits_2_at_the_call_limit(environment, tmp_path, capsys):
    environment(FakeApi(traces(2)), FakeLlm(1, [OK]))
    assert command.main(["collect"]) == 2
    out = capsys.readouterr().out
    assert "call limit" in out
    assert "no random group" in out
    assert len(newest_batch(tmp_path).items) == 1


def test_the_command_exits_2_after_an_interrupt(environment, tmp_path, capsys):
    environment(FakeApi(traces(2)), InterruptedLlm(5, [OK]))
    assert command.main(["collect"]) == 2
    out = capsys.readouterr().out
    assert "interrupted" in out
    assert "no random group" in out
    assert len(newest_batch(tmp_path).items) == 1


@pytest.mark.parametrize("where", ["listing", "reading"])
def test_an_interrupt_before_anything_was_judged_speaks_of_no_batch(
    environment, tmp_path, capsys, where
):
    class Stopped(FakeApi):
        def list_spans(self, *, trace_id=None, **options):
            if where == "listing" or trace_id is not None:
                raise KeyboardInterrupt
            return super().list_spans(trace_id=trace_id, **options)

    environment(Stopped(traces(2)), FakeLlm(5))
    assert command.main(["collect"]) == 2
    out = capsys.readouterr().out
    assert "interrupted" in out
    assert "no batch saved" in out
    for wrong in (str(tmp_path), "this batch", "holds", "no traces"):
        assert wrong not in out
    assert list(tmp_path.iterdir()) == []


def test_the_command_exits_2_when_no_trace_can_be_read(environment, tmp_path, capsys):
    environment(FakeApi(traces(2), unreadable=["t0", "t1"]), FakeLlm(5))
    assert command.main(["collect"]) == 2
    out = capsys.readouterr().out
    assert "could not be read, HTTP 500: 2" in out
    assert "no batch saved" in out
    assert "no traces" not in out
    assert list(tmp_path.iterdir()) == []


def test_no_traces_is_said_and_is_no_failure(environment, capsys):
    environment(FakeApi([]), FakeLlm(5))
    assert command.main(["collect", "--days", "30"]) == 0
    assert "no traces" in capsys.readouterr().out


def test_a_failed_listing_exits_2_with_the_status_only(environment, capsys):
    class Refused(FakeApi):
        def list_spans(self, **_):
            raise LangfuseError("HTTP 401")

    environment(Refused([]), FakeLlm(5))
    assert command.main(["collect"]) == 2
    assert "HTTP 401" in capsys.readouterr().out


def test_missing_langfuse_variables_stop_before_the_judge(monkeypatch, capsys):
    monkeypatch.setattr(collect_module, "_judge", lambda settings: pytest.fail("built a judge"))
    assert command.main(["collect"]) == 2
    assert "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT" in capsys.readouterr().out


def test_a_setup_error_is_printed_as_its_type(monkeypatch, capsys):
    def fail(env):
        raise httpx.InvalidURL(SECRET)

    monkeypatch.setattr(collect_module.LangfuseApi, "from_env", fail)
    assert command.main(["collect"]) == 2
    out, err = capsys.readouterr()
    assert "InvalidURL" in out
    assert "host.example" not in out + err


def test_a_judge_setup_error_is_printed_as_its_type(environment, monkeypatch, capsys):
    def fail(settings):
        raise httpx.InvalidURL(SECRET)

    environment(FakeApi([]), None)
    monkeypatch.setattr(collect_module, "_judge", fail)
    assert command.main(["collect"]) == 2
    out, err = capsys.readouterr()
    assert "InvalidURL" in out
    assert "host.example" not in out + err


def test_the_judge_uses_its_own_deployment_and_limit(monkeypatch, full_env):
    models = []

    def parse(*, model, **_):
        models.append(model)
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(parsed=OK))])

    sdk = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(parse=parse)))
    monkeypatch.setattr(collect_module, "build_sdk_client", lambda settings: sdk)
    settings = load_settings(Path("config/settings.toml"), full_env)
    limits = FeedbackSettings(flagged_max=1, random_size=1, judge_max_calls=2)
    judge = collect_module._judge(settings.model_copy(update={"feedback": limits}))
    for _ in range(2):
        judge.chat_structured([], TriageVerdict)
    with pytest.raises(CallLimitExceeded):
        judge.chat_structured([], TriageVerdict)
    assert models == [settings.eval.judge_deployment] * 2


@pytest.mark.parametrize("days", ["0", "31", "x"])
def test_days_outside_the_kept_30_are_refused(days):
    with pytest.raises(SystemExit) as caught:
        command.main(["collect", "--days", days])
    assert caught.value.code == 2
