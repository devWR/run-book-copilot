import json
from datetime import UTC, date, datetime, timedelta

import pytest
from feedback_spans import T0, newest_batch

from evals.agent_cases import load_agent_feedback_cases
from evals.cases import load_feedback_cases
from evals.feedback import __main__ as command
from evals.feedback import review as review_module
from evals.feedback.batch import Batch, BatchItem, save
from evals.feedback.review import review
from evals.feedback.reviews import REVIEWS, Review, append_review, load_reviews
from evals.feedback.select import Picked
from evals.feedback.traces import FeedbackTrace
from evals.feedback.triage import TriageVerdict
from evals.langfuse_api import LangfuseError
from rag.models import Citation

TODAY = date(2026, 12, 29)
SUSPECT = TriageVerdict(reason="JUDGE REASON", verdict="suspect", problem="unsupported")
OK = TriageVerdict(reason="JUDGE REASON", verdict="ok", problem=None)
DOCUMENT = "runbooks/orders-503.md"
OTHER_DOCUMENT = "services/orders.md"
SECRET = "https://host.example.com key=abc"


def item(trace_id="t1", *, triage=SUSPECT, flagged=True, random=False, triage_error=None, **trace):
    fields = {
        "trace_id": trace_id,
        "root_span_id": f"{trace_id}-root",
        "source": "chat",
        "environment": "dev",
        "started_at": T0,
        "question": f"QUESTION of {trace_id}",
        "answer": "ANSWER TEXT",
        "refusal_reason": None,
        "citations": (Citation(chunk_id=f"{DOCUMENT}#checks#0", quote="QUOTE TEXT"),),
        "stop_reason": None,
        "error": None,
        "evidence": "EVIDENCE TEXT",
        "tool_calls": (),
        "documents": (DOCUMENT, OTHER_DOCUMENT),
    }
    return BatchItem(
        trace=FeedbackTrace(**fields | trace),
        picked=Picked(trace_id=trace_id, flagged=flagged, random=random),
        triage=triage,
        triage_error=triage_error,
    )


def agent_item(trace_id="t1", **trace):
    calls = ('query_metrics {"service": "orders"}',)
    return item(trace_id, source="agent", tool_calls=calls, **trace)


def batch(*items, seed=3):
    return Batch(
        created_at=T0,
        days=7,
        seed=seed,
        prompt_version="p",
        listed=len(items),
        skipped=0,
        items=items,
    )


def at(hour, *items, seed=3):
    return batch(*items, seed=seed).model_copy(update={"created_at": T0.replace(hour=hour)})


class Scores:
    """Keeps what is sent, as `LangfuseApi.send_scores` receives it."""

    def __init__(self, error=None, rejected=0):
        self.sent = []
        self.error = error
        self.rejected = rejected

    def send_scores(self, scores, timeout_s=5.0):
        if self.error:
            raise self.error
        self.sent.extend(scores)
        return self.rejected

    def close(self):
        pass


class Desk:
    """One person at a terminal. An exception in the answers is raised instead of typed."""

    def __init__(self, tmp_path):
        self.reviews = tmp_path / "reviews.jsonl"
        self.chat = tmp_path / "feedback_cases.jsonl"
        self.agent = tmp_path / "agent_feedback_cases.jsonl"
        self.corpus = tmp_path / "corpus"
        for name in (DOCUMENT, OTHER_DOCUMENT):
            (self.corpus / name).parent.mkdir(parents=True, exist_ok=True)
            (self.corpus / name).write_text("text")
        (tmp_path / "outside.md").write_text("text")
        self.prompts = []
        self.screen = ""
        self.api = Scores()
        self.on_input = lambda prompt: None

    def run(self, batches, *answers):
        left = list(answers)
        self.prompts, self.screen = [], ""

        def ask(prompt):
            self.on_input(prompt)
            self.prompts.append(prompt)
            self.screen += prompt
            assert left, f"unexpected prompt: {prompt}"
            answer = left.pop(0)
            if isinstance(answer, type):
                raise answer
            self.screen += answer + "\n"
            return answer

        def show(text):
            self.screen += text + "\n"

        code = review(
            [batches] if isinstance(batches, Batch) else batches,
            reviews_path=self.reviews,
            chat_cases_path=self.chat,
            agent_cases_path=self.agent,
            corpus_dir=self.corpus,
            api=self.api,
            input_fn=ask,
            print_fn=show,
            today=TODAY,
        )
        assert left == [], "answers that were not asked for"
        return code

    @property
    def stored(self):
        return load_reviews(self.reviews)


@pytest.fixture
def desk(tmp_path):
    return Desk(tmp_path)


FAILED = ("n", "retrieval", "my note")
CHAT_CASE = ("y", "easy", "1", "The pool is full.", "y")
AGENT_CASE = ("y", "2", "payments fails", "query_metrics, search_logs", "payments", "5xx", "", "y")


# The reviews file


def make_review(trace_id="t1", **fields):
    defaults = {
        "trace_id": trace_id,
        "reviewed_on": TODAY,
        "source": "chat",
        "flagged": True,
        "random": False,
        "judge": "suspect",
        "problem": "unsupported",
        "good": False,
        "cause": "tool",
        "note": "",
        "case_id": None,
        "not_repeatable": False,
    }
    return Review(**defaults | fields)


def test_the_last_line_of_a_trace_wins(tmp_path):
    path = tmp_path / "new" / "reviews.jsonl"
    assert load_reviews(path) == {}
    for r in (make_review(), make_review("t2"), make_review(case_id="f001")):
        append_review(path, r)
    assert load_reviews(path) == {"t1": make_review(case_id="f001"), "t2": make_review("t2")}
    assert len(path.read_text().splitlines()) == 3


def test_a_torn_last_line_is_skipped_and_the_next_one_is_not_lost(tmp_path):
    path = tmp_path / "reviews.jsonl"
    append_review(path, make_review())
    # Cut in the middle of a character.
    with path.open("ab") as f:
        f.write('{"trace_id": "t2", "note": "ż'.encode()[:-1])
    before = path.read_bytes()
    assert list(load_reviews(path)) == ["t1"]
    append_review(path, make_review("t3"))
    assert list(load_reviews(path)) == ["t1", "t3"]
    assert path.read_bytes().startswith(before)


@pytest.mark.parametrize("fields", [{"cause": None}, {"good": True}])
def test_only_a_failure_has_a_cause(fields):
    with pytest.raises(ValueError, match="cause"):
        make_review(**fields)


def test_reviews_are_kept_in_git():
    assert REVIEWS.as_posix() == "evals/feedback/reviews.jsonl"


# The review


def test_the_order_is_random_and_fixed_by_the_seed(desk):
    items = [item(f"t{n}") for n in range(8)]

    def order(seed):
        desk.reviews.unlink(missing_ok=True)
        assert desk.run(batch(*items, seed=seed), *["y", ""] * 8) == 0
        return list(desk.stored)

    first = order(3)
    assert first == order(3)
    assert first != order(4)
    assert first != [f"t{n}" for n in range(8)]
    assert sorted(first) == [f"t{n}" for n in range(8)]


def test_the_first_screen_shows_the_trace_but_not_the_verdict_or_the_group(desk):
    shown = {}
    desk.on_input = lambda prompt: shown.setdefault("first", desk.screen)
    trace = agent_item(refusal_reason="model_refused", stop_reason="max_steps", error="APIError")
    desk.run(batch(trace), "y", "")
    first = shown["first"]
    for text in ("QUESTION of t1", "ANSWER TEXT", "QUOTE TEXT", f"{DOCUMENT}#checks#0"):
        assert text in first
    assert "EVIDENCE TEXT" in first
    assert 'query_metrics {"service": "orders"}' in first
    # The last three are what puts a trace in the flagged group.
    for hidden in (
        "suspect",
        "unsupported",
        "JUDGE",
        "flagged",
        "random",
        "model_refused",
        "max_steps",
        "APIError",
    ):
        assert hidden not in first


def test_the_verdict_is_shown_only_after_the_answer_is_stored(desk):
    def check(prompt):
        if "t1" not in desk.stored:
            for hidden in ("suspect", "JUDGE REASON", "flagged"):
                assert hidden not in desk.screen + prompt

    desk.on_input = check
    seen = []

    class Watched(Scores):
        def send_scores(self, scores, timeout_s=5.0):
            seen.append(dict(desk.stored))
            return 0

    desk.api = Watched()
    desk.run(batch(item()), *FAILED, "n")
    assert "suspect, unsupported" in desk.screen
    assert "JUDGE REASON" in desk.screen
    assert "flagged" in desk.screen
    assert list(seen[0]) == ["t1"]


def test_a_trace_without_a_verdict_says_so(desk):
    desk.run(batch(item(triage=None, triage_error="HTTP 500", answer=None)), "y", "")
    assert "not judged, HTTP 500" in desk.screen
    assert (desk.stored["t1"].judge, desk.stored["t1"].problem) == (None, None)


def test_a_trace_in_neither_group_says_so(desk):
    desk.run(batch(item(flagged=False, random=False)), "y", "")
    assert "Group: none, collect was cut short\n" in desk.screen


def test_a_review_holds_no_text_of_the_trace(desk):
    desk.run(batch(item(random=True)), *FAILED, "n")
    expected = make_review(random=True, cause="retrieval", note="my note", case_declined=True)
    assert desk.stored == {"t1": expected}
    for text in ("QUESTION", "ANSWER", "EVIDENCE", "QUOTE", "JUDGE"):
        assert text not in desk.reviews.read_text()


def test_a_failure_needs_a_cause(desk):
    desk.run(batch(item()), "maybe", "", "n", "", "bad luck", "m", "", "n")
    assert desk.stored["t1"].cause == "model"


def test_the_note_prompt_says_that_the_file_is_public(desk):
    desk.run(batch(item()), "y", "a note")
    assert "PUBLIC" in desk.prompts[1]
    assert desk.stored["t1"].note == "a note"


@pytest.mark.parametrize("stop", ["q", KeyboardInterrupt, EOFError])
def test_a_stop_keeps_what_is_stored_and_a_second_run_continues(desk, stop):
    items = batch(*(item(f"t{n}") for n in range(3)))
    assert desk.run(items, "y", "", stop) == 0
    [first] = desk.stored
    assert desk.run(items, "y", "", "y", "") == 0
    assert list(desk.stored)[0] == first
    assert len(desk.stored) == 3
    assert f"QUESTION of {first}" not in desk.screen
    assert desk.run(items) == 0
    assert "nothing left to review" in desk.screen


@pytest.mark.parametrize("stop", ["q", KeyboardInterrupt, EOFError])
@pytest.mark.parametrize("typed", [0, 1, 2, 3, 4])
def test_a_case_that_was_not_finished_can_still_be_added(desk, stop, typed):
    items = batch(item())
    assert desk.run(items, *FAILED, *CHAT_CASE[:typed], stop) == 0
    assert desk.stored["t1"].case_id is None
    assert not desk.chat.exists()
    desk.api = Scores()
    assert desk.run(items, *CHAT_CASE) == 0
    stored = desk.stored["t1"]
    assert (stored.case_id, stored.cause, stored.note) == ("f001", "retrieval", "my note")
    assert desk.run(items) == 0


def test_a_case_whose_review_was_not_updated_is_linked_and_not_written_twice(desk):
    items = batch(item())
    desk.run(items, *FAILED, *CHAT_CASE)
    desk.reviews.write_text(desk.reviews.read_text().splitlines()[0] + "\n")
    assert desk.stored["t1"].case_id is None
    assert desk.run(items) == 0
    assert desk.stored["t1"].case_id == "f001"
    assert len(desk.chat.read_text().splitlines()) == 1


HOSTILE = "a\x1b[2J\x07\x9b31m\u202eb\u2066c\u2028d\x7f\re\ttab\nline \U000e0041"


def test_control_characters_of_a_trace_are_escaped(desk):
    trace = agent_item(
        question=HOSTILE,
        answer=HOSTILE,
        evidence=HOSTILE,
        citations=(Citation(chunk_id=HOSTILE, quote=HOSTILE),),
        documents=(HOSTILE,),
        error=HOSTILE,
        triage=TriageVerdict(reason=HOSTILE, verdict="ok", problem=None),
    ).model_copy(update={"triage_error": HOSTILE})
    trace = trace.model_copy(
        update={"trace": trace.trace.model_copy(update={"tool_calls": (HOSTILE,)})}
    )
    desk.run(batch(trace), "y", "")
    for character in HOSTILE:
        if not (character.isascii() and character.isprintable()) and character not in "\n\t":
            assert character not in desk.screen
    assert "a\\u001b[2J\\u0007\\u009b31m\\u202eb" in desk.screen
    assert "e\ttab\n" in desk.screen


# Eval cases


def test_a_chat_case_is_shown_and_written_after_a_yes(desk):
    before = []
    desk.on_input = lambda prompt: before.append(desk.chat.exists())
    desk.run(batch(item()), "n", "p", "my note", "y", "a", f"2, {DOCUMENT}, 2", "The answer.", "y")
    assert not any(before)
    line = desk.chat.read_text()
    assert line.endswith("}\n")
    assert line.strip() in desk.screen
    assert "PUBLIC" in desk.prompts[-1]
    [case] = load_feedback_cases(desk.chat)
    assert case.model_dump(exclude_defaults=True) == {
        "id": "f001",
        "question": "QUESTION of t1",
        "type": "ambiguous",
        "expected_documents": (OTHER_DOCUMENT, DOCUMENT),
        "reference_answer": "The answer.",
        "notes": "my note",
        "source_trace_id": "t1",
        "added_on": TODAY,
    }
    assert desk.stored["t1"].case_id == "f001"
    assert not desk.agent.exists()


def test_an_unanswerable_case_asks_for_no_document_or_answer(desk):
    desk.run(batch(item()), *FAILED, "y", "unanswerable", "y")
    [case] = load_feedback_cases(desk.chat)
    assert (case.expected_documents, case.reference_answer) == ((), "")


@pytest.mark.parametrize(
    "refused",
    [
        "runbooks/missing.md",
        "../outside.md",
        "runbooks/../runbooks/orders-503.md",
        "./runbooks/orders-503.md",
        "runbooks",
        "0",
        "3",
        "",
        ",",
    ],
)
def test_an_unknown_document_is_refused_with_a_reason_and_asked_again(desk, refused):
    desk.run(batch(item()), *FAILED, "y", "easy", refused, "1", "Text.", "y")
    assert "not a document of the corpus" in desk.screen or "at least one" in desk.screen
    [case] = load_feedback_cases(desk.chat)
    assert case.expected_documents == (DOCUMENT,)


def test_an_absolute_path_is_refused(desk):
    path = str(desk.corpus / DOCUMENT)
    desk.run(batch(item()), *FAILED, "y", "easy", path, "1", "Text.", "y")
    assert "not a document of the corpus" in desk.screen


def test_a_retrieved_document_that_left_the_corpus_is_refused(desk):
    trace = item(documents=("runbooks/gone.md", DOCUMENT))
    desk.run(batch(trace), *FAILED, "y", "easy", "1", "2", "Text.", "y")
    assert load_feedback_cases(desk.chat)[0].expected_documents == (DOCUMENT,)


def test_a_reference_answer_is_required_and_never_suggested(desk):
    desk.run(batch(item()), *FAILED, "y", "easy", "1", "", "  ", "Mine.", "y")
    prompts = [p for p in desk.prompts if "eference answer" in p]
    assert len(prompts) == 3
    assert not any("ANSWER TEXT" in p for p in prompts)
    assert load_feedback_cases(desk.chat)[0].reference_answer == "Mine."


def test_a_no_writes_no_case_and_only_yes_or_no_is_an_answer(desk):
    desk.run(batch(item()), *FAILED, *CHAT_CASE[:-1], "", "ok", "n")
    assert not desk.chat.exists()
    assert (desk.stored["t1"].case_id, desk.stored["t1"].not_repeatable) == (None, False)


def test_an_agent_case_asks_for_fault_diagnosis_tools_and_evidence(desk):
    desk.run(batch(agent_item()), *FAILED, *AGENT_CASE)
    assert "slow_handler" in desk.screen
    # The known cause would be a suggested diagnosis.
    assert "added latency inside" not in desk.screen
    [case] = load_agent_feedback_cases(desk.agent)
    assert case.model_dump(exclude_defaults=True) == {
        "id": "f001",
        "fault": "payment_errors",
        "question": "QUESTION of t1",
        "expect_tools": ("query_metrics", "search_logs"),
        "expect_diagnosis": "payments fails",
        "expect_evidence": ("payments", "5xx"),
        "source_trace_id": "t1",
        "added_on": TODAY,
    }
    assert desk.agent.read_text().strip() in desk.screen
    assert desk.stored["t1"].case_id == "f001"
    assert not desk.chat.exists()


def test_agent_answers_that_make_no_case_are_asked_again(desk):
    answers = ["y", "9", "2", "", "cause", "delete_all", "", "query_metrics", "", "a, b", "", "y"]
    desk.run(batch(agent_item()), *FAILED, *answers)
    [case] = load_agent_feedback_cases(desk.agent)
    assert (case.expect_tools, case.expect_evidence) == (("query_metrics",), ("a, b",))
    assert "not a tool" in desk.screen


def test_no_or_an_unknown_fault_is_not_repeatable_and_makes_no_case(desk):
    items = batch(agent_item())
    desk.run(items, *FAILED, "y", "0")
    assert (desk.stored["t1"].case_id, desk.stored["t1"].not_repeatable) == (None, True)
    assert not desk.agent.exists()
    assert desk.run(items) == 0
    assert "nothing left to review" in desk.screen


def test_a_question_that_names_the_fault_asks_for_the_fault_again_at_once(desk):
    trace = agent_item(question="is payment errors on?")
    desk.run(batch(trace), *FAILED, "y", "2", "1", *AGENT_CASE[2:])
    assert desk.screen.count("cannot be used with this fault") == 1
    assert [p for p in desk.prompts if "Fault" in p] == ["Fault number: "] * 2
    assert load_agent_feedback_cases(desk.agent)[0].fault == "slow_handler"


def test_a_question_that_names_the_fault_can_still_be_not_repeatable(desk):
    desk.run(batch(agent_item(question="is payment_errors on?")), *FAILED, "y", "2", "0")
    assert desk.stored["t1"].not_repeatable
    assert not desk.agent.exists()


@pytest.mark.parametrize(
    ("citations", "shown"), [((), "(none)"), (None, "(not recorded in this trace)")]
)
def test_citations_that_were_not_recorded_are_not_shown_as_none(desk, tmp_path, citations, shown):
    save(batch(item(citations=citations)), tmp_path / "output")
    desk.run(newest_batch(tmp_path / "output"), "y", "")
    assert f"Citations:\n  {shown}\n" in desk.screen


def test_no_retrieved_documents_are_shown_as_none(desk):
    desk.run(batch(item(documents=())), *FAILED, "y", "easy", DOCUMENT, "Text.", "y")
    assert "Retrieved documents:\n  (none)\n" in desk.screen


def test_an_unknown_document_lists_at_most_ten_corpus_paths_that_contain_it(desk):
    for n in range(12):
        (desk.corpus / f"services/pay-{n:02d}.md").write_text("text")
    desk.run(batch(item()), *FAILED, "y", "easy", "PAY-", "503.md", "1", "Text.", "y")
    listed = [line for line in desk.screen.splitlines() if "services/pay-" in line]
    assert len(listed) == 10
    assert f"    {DOCUMENT}\n" in desk.screen


@pytest.mark.parametrize(("typed", "good"), [("yes", True), ("NO", False)])
def test_yes_and_no_can_be_written_out(desk, typed, good):
    desk.run(batch(item()), typed, *(("",) if good else ("m", "", "no")))
    assert desk.stored["t1"].good is good


def test_a_wrong_input_names_the_valid_ones(desk):
    desk.run(batch(item()), "maybe", "n", "luck", "m", "", "n")
    assert "Enter one of: y, n, yes, no" in desk.screen
    assert "Enter one of: r, p, t, m, retrieval, prompt, tool, model" in desk.screen


def test_an_id_of_a_case_that_was_moved_away_is_not_used_again(desk):
    append_review(desk.reviews, make_review("moved", case_id="f007"))
    desk.run(batch(item()), *FAILED, *CHAT_CASE)
    assert desk.stored["t1"].case_id == "f008"


def test_a_declined_case_is_not_asked_again(desk):
    desk.run(batch(item()), *FAILED, "n")
    first, last = desk.reviews.read_text().splitlines()
    assert json.loads(first)["case_declined"] is False
    assert json.loads(last)["case_declined"] is True
    assert desk.run(batch(item())) == 0
    assert "nothing left to review" in desk.screen


def test_a_line_that_was_not_confirmed_can_be_written_again(desk):
    desk.run(batch(item()), *FAILED, *CHAT_CASE[:-1], "n")
    assert "next review" in desk.screen
    desk.run(batch(item()), *CHAT_CASE)
    assert desk.stored["t1"].case_id == "f001"


def test_a_review_from_before_the_field_is_still_read(desk):
    line = json.loads(make_review().model_dump_json())
    del line["case_declined"]
    desk.reviews.write_text(json.dumps(line) + "\n")
    assert desk.stored == {"t1": make_review(case_declined=False)}


def test_the_open_rest_of_an_older_batch_comes_first_in_its_own_order(desk):
    old = at(10, *(item(f"a{n}") for n in range(6)), seed=1)
    new = at(11, *(item(f"b{n}") for n in range(6)), seed=2)
    desk.run(old, *["y", ""] * 6)
    alone = list(desk.stored)
    desk.reviews.unlink()
    desk.run(old, *["y", ""] * 2, "q")
    desk.run([new, old], *["y", ""] * 10)
    assert list(desk.stored)[:6] == alone
    assert {i[0] for i in list(desk.stored)[6:]} == {"b"}


@pytest.mark.parametrize("swapped", [False, True])
def test_a_trace_in_two_batches_is_shown_once_with_both_groups(desk, swapped):
    one = item(flagged=False, random=True, triage=None, triage_error="HTTP 500")
    two = item(flagged=True, random=False, triage=SUSPECT)
    old, new = (two, one) if swapped else (one, two)
    shown = {}
    desk.on_input = lambda prompt: shown.setdefault("first", desk.screen)
    desk.run([at(10, old), at(11, new)], "y", "")
    for hidden in ("flagged", "random", "suspect", "JUDGE", "batch"):
        assert hidden not in shown["first"]
    stored = desk.stored["t1"]
    assert (stored.flagged, stored.random, stored.judge) == (True, True, "suspect")
    assert "HTTP 500" not in desk.screen


def test_the_first_verdict_of_two_is_used(desk):
    desk.run([at(10, item(triage=OK)), at(11, item(triage=SUSPECT))], "y", "")
    assert desk.stored["t1"].judge == "ok"


def test_the_question_is_repeated_just_before_the_answer(desk):
    desk.run(batch(agent_item()), "y", "")
    after_evidence = desk.screen.partition("EVIDENCE TEXT")[2]
    assert "QUESTION of t1" in after_evidence.partition("ANSWER TEXT")[0]


def test_a_trace_without_a_question_cannot_become_a_case(desk):
    assert desk.run(batch(item(question="")), *FAILED) == 0
    assert "no question" in desk.screen


def test_ids_continue_over_both_files(desk):
    desk.run(batch(item()), *FAILED, *CHAT_CASE)
    desk.run(batch(agent_item("t2")), *FAILED, *AGENT_CASE)
    assert load_agent_feedback_cases(desk.agent)[0].id == "f002"
    text = desk.agent.read_text().replace('"f002"', '"f041"')
    # The gap must not be filled, and the last line has no newline.
    desk.agent.write_text(text + text.strip().replace('"f041"', '"other"'))
    before = desk.agent.read_text()
    desk.run(batch(item("t3")), *FAILED, *CHAT_CASE)
    desk.run(batch(agent_item("t4")), *FAILED, *AGENT_CASE)
    assert [c.id for c in load_feedback_cases(desk.chat)] == ["f001", "f042"]
    assert [c.id for c in load_agent_feedback_cases(desk.agent)] == ["f041", "other", "f043"]
    assert desk.agent.read_text().startswith(before)


def test_unusual_characters_make_one_line_that_the_loader_reads_back(desk):
    question = HOSTILE + ' \x85 \u2029 \x0c "quoted" \\ zażółć'
    desk.run(batch(item(question=question)), *FAILED, "y", "easy", "1", "Zażółć \udc80", "y")
    text = desk.chat.read_text(encoding="utf-8")
    assert len(text.splitlines()) == 1
    assert "\\u202e" in text
    assert "zażółć" in text
    assert text.strip() in desk.screen
    [case] = load_feedback_cases(desk.chat)
    assert case.question == question
    assert case.reference_answer == "Zażółć ?"


def test_a_case_file_that_cannot_be_read_stops_before_the_first_question(desk):
    desk.chat.write_text('{"id": "f001"')
    assert desk.run(batch(item())) == 2
    assert "feedback_cases.jsonl line 1" in desk.screen
    assert desk.chat.read_text() == '{"id": "f001"'


# Scores


@pytest.mark.parametrize(
    ("triage", "answers", "expected"),
    [
        (SUSPECT, ("y", ""), {"human_ok": 1.0, "judge_ok": 0.0}),
        (OK, (*FAILED, "n"), {"human_ok": 0.0, "judge_ok": 1.0}),
        (None, ("y", ""), {"human_ok": 1.0}),
    ],
)
def test_scores_go_to_the_root_span_with_the_environment_of_the_trace(
    desk, triage, answers, expected
):
    desk.run(batch(item(triage=triage, environment="prod")), *answers)
    assert {s.name: s.value for s in desk.api.sent} == expected
    for score in desk.api.sent:
        assert (score.trace_id, score.observation_id) == ("t1", "t1-root")
        assert score.environment == "prod"
    ids = [s.id for s in desk.api.sent]
    assert len(set(ids)) == len(ids)


@pytest.mark.parametrize(
    ("api", "text"),
    [
        (None, "not set up"),
        (Scores(LangfuseError("HTTP 500 " + SECRET)), "LangfuseError"),
        (Scores(RuntimeError(SECRET)), "RuntimeError"),
        (Scores(rejected=1), "rejected"),
    ],
    ids=["no variables", "failed", "unexpected", "rejected"],
)
def test_a_score_problem_is_one_warning_and_the_review_goes_on(desk, api, text):
    desk.api = api
    assert desk.run(batch(item(), item("t2")), "y", "", "y", "") == 0
    assert len(desk.stored) == 2
    assert desk.screen.count("warning:") == 1
    assert text in desk.screen
    assert "host.example" not in desk.screen


def test_scores_that_were_lost_are_sent_again_before_the_first_question(desk):
    items = batch(item(environment="prod"), item("t2"))
    desk.api = Scores(LangfuseError("HTTP 500"))
    desk.run(items, "y", "", "q")
    [done] = desk.stored
    desk.api = Scores()
    at_first_question = []
    desk.on_input = lambda prompt: at_first_question.append(list(desk.api.sent))
    desk.run(items, "q")
    sent = at_first_question[0]
    assert {(s.trace_id, s.name, s.value) for s in sent} == {
        (done, "human_ok", 1.0),
        (done, "judge_ok", 0.0),
    }
    assert {s.observation_id for s in sent} == {f"{done}-root"}
    assert {s.environment for s in sent} == {"prod" if done == "t1" else "dev"}


def test_a_score_sent_again_has_the_same_id_and_value(desk):
    desk.run(batch(item()), *FAILED, "n")
    first = list(desk.api.sent)
    desk.api = Scores()
    assert desk.run(batch(item())) == 0
    assert desk.api.sent == first
    assert "nothing left to review" in desk.screen


def test_only_recent_reviews_with_a_local_batch_are_sent_again(desk):
    for name, days in (("t1", 7), ("t2", 8), ("gone", 0)):
        append_review(desk.reviews, make_review(name, reviewed_on=TODAY - timedelta(days=days)))
    desk.run(batch(item("t1"), item("t2")), "q")
    assert {s.trace_id for s in desk.api.sent} == {"t1"}


def test_sending_again_uses_few_requests_and_stops_at_the_first_failure(desk):
    items = [item(f"t{n}") for n in range(60)]
    for i in items:
        append_review(desk.reviews, make_review(i.trace.trace_id, case_id="f001"))
    sizes = []

    class Counted(Scores):
        def send_scores(self, scores, timeout_s=5.0):
            sizes.append(len(scores))
            return super().send_scores(scores, timeout_s)

    desk.api = Counted()
    desk.run(batch(*items))
    assert sizes == [100, 20]
    sizes.clear()
    desk.api = Counted(RuntimeError(SECRET))
    assert desk.run(batch(*items)) == 0
    assert sizes == [100]
    assert desk.screen.count("warning:") == 1
    assert "host.example" not in desk.screen


def test_an_interrupt_while_sending_again_stops_without_an_error(desk):
    append_review(desk.reviews, make_review())
    desk.api = Scores(KeyboardInterrupt())
    assert desk.run(batch(item())) == 0
    assert "stopped" in desk.screen


# The command


@pytest.fixture
def environment(monkeypatch, full_env, tmp_path, desk):
    for name, value in full_env.items():
        monkeypatch.setenv(name, value)
    monkeypatch.setattr(review_module, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(review_module, "REVIEWS", desk.reviews)
    monkeypatch.setattr(review_module, "CHAT_CASES", desk.chat)
    monkeypatch.setattr(review_module, "AGENT_CASES", desk.agent)
    return tmp_path / "output"


def type_answers(monkeypatch, *answers):
    left = iter(answers)
    monkeypatch.setattr("builtins.input", lambda prompt: next(left))


def test_the_command_reviews_every_batch_oldest_first_without_langfuse(
    environment, monkeypatch, capsys, desk
):
    save(at(11, item("new")), environment)
    save(at(10, item("old")), environment)
    type_answers(monkeypatch, "y", "", "y", "")
    assert command.main(["review"]) == 0
    assert list(desk.stored) == ["old", "new"]
    assert capsys.readouterr().out.count("warning:") == 1


def test_no_batch_exits_2(environment, capsys):
    assert command.main(["review"]) == 2
    assert "no batch" in capsys.readouterr().out


@pytest.mark.parametrize("others", [0, 1])
def test_a_batch_that_cannot_be_read_is_skipped_and_only_its_file_is_named(
    environment, monkeypatch, capsys, desk, others
):
    environment.mkdir()
    (environment / "batch-1.json").write_text('{"items": "SECRET TEXT"}')
    for _ in range(others):
        save(batch(item()), environment)
    type_answers(monkeypatch, "y", "")
    assert command.main(["review"]) == (0 if others else 2)
    out = capsys.readouterr().out
    assert len([line for line in out.splitlines() if "batch-1.json" in line]) == 1
    assert "SECRET TEXT" not in out
    assert "no batch yet" not in out
    assert len(desk.stored) == others


def test_a_langfuse_setup_error_does_not_stop_the_review(environment, monkeypatch, capsys):
    def fail(env):
        raise RuntimeError(SECRET)

    monkeypatch.setattr(review_module.LangfuseApi, "from_env", fail)
    save(batch(item()), environment)
    type_answers(monkeypatch, "y", "")
    assert command.main(["review"]) == 0
    out, err = capsys.readouterr()
    assert "host.example" not in out + err


def test_the_case_files_are_those_that_the_feedback_runs_read():
    from evals import agent_cases, cases

    assert review_module.CHAT_CASES == cases.FEEDBACK_DATASET
    assert review_module.AGENT_CASES == agent_cases.FEEDBACK_DATASET


def test_a_case_line_is_plain_json(desk):
    desk.run(batch(item()), *FAILED, *CHAT_CASE)
    assert json.loads(desk.chat.read_text())["added_on"] == "2026-12-29"


def test_a_review_is_dated_in_utc_like_the_weeks_of_the_report(
    environment, monkeypatch, desk, capsys
):
    class Clock(datetime):
        @classmethod
        def now(cls, tz=None):
            assert tz is UTC
            return datetime(2027, 1, 4, 0, 30, tzinfo=UTC)

    monkeypatch.setattr(review_module, "datetime", Clock, raising=False)
    save(batch(item()), environment)
    type_answers(monkeypatch, "y", "")
    assert command.main(["review"]) == 0
    assert desk.stored["t1"].reviewed_on == date(2027, 1, 4)
