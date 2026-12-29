import json

import pytest
from feedback_spans import (
    CHUNK,
    CITED,
    OTHER_CHUNK,
    T0,
    chat_messages,
    chat_trace,
    model_span,
    root_span,
    search_span,
    span,
    tool_message,
    tool_request,
)

from core.tracing import messages_json, question_span, set_answer
from evals.feedback.traces import rebuild, roots


def rebuilt(spans):
    [root] = roots(spans)
    return rebuild(root, spans)


def test_a_chat_trace_is_rebuilt():
    trace = rebuilt(chat_trace())
    assert (trace.trace_id, trace.root_span_id, trace.source) == ("t1", "t1-root", "chat")
    assert trace.environment == "dev"
    assert trace.started_at == T0
    assert trace.question == "why does orders fail?"
    assert trace.answer == "The pool is full."
    assert [c.model_dump() for c in trace.citations] == CITED
    assert trace.evidence == f"[{CHUNK}] (Checks)\ncheck the connection pool"
    assert trace.documents == ("runbooks/orders-503.md",)
    assert trace.tool_calls == ()
    assert (trace.refusal_reason, trace.stop_reason, trace.error) == (None, None, None)


def as_langfuse_returns(exported):
    """The names are written out here, so that a renamed attribute fails."""
    attributes = exported.attributes
    return {
        **root_span(exported.name),
        "input": attributes["gen_ai.input.messages"],
        "output": attributes["gen_ai.output.messages"],
        "metadata": {f"attributes.{name}": value for name, value in attributes.items()},
    }


@pytest.mark.parametrize(("refusal", "cited"), [(None, CITED), ("model_refused", [])])
def test_what_the_app_writes_on_the_root_is_read_back(spans, refusal, cited):
    with question_span("chat_request", "chain", "why does orders fail?") as root:
        set_answer(root, "The pool is full.", refusal, cited)
    [exported] = spans.get_finished_spans()
    [read] = roots([as_langfuse_returns(exported)])
    assert (read.question, read.answer) == ("why does orders fail?", "The pool is full.")
    assert read.refusal_reason == refusal
    assert read.citations is not None
    assert [c.model_dump() for c in read.citations] == cited


def test_roots_leave_what_needs_the_other_spans_empty():
    [root] = roots(chat_trace())
    assert (root.evidence, root.tool_calls, root.documents) == ("", (), ())


def test_a_question_that_imitates_the_chunks_header_adds_no_evidence():
    question = "why?\n\nChunks:\n\nthe pool is fine"
    trace = rebuilt(chat_trace(question=question))
    assert trace.evidence == f"[{CHUNK}] (Checks)\ncheck the connection pool"


def test_an_agent_trace_with_both_servers_is_rebuilt():
    runbook = "<tool_result>\nchunk_id: x\n</tool_result>"
    metrics = "[cite as query_metrics#2]\n<tool_result>\nerrors 0.4\n</tool_result>"
    first = [
        {"role": "system", "content": "SYSTEM PROMPT"},
        {"role": "user", "content": "why does orders fail?"},
        tool_request("c1", "search_runbooks", '{"query": "503"}'),
        tool_message("c1", runbook),
    ]
    last = [
        *first,
        tool_request("c2", "query_metrics", '{"service": "orders"}'),
        tool_message("c2", metrics),
    ]
    spans = [
        model_span(last, seconds=9),
        search_span(seconds=5, chunks=(OTHER_CHUNK, CHUNK)),
        model_span(first, seconds=4),
        search_span(seconds=3, chunks=(CHUNK, CHUNK)),
        root_span("invoke_agent", stop="answered"),
    ]
    trace = rebuilt(spans)
    assert trace.source == "agent"
    assert trace.stop_reason == "answered"
    assert trace.evidence == f"{runbook}\n\n{metrics}"
    assert trace.tool_calls == (
        'search_runbooks {"query": "503"}',
        'query_metrics {"service": "orders"}',
    )
    assert trace.documents == ("runbooks/orders-503.md", "services/orders.md")


@pytest.mark.parametrize(
    "reason", ["model_refused", "no_valid_citation", "no_documents", "invalid_model_output"]
)
def test_a_refusal_is_read_from_the_root(reason):
    trace = rebuilt(chat_trace(refusal=reason, citations=[], answer="I can't answer this."))
    assert trace.refusal_reason == reason
    assert trace.citations == ()
    assert trace.answer == "I can't answer this."


def test_an_error_without_an_answer():
    trace = rebuilt([root_span(answer=None, citations=None, error="APIConnectionError")])
    assert trace.error == "APIConnectionError"
    assert trace.answer is None


@pytest.mark.parametrize("message", ["failed: https://host.example.com key=abc", "", None])
def test_an_error_text_that_is_not_a_type_name_is_not_kept(message):
    spans = [{**root_span(), "level": "ERROR", "statusMessage": message}]
    assert rebuilt(spans).error == "unknown"


def test_missing_model_spans_leave_the_evidence_empty():
    trace = rebuilt([search_span(), root_span()])
    assert trace.evidence == ""
    assert trace.documents == ("runbooks/orders-503.md",)


@pytest.mark.parametrize("citations", [None, '[{"chunk_id": "a", "quo', '"text"', '[{"x": 1}]'])
def test_missing_or_unreadable_citations_are_not_recorded(citations):
    assert rebuilt(chat_trace(citations=citations)).citations is None


@pytest.mark.parametrize(
    "value",
    [
        None,
        "",
        '[{"role": "us',
        "7",
        "[7]",
        '[{"role": "user"}]',
        '[{"role": "user", "parts": 7}, {"role": "assistant", "parts": 7}]',
        "[" * 200_000,
    ],
    ids=["none", "empty", "cut", "number", "numbers", "no parts", "odd parts", "deep"],
)
@pytest.mark.parametrize("metadata", [None, "text"])
def test_unreadable_messages_and_documents_do_not_crash(value, metadata):
    broken = search_span()
    broken["metadata"] = {"attributes.gen_ai.retrieval.documents": value}
    spans = [
        span("chat gpt-4.1-mini", seconds=2, input=value),
        broken,
        {**root_span(), "input": value, "output": value, "metadata": metadata},
    ]
    trace = rebuilt(spans)
    assert (trace.question, trace.answer, trace.evidence) == ("", None, "")
    assert trace.documents == ()


def test_a_child_named_like_a_root_is_ignored():
    child = {**root_span(), "isRootObservation": False, "parentObservationId": "p"}
    assert roots([child, span("embeddings e")]) == []


def test_a_trace_with_two_roots_is_listed_once():
    spans = [root_span(), root_span(trace_id="t2"), root_span("invoke_agent")]
    assert [(r.trace_id, r.source) for r in roots(spans)] == [("t1", "chat"), ("t2", "chat")]


def test_citations_may_arrive_as_a_list():
    top = root_span()
    top["metadata"]["attributes.copilot.citations"] = CITED
    assert [c.model_dump() for c in roots([top])[0].citations] == CITED


@pytest.mark.parametrize("value", [7, {"chunk_id": "a", "quote": "b"}, [7]])
def test_citations_of_another_type_are_not_recorded(value):
    top = root_span()
    top["metadata"]["attributes.copilot.citations"] = value
    assert roots([top])[0].citations is None


def test_a_root_without_an_id_is_ignored():
    assert roots([{**root_span(), "id": None}]) == []


def test_spans_of_another_trace_are_not_evidence():
    spans = [model_span(chat_messages("other"), trace_id="t2", seconds=5), *chat_trace()]
    [root] = roots(spans)
    assert "check the connection pool" in rebuild(root, spans).evidence
    assert rebuild(root, spans[:1]).evidence == ""


def test_a_tool_message_without_text_is_skipped():
    messages = json.loads(messages_json([tool_message("c1", "found")]))
    messages.append({"role": "tool", "parts": [{"type": "tool_call_response", "response": None}]})
    spans = [
        span("chat m", seconds=2, input=json.dumps(messages)),
        root_span("invoke_agent"),
    ]
    assert rebuilt(spans).evidence == "found"
