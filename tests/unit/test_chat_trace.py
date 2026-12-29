import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
from azure.core.exceptions import ServiceRequestError
from fastapi.testclient import TestClient

import api.app as api_app
from adapters.azure.llm_client import LlmClient
from adapters.azure.vector_index import AzureVectorIndex
from api.app import app, get_cache, get_index, get_llm, get_prompt, get_settings
from core import tracing
from core.settings import GuardrailSettings, SearchSettings, load_settings
from fakes import FakeShield
from rag.models import Citation, ModelAnswer

CID = "r.md#0#aaaaaaaaaaaa"
CHUNK = "Restart the pod."
PROMPT = "system prompt"
GOOD = ModelAnswer(
    answerable=True, answer="Restart.", citations=[Citation(chunk_id=CID, quote=CHUNK)]
)
UNCITED = ModelAnswer(
    answerable=True, answer="Restart.", citations=[Citation(chunk_id=CID, quote="never said")]
)
REFUSED = ModelAnswer(answerable=False, answer="No idea.", citations=[])


class _Sdk:
    """Stands in for the openai client. A None reply is a parsed answer that came back empty."""

    def __init__(self, replies: list[ModelAnswer | None]) -> None:
        self.replies = list(replies)
        self.chat = SimpleNamespace(completions=SimpleNamespace(parse=self._parse))
        self.embeddings = SimpleNamespace(create=self._embed)

    def _parse(self, *, messages, **_):
        # The question tells the two concurrent requests apart by their token counts.
        tokens = 200 if "slow B" in messages[-1]["content"] else 100
        message = SimpleNamespace(
            content="", parsed=self.replies.pop(0), tool_calls=None, refusal=None
        )
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(
                prompt_tokens=tokens,
                completion_tokens=5,
                total_tokens=tokens + 5,
                prompt_tokens_details=None,
            ),
            model="gpt",
        )

    def _embed(self, *, input, model):
        data = [SimpleNamespace(index=i, embedding=[0.0] * 3) for i in range(len(input))]
        return SimpleNamespace(data=data, model="emb", usage=SimpleNamespace(prompt_tokens=3))


class _SearchClient:
    def __init__(self, rows: list[dict], barrier: threading.Barrier | None = None) -> None:
        self.rows, self.barrier = rows, barrier

    def search(self, **_):
        if self.barrier:
            self.barrier.wait(timeout=10)
        # Lazy like the Azure pager: nothing is read until the caller iterates.
        for row in self.rows:
            with tracing.span("read page", "span"):
                yield row


def _row(score: float = 0.9) -> dict:
    return {
        "chunk_id": CID,
        "document_id": "r.md",
        "heading_path": "Orders",
        "content": CHUNK,
        "context": "",
        "@search.score": score,
        "@search.reranker_score": score,
    }


def _index(rows: list[dict], barrier=None) -> AzureVectorIndex:
    settings = SearchSettings(
        endpoint="https://search.example.com",
        api_key="k",
        index_name="runbooks",
        mode="hybrid",
        top_k=5,
        vector_candidates=50,
    )
    index = AzureVectorIndex(settings, 3)
    index._search_client = _SearchClient(rows, barrier)
    return index


def _llm(replies: list[ModelAnswer | None]) -> LlmClient:
    return LlmClient(_Sdk(replies), "chat-dep", "emb-dep", 3, max_calls=5)


@pytest.fixture
def chat(spans, full_env):
    def post(llm, index, question="why is orders slow?", **kwargs):
        app.dependency_overrides = {
            get_settings: lambda: load_settings(env=full_env),
            get_llm: lambda: llm,
            get_index: lambda: index,
            get_cache: lambda: None,
            get_prompt: lambda: PROMPT,
        }
        try:
            return TestClient(app, **kwargs).post("/chat", json={"question": question})
        finally:
            app.dependency_overrides = {}

    return post


def _by_name(spans) -> dict:
    return {s.name: s for s in spans.get_finished_spans()}


def _tree(spans) -> list[tuple[str, str | None]]:
    finished = spans.get_finished_spans()
    names = {s.context.span_id: s.name for s in finished}
    ordered = sorted(finished, key=lambda s: s.start_time)
    return [(s.name, names.get(s.parent.span_id) if s.parent else None) for s in ordered]


def test_answer_makes_the_designed_span_tree(chat, spans):
    r = chat(_llm([GOOD]), _index([_row()]))
    assert r.status_code == 200
    assert _tree(spans) == [
        ("chat_request", None),
        ("embeddings emb-dep", "chat_request"),
        ("search runbooks", "chat_request"),
        ("read page", "search runbooks"),
        ("chat chat-dep", "chat_request"),
        ("check_citations", "chat_request"),
    ]


def test_root_holds_question_and_final_answer(chat, spans):
    chat(_llm([GOOD]), _index([_row()]))
    root = _by_name(spans)["chat_request"].attributes
    assert root["langfuse.observation.type"] == "chain"
    assert "why is orders slow?" in root["gen_ai.input.messages"]
    assert "Restart." in root["gen_ai.output.messages"]


def test_refusal_is_the_output_of_the_root(chat, spans):
    chat(_llm([UNCITED]), _index([_row()]))
    root = _by_name(spans)["chat_request"].attributes
    assert "no valid citation" in root["gen_ai.output.messages"]


def test_search_span_has_query_documents_and_top_score(chat, spans, full_env):
    chat(_llm([GOOD]), _index([_row(0.9), _row(0.4)]))
    s = _by_name(spans)["search runbooks"].attributes
    assert s["langfuse.observation.type"] == "retriever"
    assert s["gen_ai.operation.name"] == "retrieval"
    assert s["gen_ai.retrieval.query.text"] == "why is orders slow?"
    assert json.loads(s["gen_ai.retrieval.documents"]) == [
        {"id": CID, "score": 0.9},
        {"id": CID, "score": 0.4},
    ]
    assert s["copilot.top_score"] == 0.9
    assert s["copilot.search.mode"] == "hybrid"
    chat_search = load_settings(env=full_env).chat_search
    assert s["copilot.search.top_k"] == chat_search.top_k
    assert s["copilot.search.rerank"] == chat_search.rerank


def test_search_span_without_hits_has_no_top_score(spans):
    assert _index([]).search("q", [0.0] * 3, 5, "vector") == []
    s = _by_name(spans)["search runbooks"].attributes
    assert "copilot.top_score" not in s
    assert json.loads(s["gen_ai.retrieval.documents"]) == []


def test_search_span_works_without_a_parent(spans):
    _index([_row()]).search("q", [0.0] * 3, 5, "hybrid")
    s = _by_name(spans)["search runbooks"]
    assert s.parent is None


def test_failed_search_marks_the_span_with_the_exception_type(spans):
    index = _index([])

    def boom(**_):
        raise TimeoutError("secret detail")

    index._search_client.search = boom
    with pytest.raises(TimeoutError):
        index.search("q", [0.0] * 3, 5, "hybrid")
    s = _by_name(spans)["search runbooks"]
    assert s.attributes["error.type"] == "TimeoutError"
    assert "secret detail" not in str(s.attributes) and s.status.description == "TimeoutError"


def test_citation_span_counts_offered_and_valid(chat, spans):
    chat(_llm([GOOD]), _index([_row()]))
    a = _by_name(spans)["check_citations"].attributes
    assert a["langfuse.observation.type"] == "guardrail"
    assert a["copilot.citations.offered"] == 1
    assert a["copilot.citations.valid"] == 1
    assert "copilot.refusal_reason" not in a


def test_citation_span_names_the_refusal_reason(chat, spans):
    chat(_llm([UNCITED]), _index([_row()]))
    a = _by_name(spans)["check_citations"].attributes
    assert a["copilot.citations.offered"] == 1
    assert a["copilot.citations.valid"] == 0
    assert a["copilot.refusal_reason"] == "no_valid_citation"


def test_model_refusal_is_checked_too(chat, spans):
    chat(_llm([REFUSED]), _index([_row()]))
    a = _by_name(spans)["check_citations"].attributes
    assert a["copilot.refusal_reason"] == "model_refused"
    assert a["copilot.citations.offered"] == 0


def test_retry_makes_two_generation_spans_and_the_first_has_an_error(chat, spans):
    r = chat(_llm([None, GOOD]), _index([_row()]))
    assert r.json()["answerable"] is True
    gens = sorted(
        (s for s in spans.get_finished_spans() if s.name == "chat chat-dep"),
        key=lambda s: s.start_time,
    )
    assert len(gens) == 2
    assert gens[0].attributes["error.type"] == "ModelOutputError"
    assert "error.type" not in gens[1].attributes
    assert sum(s.name == "check_citations" for s in spans.get_finished_spans()) == 1


def test_two_failed_parses_make_no_citation_span(chat, spans):
    r = chat(_llm([None, None]), _index([_row()]))
    assert r.json()["refusal_reason"] == "invalid_model_output"
    assert "check_citations" not in _by_name(spans)


def test_no_documents_makes_no_model_call_and_no_citation_span(chat, spans):
    r = chat(_llm([]), _index([]))
    assert r.json()["refusal_reason"] == "no_documents"
    assert "check_citations" not in _by_name(spans)
    assert "chat chat-dep" not in _by_name(spans)
    assert "no documents" in _by_name(spans)["chat_request"].attributes["gen_ai.output.messages"]


def test_prompt_chars_add_up_to_the_messages_sent(chat, spans):
    class Recording(LlmClient):
        def chat_structured(self, messages, response_model, prompt_chars=None, deployment=None):
            self.seen = (messages, prompt_chars)
            return super().chat_structured(messages, response_model, prompt_chars)

    llm = Recording(_Sdk([GOOD]), "chat-dep", "emb-dep", 3, max_calls=5)
    chat(llm, _index([{**_row(), "context": "Reviewed 2022"}, _row()]), "why?")
    messages, chars = llm.seen
    question = "Question: why?\n\nChunks:\n\n"
    label = f"[{CID}] (Orders)\n"
    chunks = f"{label}Reviewed 2022\n{CHUNK}\n\n{label}{CHUNK}"
    assert messages[1]["content"] == question + chunks
    assert chars == {"system": len(PROMPT), "runbook": len(chunks), "question": len(question)}
    assert sum(chars.values()) == sum(len(m["content"]) for m in messages)


def test_upstream_failure_is_503_and_the_root_has_an_error(chat, spans):
    index = _index([])

    def unreachable(**_):
        raise ServiceRequestError("name resolution failed: secret detail")

    index._search_client.search = unreachable
    r = chat(_llm([GOOD]), index)
    assert r.status_code == 503
    assert r.json()["detail"] == "An upstream service failed. Try again later."
    root = _by_name(spans)["chat_request"]
    assert root.attributes["error.type"] == "ServiceRequestError"
    assert "secret detail" not in str(root.attributes)


def test_two_requests_at_once_stay_separate(spans, full_env):
    barrier = threading.Barrier(2)
    index = _index([_row()], barrier)
    app.dependency_overrides = {
        get_settings: lambda: load_settings(env=full_env),
        get_llm: lambda: _llm([GOOD]),
        get_index: lambda: index,
        get_cache: lambda: None,
        get_prompt: lambda: PROMPT,
    }
    try:
        client = TestClient(app)
        with ThreadPoolExecutor(2) as pool:
            futures = [
                pool.submit(client.post, "/chat", json={"question": q})
                for q in ("slow A", "slow B")
            ]
            replies = [f.result(timeout=30) for f in futures]
    finally:
        app.dependency_overrides = {}
    assert [r.status_code for r in replies] == [200, 200]
    roots = {
        ("slow A" if "slow A" in s.attributes["gen_ai.input.messages"] else "slow B"): s
        for s in spans.get_finished_spans()
        if s.name == "chat_request"
    }
    assert set(roots) == {"slow A", "slow B"}
    a, b = roots["slow A"], roots["slow B"]
    assert a.context.trace_id != b.context.trace_id
    assert a.attributes["session.id"] != b.attributes["session.id"]
    for root, tokens in ((a, 100), (b, 200)):
        total = sum(
            v for k, v in root.attributes.items() if k.startswith("copilot.prompt_tokens_est.")
        )
        assert total == tokens
        members = [
            s for s in spans.get_finished_spans() if s.context.trace_id == root.context.trace_id
        ]
        assert {s.attributes["session.id"] for s in members} == {root.attributes["session.id"]}


def test_chat_behaves_the_same_with_tracing_off(fresh_tracing, full_env):
    app.dependency_overrides = {
        get_settings: lambda: load_settings(env=full_env),
        get_llm: lambda: _llm([GOOD]),
        get_index: lambda: _index([_row()]),
        get_cache: lambda: None,
        get_prompt: lambda: PROMPT,
    }
    try:
        r = TestClient(app).post("/chat", json={"question": "q"})
    finally:
        app.dependency_overrides = {}
    assert r.status_code == 200 and r.json()["answerable"] is True


def test_lifespan_configures_tracing_and_flushes(monkeypatch):
    calls: list[tuple] = []
    monkeypatch.setattr(api_app, "configure_tracing", lambda *a, **k: calls.append(("on", a[0])))
    monkeypatch.setattr(api_app, "flush_tracing", lambda t: calls.append(("flush", t)))
    with TestClient(app) as client:
        assert calls == [("on", "runbook-copilot-api")]
        assert client.get("/health").json() == {"status": "ok"}
    assert calls[-1] == ("flush", 5.0)


def test_lifespan_needs_no_environment(monkeypatch, fresh_tracing):
    monkeypatch.delenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT", raising=False)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200


def test_one_chat_request_exports_one_trace(chat, spans):
    chat(_llm([GOOD]), _index([_row()]))
    assert len({s.context.trace_id for s in spans.get_finished_spans()}) == 1


def test_health_exports_no_spans(spans):
    assert TestClient(app).get("/health").status_code == 200
    assert spans.get_finished_spans() == ()


def test_answered_root_has_the_checked_citations_and_no_refusal_reason(chat, spans):
    chat(_llm([GOOD]), _index([_row()]))
    root = _by_name(spans)["chat_request"].attributes
    assert json.loads(root["copilot.citations"]) == [{"chunk_id": CID, "quote": CHUNK}]
    assert "copilot.refusal_reason" not in root


@pytest.mark.parametrize(
    ("replies", "rows", "reason"),
    [
        ([REFUSED], [_row()], "model_refused"),
        ([UNCITED], [_row()], "no_valid_citation"),
        ([], [], "no_documents"),
        ([None, None], [_row()], "invalid_model_output"),
    ],
)
def test_refused_root_has_the_reason_and_no_citations(chat, spans, replies, rows, reason):
    chat(_llm(replies), _index(rows))
    root = _by_name(spans)["chat_request"].attributes
    assert root["copilot.refusal_reason"] == reason
    assert root["copilot.citations"] == "[]"


def test_rejected_citation_is_not_on_the_root(chat, spans):
    mixed = ModelAnswer(
        answerable=True,
        answer="Restart.",
        citations=[Citation(chunk_id=CID, quote=CHUNK), Citation(chunk_id=CID, quote="never said")],
    )
    chat(_llm([mixed]), _index([_row()]))
    root = _by_name(spans)["chat_request"].attributes
    assert json.loads(root["copilot.citations"]) == [{"chunk_id": CID, "quote": CHUNK}]


def test_the_content_check_is_a_span_between_search_and_model(chat, spans, full_env, monkeypatch):
    settings = load_settings(env=full_env)
    on = GuardrailSettings(question=True, runbooks=True, rules=True)
    guarded = settings.model_copy(update={"guardrails": on})
    monkeypatch.setattr(f"{__name__}.load_settings", lambda env: guarded)
    monkeypatch.setattr("rag.guardrails.build_shield", lambda settings, env: FakeShield())
    leaky = {**_row(), "content": f"{CHUNK} password=hunter2hunter2"}
    said = GOOD.model_copy(update={"answer": "Restart db.shop.internal."})
    r = chat(_llm([said]), _index([leaky]))
    assert r.json()["answer"] == "Restart [removed host]."
    assert _tree(spans) == [
        ("chat_request", None),
        ("embeddings emb-dep", "chat_request"),
        ("search runbooks", "chat_request"),
        ("read page", "search runbooks"),
        ("check_content", "chat_request"),
        ("chat chat-dep", "chat_request"),
        ("check_citations", "chat_request"),
    ]
    named = _by_name(spans)
    check = named["check_content"].attributes
    assert check["langfuse.observation.type"] == "guardrail"
    assert (check["copilot.guard.questions"], check["copilot.guard.documents"]) == (1, 1)
    assert CHUNK not in str(dict(check)) and "slow" not in str(dict(check))
    assert "db.shop.internal" not in str(dict(named["chat_request"].attributes))
    assert "hunter2" not in "".join(str(dict(s.attributes)) for s in spans.get_finished_spans())
