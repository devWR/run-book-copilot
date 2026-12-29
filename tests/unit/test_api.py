import httpx2
import openai
import pytest
from azure.core.exceptions import ResourceNotFoundError, ServiceRequestError
from fastapi.testclient import TestClient

from adapters.azure.llm_client import ModelOutputError, PromptRejected
from api.app import _cache, app, get_cache, get_index, get_llm, get_prompt, get_settings
from core.models import Chunk, IndexedChunk
from core.settings import GuardrailSettings, SettingsError, load_settings
from fakes import FakeIndex, FakeLlm, FakeShield
from rag.cache import AnswerCache
from rag.models import Citation, ModelAnswer

CID = "r.md#0#aaaaaaaaaaaa"
GOOD = ModelAnswer(
    answerable=True, answer="Restart.", citations=[Citation(chunk_id=CID, quote="Restart the pod.")]
)


@pytest.fixture
def fake_llm() -> FakeLlm:
    return FakeLlm(max_calls=3, chat=[GOOD])


def _client(llm: FakeLlm, full_env) -> TestClient:
    idx = FakeIndex()
    idx.upsert([IndexedChunk(Chunk(CID, "r.md", 0, "Orders", "Restart the pod."), [0.0])])
    app.dependency_overrides = {
        get_settings: lambda: load_settings(env=full_env),
        get_llm: lambda: llm,
        get_index: lambda: idx,
        get_cache: lambda: None,
        get_prompt: lambda: "system prompt",
    }
    return TestClient(app)


@pytest.fixture
def client_with_fakes(fake_llm, full_env):
    yield _client(fake_llm, full_env)
    app.dependency_overrides = {}


@pytest.fixture
def client_with_limit_1(full_env):
    yield _client(FakeLlm(max_calls=1, chat=[GOOD]), full_env)
    app.dependency_overrides = {}


def test_chat_returns_answer(client_with_fakes):
    r = client_with_fakes.post("/chat", json={"question": "why is orders slow?"})
    assert r.status_code == 200
    body = r.json()
    assert set(body) == {
        "answerable",
        "answer",
        "citations",
        "refusal_reason",
        "retrieved_chunk_ids",
        "top_score",
    }
    assert body["answerable"] is True and body["citations"] == [
        {"chunk_id": CID, "quote": "Restart the pod."}
    ]
    assert body["retrieved_chunk_ids"] == [CID]


@pytest.mark.parametrize("q", ["", "   ", "x" * 2001])
def test_bad_question_422_and_no_model_call(client_with_fakes, fake_llm, q):
    assert client_with_fakes.post("/chat", json={"question": q}).status_code == 422
    assert fake_llm.calls == 0


def test_call_limit_maps_to_503(client_with_limit_1):
    r = client_with_limit_1.post("/chat", json={"question": "q"})
    assert r.status_code == 503
    assert r.json()["detail"] == "LLM call limit reached for this request"


def test_health_needs_no_env(monkeypatch):
    for v in (
        "AZURE_OPENAI_ENDPOINT",
        "AZURE_OPENAI_API_KEY",
        "AZURE_SEARCH_ENDPOINT",
        "AZURE_SEARCH_API_KEY",
    ):
        monkeypatch.delenv(v, raising=False)
    assert TestClient(app).get("/health").json() == {"status": "ok"}


class _MissingIndex(FakeIndex):
    def search(self, *args, **kwargs):
        raise ResourceNotFoundError("index 'runbooks' not found")


class _FailingLlm(FakeLlm):
    def embed(self, texts):
        self._count()
        raise openai.APIConnectionError(request=httpx2.Request("POST", "https://oai.example.com"))


def _client_with(llm, index, full_env) -> TestClient:
    app.dependency_overrides = {
        get_settings: lambda: load_settings(env=full_env),
        get_llm: lambda: llm,
        get_index: lambda: index,
        get_cache: lambda: None,
        get_prompt: lambda: "system prompt",
    }
    return TestClient(app)


def test_missing_index_maps_to_503_with_hint(full_env):
    try:
        r = _client_with(FakeLlm(3), _MissingIndex(), full_env).post(
            "/chat", json={"question": "q"}
        )
    finally:
        app.dependency_overrides = {}
    assert r.status_code == 503
    assert r.json()["detail"] == "Search index not found. Run ingestion first."


def test_upstream_failure_maps_to_503(full_env):
    try:
        r = _client_with(_FailingLlm(3), FakeIndex(), full_env).post(
            "/chat", json={"question": "q"}
        )
    finally:
        app.dependency_overrides = {}
    assert r.status_code == 503
    assert r.json()["detail"] == "An upstream service failed. Try again later."


def test_upstream_failure_logs_only_the_type(full_env, caplog):
    try:
        _client_with(FakeLlm(3), _UnreachableIndex(), full_env).post(
            "/chat", json={"question": "q"}
        )
    finally:
        app.dependency_overrides = {}
    assert "ServiceRequestError" in caplog.text
    assert "name resolution failed" not in caplog.text


class _UnreachableIndex(FakeIndex):
    def search(self, *args, **kwargs):
        raise ServiceRequestError("name resolution failed")


class _BadEmbeddingLlm(FakeLlm):
    def embed(self, texts):
        self._count()
        raise ModelOutputError("embedding has 3 dimensions, expected 1536")


@pytest.mark.parametrize(
    ("llm", "index"),
    [(FakeLlm(3), _UnreachableIndex()), (_BadEmbeddingLlm(3), FakeIndex())],
    ids=["search-unreachable", "bad-embedding"],
)
def test_other_upstream_failures_map_to_503(full_env, llm, index):
    try:
        r = _client_with(llm, index, full_env).post("/chat", json={"question": "q"})
    finally:
        app.dependency_overrides = {}
    assert r.status_code == 503
    assert r.json()["detail"] == "An upstream service failed. Try again later."


def test_the_cache_is_off_unless_the_config_turns_it_on(full_env, monkeypatch):
    on = load_settings(env=full_env)
    monkeypatch.setattr("api.app.get_settings", lambda: on)
    settings = on.model_copy(
        update={"answer_cache": on.answer_cache.model_copy(update={"enabled": False})}
    )
    _cache.cache_clear()
    assert get_cache(settings) is None
    # One cache for the whole process, or nothing would ever be found.
    assert get_cache(on) is not None and get_cache(on) is get_cache(on)
    _cache.cache_clear()


def test_a_cached_answer_looks_the_same_to_the_caller(full_env):
    client = _client(FakeLlm(max_calls=2, chat=[GOOD]), full_env)
    cache = AnswerCache(max_entries=5, ttl_s=60, threshold=None, names=())
    app.dependency_overrides[get_cache] = lambda: cache
    try:
        first = client.post("/chat", json={"question": "why?"})
        second = client.post("/chat", json={"question": "why?"})
    finally:
        app.dependency_overrides = {}
    assert first.status_code == second.status_code == 200
    assert first.json() == second.json()


def test_chat_returns_200_for_a_rejected_prompt(full_env):
    llm = FakeLlm(3, chat=[PromptRejected("content_filter")])
    try:
        r = _client(llm, full_env).post("/chat", json={"question": "q"})
    finally:
        app.dependency_overrides = {}
    assert r.status_code == 200
    assert r.json()["refusal_reason"] == "blocked_content"
    assert r.json()["answerable"] is False


class _RejectingEmbedLlm(FakeLlm):
    def embed(self, texts):
        self._count()
        raise PromptRejected("content_filter")


def test_chat_returns_200_for_a_rejected_question(full_env):
    try:
        r = _client(_RejectingEmbedLlm(3), full_env).post("/chat", json={"question": "q"})
    finally:
        app.dependency_overrides = {}
    assert r.status_code == 200
    assert r.json()["refusal_reason"] == "blocked_content"


# --- guards -------------------------------------------------------------------------------


@pytest.fixture
def guarded(full_env, monkeypatch):
    """A client with these switches on. Each request gets the next of `shields`."""
    for name in ("CONTENT_SAFETY_ENDPOINT", "CONTENT_SAFETY_API_KEY"):
        monkeypatch.delenv(name, raising=False)

    def make(llm, *switches, shields=None):
        client = _client(llm, full_env)
        settings = load_settings(env=full_env)
        switched = GuardrailSettings(**dict.fromkeys(switches, True))
        app.dependency_overrides[get_settings] = lambda: settings.model_copy(
            update={"guardrails": switched}
        )
        if shields is not None:
            left = list(shields)
            monkeypatch.setattr("rag.guardrails.build_shield", lambda s, env: left.pop(0))
        return client

    yield make
    app.dependency_overrides = {}


def test_each_request_has_its_own_shield_and_closes_it(guarded):
    shields = [FakeShield(), FakeShield()]
    client = guarded(FakeLlm(4, chat=[GOOD, GOOD]), "question", shields=shields)
    for question in ("one", "two"):
        assert client.post("/chat", json={"question": question}).json()["answerable"] is True
    assert [s.seen for s in shields] == [[("one", [])], [("two", [])]]
    assert all(s.closed for s in shields)


def test_the_shield_is_closed_after_an_error(guarded):
    shield = FakeShield()
    client = guarded(_FailingLlm(3), "question", shields=[shield])
    assert client.post("/chat", json={"question": "q"}).status_code == 503
    assert shield.closed


def test_a_blocked_question_is_a_200_and_no_guard_field_is_shown(guarded):
    client = guarded(FakeLlm(3), "question", shields=[FakeShield()])
    r = client.post("/chat", json={"question": "ATTACK"})
    assert r.status_code == 200 and r.json()["refusal_reason"] == "blocked_question"
    assert set(r.json()) == {
        "answerable",
        "answer",
        "citations",
        "refusal_reason",
        "retrieved_chunk_ids",
        "top_score",
    }


def test_a_missing_shield_variable_is_named_only_when_a_shield_switch_is_on(guarded):
    llm = FakeLlm(2, chat=[GOOD])
    with pytest.raises(SettingsError, match="CONTENT_SAFETY_ENDPOINT"):
        guarded(llm, "runbooks").post("/chat", json={"question": "q"})
    assert llm.calls == 0
    assert guarded(llm, "rules").post("/chat", json={"question": "q"}).status_code == 200
