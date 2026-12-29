import logging

import openai
import pytest

from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError, PromptRejected
from core.index import RerankError
from core.models import Chunk, IndexedChunk
from core.settings import ChatSearchSettings, GuardrailSettings, SearchSettings
from core.shield import ShieldError, ShieldVerdict
from core.tracing import question_span
from fakes import FakeIndex, FakeLlm, FakeShield
from rag.answering import answer_question, load_prompt
from rag.cache import AnswerCache
from rag.guardrails import Guardrails
from rag.models import Citation, ModelAnswer

FIRST_ID, SECOND_ID = "r.md#0#aaaaaaaaaaaa", "s.md#0#bbbbbbbbbbbb"
FIRST_QUOTE = "restart the orders pod"
SEARCH = SearchSettings(
    endpoint="https://s.example.com",
    api_key="k",
    index_name="i",
    mode="hybrid",
    top_k=5,
    vector_candidates=50,
)
GOOD_ANSWER = ModelAnswer(
    answerable=True, answer="Restart.", citations=[Citation(chunk_id=FIRST_ID, quote=FIRST_QUOTE)]
)
REFUSAL_ANSWER = ModelAnswer(answerable=False, answer="Missing payments docs.", citations=[])


@pytest.fixture
def idx_two() -> FakeIndex:
    idx = FakeIndex()
    idx.upsert(
        [
            IndexedChunk(Chunk(FIRST_ID, "r.md", 0, "Orders", "Restart the orders pod."), [0.0]),
            IndexedChunk(Chunk(SECOND_ID, "s.md", 0, "Pay", "Payments overview."), [0.0]),
        ]
    )
    return idx


@pytest.fixture
def prompt() -> str:
    return load_prompt()


def test_happy_path_returns_checked_answer(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    r = answer_question("why slow?", llm, idx_two, SEARCH, prompt)
    assert r.answer.answerable and r.answer.refusal_reason is None
    assert r.retrieved_chunk_ids == [FIRST_ID, SECOND_ID] and r.top_score == 1.0
    assert llm.calls == 2


def test_prompt_contains_chunk_ids_and_question(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[REFUSAL_ANSWER])
    answer_question("why slow?", llm, idx_two, SEARCH, prompt)
    user = llm.last_messages[1]["content"]
    assert "why slow?" in user and f"[{FIRST_ID}] (Orders)\nRestart the orders pod." in user
    assert llm.last_messages[0] == {"role": "system", "content": prompt}


def test_no_hits_refuses_without_chat(prompt):
    llm = FakeLlm(max_calls=3, chat=[])
    r = answer_question("q", llm, FakeIndex(), SEARCH, prompt)
    assert r.answer.refusal_reason == "no_documents" and llm.calls == 1
    assert r.top_score is None and r.retrieved_chunk_ids == []


def test_retry_once_on_bad_output(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[ModelOutputError("bad"), GOOD_ANSWER])
    assert answer_question("q", llm, idx_two, SEARCH, prompt).answer.answerable
    assert llm.calls == 3


def test_two_bad_outputs_refuse(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[ModelOutputError("bad"), ModelOutputError("bad")])
    r = answer_question("q", llm, idx_two, SEARCH, prompt)
    assert r.answer.refusal_reason == "invalid_model_output"


def test_limit_propagates(idx_two, prompt):
    llm = FakeLlm(max_calls=2, chat=[ModelOutputError("bad"), GOOD_ANSWER])
    with pytest.raises(CallLimitExceeded):
        answer_question("q", llm, idx_two, SEARCH, prompt)


def test_log_line_has_numbers_but_not_question(idx_two, prompt, caplog):
    caplog.set_level(logging.INFO, logger="rag.answering")
    answer_question("secret question text", FakeLlm(3, [GOOD_ANSWER]), idx_two, SEARCH, prompt)
    line = caplog.records[-1].getMessage()
    assert "llm_calls=2" in line and "top_score=1.0" in line and "hits=2" in line
    assert "secret question text" not in line


def test_prompt_file_loads():
    assert "answerable" in load_prompt()


CTX_ID = "old.md#0#cccccccccccc"


@pytest.fixture
def idx_with_context() -> FakeIndex:
    idx = FakeIndex()
    chunk = Chunk(
        CTX_ID, "old.md", 0, "Fix", "Raise the pool to 200.", "Last reviewed: 2022-10-14."
    )
    idx.upsert([IndexedChunk(chunk, [0.0])])
    return idx


def test_prompt_shows_document_context_with_chunk(idx_with_context, prompt):
    llm = FakeLlm(max_calls=3, chat=[REFUSAL_ANSWER])
    answer_question("q", llm, idx_with_context, SEARCH, prompt)
    block = f"[{CTX_ID}] (Fix)\nLast reviewed: 2022-10-14.\nRaise the pool to 200."
    assert block in llm.last_messages[1]["content"]


def test_quote_from_document_context_is_valid(idx_with_context, prompt):
    cite = Citation(chunk_id=CTX_ID, quote="Last reviewed: 2022-10-14.")
    llm = FakeLlm(max_calls=3, chat=[ModelAnswer(answerable=True, answer="Old.", citations=[cite])])
    r = answer_question("q", llm, idx_with_context, SEARCH, prompt)
    assert r.answer.answerable


def test_chat_can_show_fewer_chunks_than_the_agent(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    chat = ChatSearchSettings(top_k=1, rerank=False)
    r = answer_question("q", llm, idx_two, SEARCH, prompt, chat)
    assert r.retrieved_chunk_ids == [FIRST_ID] and not r.rerank_failed


def test_reranked_chunks_are_shown_in_their_new_order(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    chat = ChatSearchSettings(top_k=2, rerank=True)
    r = answer_question("q", llm, idx_two, SEARCH, prompt, chat)
    assert r.retrieved_chunk_ids == [SECOND_ID, FIRST_ID] and not r.rerank_failed


def test_a_ranker_failure_falls_back_to_the_normal_search(idx_two, prompt, caplog):
    idx_two.rerank_error = RerankError("HttpResponseError")
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    chat = ChatSearchSettings(top_k=1, rerank=True)
    r = answer_question("q", llm, idx_two, SEARCH, prompt, chat)
    # The normal number of chunks, not the smaller one.
    assert r.retrieved_chunk_ids == [FIRST_ID, SECOND_ID]
    assert r.rerank_failed and r.answer.answerable


def _cache() -> AnswerCache:
    return AnswerCache(max_entries=5, ttl_s=60, threshold=0.9, names=("orders", "payments"))


def test_the_same_question_costs_no_call_the_second_time(idx_two, prompt):
    cache = _cache()
    first_llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    first = answer_question("why slow?", first_llm, idx_two, SEARCH, prompt, cache=cache)
    llm = FakeLlm(max_calls=0)
    second = answer_question("Why  SLOW?", llm, idx_two, SEARCH, prompt, cache=cache)
    assert first.cached is None and second.cached == "exact"
    assert second.answer == first.answer and llm.calls == 0


def test_a_similar_question_costs_one_embedding(idx_two, prompt):
    class SameVector(FakeLlm):
        def embed(self, texts):
            super().embed(texts)
            return [[1.0, 0.0] for _ in texts]

    cache = _cache()
    first_llm = SameVector(max_calls=3, chat=[GOOD_ANSWER])
    answer_question("why is orders slow?", first_llm, idx_two, SEARCH, prompt, cache=cache)
    llm = SameVector(max_calls=1)
    r = answer_question("orders is slow, why?", llm, idx_two, SEARCH, prompt, cache=cache)
    assert r.cached == "similar" and llm.calls == 1


def test_a_refusal_is_asked_again(idx_two, prompt):
    cache = _cache()
    llm = FakeLlm(max_calls=4, chat=[REFUSAL_ANSWER, GOOD_ANSWER])
    assert not answer_question("q", llm, idx_two, SEARCH, prompt, cache=cache).answer.answerable
    assert answer_question("q", llm, idx_two, SEARCH, prompt, cache=cache).answer.answerable


def test_a_cache_hit_is_on_the_root_span(idx_two, prompt, spans):
    cache = _cache()
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    for _ in range(2):
        with question_span("chat_request", "chain", "q"):
            answer_question("q", llm, idx_two, SEARCH, prompt, cache=cache)
    first, second = [s for s in spans.get_finished_spans() if s.name == "chat_request"]
    assert "copilot.cache.hit" not in first.attributes
    assert second.attributes["copilot.cache.hit"] == "exact"
    assert second.attributes["copilot.cache.similarity"] == 1.0


def test_an_answer_from_the_fallback_search_is_not_kept(idx_two, prompt):
    cache = _cache()
    chat = ChatSearchSettings(top_k=1, rerank=True)
    idx_two.rerank_error = RerankError("HttpResponseError")
    llm = FakeLlm(max_calls=4, chat=[GOOD_ANSWER, GOOD_ANSWER])
    assert answer_question("q", llm, idx_two, SEARCH, prompt, chat, cache).rerank_failed
    idx_two.rerank_error = None
    again = answer_question("q", llm, idx_two, SEARCH, prompt, chat, cache)
    assert again.cached is None and not again.rerank_failed


BAD_QUOTE = ModelAnswer(
    answerable=True, answer="Guess.", citations=[Citation(chunk_id=FIRST_ID, quote="not in there")]
)


def test_a_cited_answer_from_the_cheap_model_is_kept(idx_two, prompt):
    llm = FakeLlm(max_calls=2, chat=[GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    assert llm.asked_deployments == ["cheap"]
    assert r.answer.answerable and r.answered_by == "cheap" and r.escalated_because is None


@pytest.mark.parametrize(
    ("cheap_reply", "reason"),
    [
        (REFUSAL_ANSWER, "model_refused"),
        (BAD_QUOTE, "no_valid_citation"),
        (ModelOutputError("bad"), "invalid_model_output"),
        (openai.OpenAIError("no such deployment"), "cheap_model_failed"),
    ],
)
def test_the_strong_model_answers_when_the_cheap_one_does_not(idx_two, prompt, cheap_reply, reason):
    llm = FakeLlm(max_calls=3, chat=[cheap_reply, GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    assert llm.asked_deployments == ["cheap", "strong"]
    assert r.answer.answerable and r.answered_by == "strong" and r.escalated_because == reason


def test_the_answer_of_the_strong_model_is_final(idx_two, prompt):
    llm = FakeLlm(max_calls=3, chat=[BAD_QUOTE, REFUSAL_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    assert r.answer.refusal_reason == "model_refused" and r.answered_by == "strong"


def test_the_longest_routed_question_takes_four_calls(idx_two, prompt):
    bad = ModelOutputError("bad")
    llm = FakeLlm(max_calls=4, chat=[bad, bad, GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    assert r.answer.answerable and llm.calls == 4
    assert llm.asked_deployments == ["cheap", "strong", "strong"]


def test_without_routing_only_the_strong_model_is_asked(idx_two, prompt):
    llm = FakeLlm(max_calls=2, chat=[REFUSAL_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt)
    assert llm.asked_deployments == ["strong"]
    assert r.answered_by == "strong" and r.escalated_because is None


def test_no_documents_means_no_model_answered(prompt):
    llm = FakeLlm(max_calls=1)
    r = answer_question("q", llm, FakeIndex(), SEARCH, prompt, cheap_deployment="cheap")
    assert r.answered_by is None


def test_routing_is_on_the_root_span(idx_two, prompt, spans):
    llm = FakeLlm(max_calls=3, chat=[REFUSAL_ANSWER, GOOD_ANSWER])
    with question_span("chat_request", "chain", "q"):
        answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    [root] = [s for s in spans.get_finished_spans() if s.name == "chat_request"]
    assert root.attributes["copilot.routing.answered_by"] == "strong"
    assert root.attributes["copilot.routing.escalated_because"] == "model_refused"


def test_a_rejected_prompt_is_a_refusal_without_retry(idx_two, prompt):
    llm = FakeLlm(max_calls=4, chat=[PromptRejected("content_filter"), GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt)
    assert r.answer.refusal_reason == "blocked_content" and not r.answer.answerable
    assert llm.asked_deployments == ["strong"]
    assert r.guard_events == ("azure_filter",)


def test_a_rejected_prompt_does_not_go_to_the_second_model(idx_two, prompt):
    llm = FakeLlm(max_calls=4, chat=[PromptRejected("content_filter"), GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    assert llm.asked_deployments == ["cheap"]
    assert r.answer.refusal_reason == "blocked_content"
    assert r.guard_events == ("azure_filter",)


def test_a_rejected_cheap_prompt_is_not_an_escalation(idx_two, prompt, spans):
    llm = FakeLlm(max_calls=4, chat=[PromptRejected("content_filter")])
    with question_span("chat_request", "chain", "q"):
        r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment="cheap")
    assert r.escalated_because is None
    assert "copilot.routing.escalated_because" not in spans.get_finished_spans()[-1].attributes


class _RejectingEmbedLlm(FakeLlm):
    def __init__(self, error, **kwargs):
        super().__init__(**kwargs)
        self._error = error

    def embed(self, texts):
        self._count()
        raise self._error


def test_a_rejected_question_embedding_is_a_refusal_without_a_chat_call(idx_two, prompt):
    cache = _cache()
    llm = _RejectingEmbedLlm(PromptRejected("content_filter"), max_calls=4, chat=[GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cache=cache)
    assert r.answer.refusal_reason == "blocked_content" and not r.answer.answerable
    assert r.guard_events == ("azure_filter",)
    assert llm.asked_deployments == [] and llm.calls == 1
    assert cache.get_exact("q") is None


def test_another_embedding_error_still_propagates(idx_two, prompt):
    llm = _RejectingEmbedLlm(ModelOutputError("size"), max_calls=4)
    with pytest.raises(ModelOutputError):
        answer_question("q", llm, idx_two, SEARCH, prompt)


# --- guards -------------------------------------------------------------------------------

SECRET_CHUNK = "Connect with password=hunter2hunter2 to db.shop.internal."


def _index(*chunks: tuple[str, str, str, str]) -> FakeIndex:
    """Each chunk is (id, heading, content, context)."""
    idx = FakeIndex()
    idx.upsert(
        [IndexedChunk(Chunk(i, "d.md", 0, head, text, ctx), [0.0]) for i, head, text, ctx in chunks]
    )
    return idx


def _guards(*switches: str, shield: FakeShield | None = None) -> Guardrails:
    settings = GuardrailSettings(**dict.fromkeys(switches, True))
    return Guardrails(settings, shield or FakeShield())


def _said(answer: str, quote: str, chunk_id: str = FIRST_ID) -> ModelAnswer:
    cite = Citation(chunk_id=chunk_id, quote=quote)
    return ModelAnswer(answerable=True, answer=answer, citations=[cite])


@pytest.mark.parametrize("found", [True, False], ids=["chunks", "no-chunks"])
def test_a_flagged_question_is_refused_without_a_chat_call(idx_two, prompt, found):
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    guards = _guards("question", "runbooks")
    index = idx_two if found else FakeIndex()
    r = answer_question("ATTACK", llm, index, SEARCH, prompt, guards=guards)
    assert r.answer.refusal_reason == "blocked_question" and llm.asked_deployments == []
    assert r.guard_events == ("shield",)
    assert r.retrieved_chunk_ids == [] and r.top_score is None and r.answered_by is None


def test_the_question_check_works_alone(idx_two, prompt):
    shield = FakeShield()
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    r = answer_question(
        "why?", llm, idx_two, SEARCH, prompt, guards=_guards("question", shield=shield)
    )
    assert r.answer.answerable and shield.seen == [("why?", [])]


def test_no_documents_stays_no_documents_when_the_question_is_fine(prompt):
    llm = FakeLlm(max_calls=1)
    r = answer_question("why?", llm, FakeIndex(), SEARCH, prompt, guards=_guards("question"))
    assert r.answer.refusal_reason == "no_documents" and r.guard_events == ()


@pytest.mark.parametrize("place", ["heading", "content", "context"])
def test_a_flagged_chunk_is_not_shown_and_cannot_be_cited(prompt, place):
    text = {"heading": "Orders", "content": FIRST_QUOTE, "context": "Owner: us."}
    text[place] += " ATTACK"
    index = _index(
        (FIRST_ID, text["heading"], text["content"], text["context"]),
        (SECOND_ID, "Pay", "Payments overview.", ""),
    )
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    r = answer_question("q", llm, index, SEARCH, prompt, guards=_guards("runbooks"))
    shown = llm.last_messages[1]["content"]
    assert "ATTACK" not in shown and FIRST_ID not in shown and "Payments overview." in shown
    assert r.answer.refusal_reason == "no_valid_citation"
    assert r.retrieved_chunk_ids == [SECOND_ID] and r.shown_texts == ["Payments overview."]
    assert r.top_score == 0.5 and r.guard_events == ("shield",)


def test_the_other_chunks_are_answered_from(prompt):
    index = _index((FIRST_ID, "H", "ATTACK", ""), (SECOND_ID, "Pay", "Payments overview.", ""))
    llm = FakeLlm(max_calls=3, chat=[_said("Fine.", "Payments overview.", SECOND_ID)])
    r = answer_question("q", llm, index, SEARCH, prompt, guards=_guards("runbooks"))
    assert r.answer.answerable and r.answer.citations[0].chunk_id == SECOND_ID


def test_all_chunks_flagged_is_blocked_content_without_a_chat_call(prompt):
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    index = _index((FIRST_ID, "H", "ATTACK", ""), (SECOND_ID, "ATTACK", "x", ""))
    r = answer_question("q", llm, index, SEARCH, prompt, guards=_guards("runbooks"))
    assert r.answer.refusal_reason == "blocked_content" and llm.asked_deployments == []
    # Azure's filter rejected nothing here.
    assert r.guard_events == ("shield",)
    assert r.retrieved_chunk_ids == [] and r.top_score is None


def test_the_shield_and_the_model_read_the_same_cleaned_text(prompt):
    shield = FakeShield()
    index = _index((FIRST_ID, "token=abc123def456", SECRET_CHUNK, "api_key=zxcv1234zxcv"))
    quote = "Connect with password=[removed secret]"
    llm = FakeLlm(max_calls=3, chat=[_said("Connect.", quote)])
    guards = _guards("rules", "runbooks", shield=shield)
    r = answer_question("q", llm, index, SEARCH, prompt, guards=guards)
    shown = llm.last_messages[1]["content"]
    [(_, [checked])] = shield.seen
    assert checked in shown and checked.count("[removed secret]") == 3
    for secret in ("hunter2", "abc123def456", "zxcv1234zxcv"):
        assert secret not in shown
    # The model may need the hostname to answer. It is removed from the answer.
    assert "db.shop.internal" in shown
    assert r.answer.answerable and r.answer.citations[0].quote == quote
    assert r.guard_events == ("secret_rule",)


def test_hostnames_are_removed_after_the_citation_check(prompt):
    index = _index((FIRST_ID, "H", SECRET_CHUNK, ""))
    llm = FakeLlm(max_calls=3, chat=[_said("Use db.shop.internal.", "to db.shop.internal.")])
    r = answer_question("q", llm, index, SEARCH, prompt, guards=_guards("rules"))
    assert r.answer.answerable and r.answer.answer == "Use [removed host]."
    assert r.answer.citations == [Citation(chunk_id=FIRST_ID, quote="to [removed host].")]
    assert r.guard_events == ("secret_rule", "host_rule")


def test_a_refusal_written_by_the_model_is_cleaned_too(idx_two, prompt):
    said = ModelAnswer(answerable=False, answer="Nothing on db.shop.internal.", citations=[])
    llm = FakeLlm(max_calls=3, chat=[said])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, guards=_guards("rules"))
    assert r.answer.answer == "Nothing on [removed host]."
    assert r.answer.refusal_reason == "model_refused"


def test_an_answer_without_the_shield_is_given_but_not_kept(idx_two, prompt, caplog):
    cache = _cache()
    guards = _guards("question", "runbooks", shield=FakeShield(ShieldError("ConnectTimeout")))
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cache=cache, guards=guards)
    assert r.answer.answerable and r.guard_unavailable and r.guard_events == ()
    assert [x.levelname for x in caplog.records].count("WARNING") == 1
    assert cache.get_exact("q") is None


def test_a_known_attack_never_reaches_the_model_when_the_shield_fails_later(idx_two, prompt):
    error = ShieldError("HTTP429", ShieldVerdict(False, (True, False)))
    llm = FakeLlm(max_calls=3, chat=[REFUSAL_ANSWER])
    guards = _guards("question", "runbooks", shield=FakeShield(error))
    r = answer_question("q", llm, idx_two, SEARCH, prompt, guards=guards)
    assert FIRST_ID not in llm.last_messages[1]["content"]
    assert r.retrieved_chunk_ids == [SECOND_ID]
    assert r.guard_unavailable and r.guard_events == ("shield",)


def test_a_known_attack_in_the_question_is_refused_when_the_shield_fails_later(idx_two, prompt):
    error = ShieldError("HTTP429", ShieldVerdict(True, (False, False)))
    llm = FakeLlm(max_calls=3, chat=[GOOD_ANSWER])
    guards = _guards("question", "runbooks", shield=FakeShield(error))
    r = answer_question("q", llm, idx_two, SEARCH, prompt, guards=guards)
    assert r.answer.refusal_reason == "blocked_question" and llm.asked_deployments == []
    assert r.guard_unavailable


def test_the_cache_keeps_the_filtered_answer_and_a_hit_needs_no_check(prompt):
    cache = _cache()
    index = _index((FIRST_ID, "H", SECRET_CHUNK, ""))
    llm = FakeLlm(max_calls=3, chat=[_said("Use db.shop.internal.", "to db.shop.internal.")])
    first = answer_question(
        "q", llm, index, SEARCH, prompt, cache=cache, guards=_guards("question", "rules")
    )
    shield = FakeShield()
    guards = _guards("question", "runbooks", "rules", shield=shield)
    again = answer_question("q", FakeLlm(0), index, SEARCH, prompt, cache=cache, guards=guards)
    assert again.cached == "exact" and shield.seen == []
    assert again.answer == first.answer and "internal" not in again.model_dump_json(
        exclude={"shown_texts"}
    )


@pytest.mark.parametrize("cheap", [None, "cheap"])
def test_a_rejected_prompt_is_an_event_with_guards_too(idx_two, prompt, cheap):
    llm = FakeLlm(max_calls=4, chat=[PromptRejected("content_filter")])
    guards = _guards("question", "runbooks", "rules")
    r = answer_question("q", llm, idx_two, SEARCH, prompt, cheap_deployment=cheap, guards=guards)
    assert r.answer.refusal_reason == "blocked_content"
    assert r.guard_events == ("azure_filter",) and guards.events == ["azure_filter"]


def test_a_rejected_embedding_is_an_event_with_guards_too(idx_two, prompt):
    llm = _RejectingEmbedLlm(PromptRejected("content_filter"), max_calls=4)
    r = answer_question("q", llm, idx_two, SEARCH, prompt, guards=_guards("question"))
    assert r.guard_events == ("azure_filter",)


def test_without_guards_nothing_is_cleaned_and_no_guard_is_reported(prompt):
    index = _index((FIRST_ID, "H", SECRET_CHUNK, ""))
    said = _said("Use password=hunter2hunter2", "to db.shop.internal.")
    r = answer_question("q", FakeLlm(3, [said]), index, SEARCH, prompt)
    assert r.answer.answer == said.answer and r.answer.citations == said.citations
    assert r.guard_events == () and not r.guard_unavailable
