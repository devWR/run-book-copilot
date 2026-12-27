import logging

import pytest

from adapters.azure.llm_client import CallLimitExceeded, ModelOutputError
from core.models import Chunk, IndexedChunk
from core.settings import SearchSettings
from fakes import FakeIndex, FakeLlm
from rag.answering import answer_question, load_prompt
from rag.models import Citation, ModelAnswer

FIRST_ID, SECOND_ID = "r.md#0#aaaaaaaaaaaa", "s.md#0#bbbbbbbbbbbb"
FIRST_QUOTE = "restart the orders pod"
SEARCH = SearchSettings(
    endpoint="https://s.example.com", api_key="k", index_name="i", mode="hybrid", top_k=5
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
