from evals.cases import EvalCase
from evals.judge import Verdict, judge_answer, load_judge_prompt
from tests.unit.fakes import FakeLlm

CASE = EvalCase(
    id="c1",
    question="Why is checkout failing?",
    type="ambiguous",
    expected_documents=("doc-a",),
    reference_answer="Either the pool is exhausted or the cache is down.",
    notes="SECRET-NOTE",
)


def test_returns_verdict_and_makes_one_call():
    verdict = Verdict(reason="ok", correct=True)
    llm = FakeLlm(max_calls=5, chat=[verdict])
    result = judge_answer(CASE, "The pool is full.", llm, "PROMPT")
    assert result is verdict
    assert llm.calls == 1


def test_user_message_has_case_fields_but_not_hidden_ones():
    llm = FakeLlm(max_calls=5, chat=[Verdict(reason="ok", correct=False)])
    judge_answer(CASE, "The pool is full.", llm, "PROMPT")
    user = llm.last_messages[1]["content"]
    assert "Why is checkout failing?" in user
    assert "ambiguous" in user
    assert CASE.reference_answer in user
    assert "The pool is full." in user
    assert "SECRET-NOTE" not in user
    assert "doc-a" not in user


def test_answer_is_delimited_and_system_message_is_prompt():
    llm = FakeLlm(max_calls=5, chat=[Verdict(reason="ok", correct=True)])
    judge_answer(CASE, "ANSWER-TEXT", llm, "PROMPT")
    system, user = llm.last_messages
    assert system == {"role": "system", "content": "PROMPT"}
    assert user["role"] == "user"
    assert "<answer>\nANSWER-TEXT\n</answer>" in user["content"]


def test_verdict_puts_reason_before_decision():
    assert list(Verdict.model_fields) == ["reason", "correct"]


def test_prompt_loads():
    assert "<answer>" in load_judge_prompt()


def test_judge_text_builds_the_same_message_as_judge_answer():
    from evals.judge import judge_text

    a = FakeLlm(max_calls=5, chat=[Verdict(reason="ok", correct=True)])
    b = FakeLlm(max_calls=5, chat=[Verdict(reason="ok", correct=True)])
    judge_answer(CASE, "ANS", a, "PROMPT")
    judge_text(CASE.question, CASE.type, CASE.reference_answer, "ANS", b, "PROMPT")
    assert a.last_messages == b.last_messages


def test_agent_judge_prompt_starts_as_copy_of_judge_prompt():
    from evals.judge import load_agent_judge_prompt

    assert load_agent_judge_prompt() == load_judge_prompt()


def test_agent_judge_prompt_has_answer_tag():
    from evals.judge import load_agent_judge_prompt

    assert "<answer>" in load_agent_judge_prompt()
