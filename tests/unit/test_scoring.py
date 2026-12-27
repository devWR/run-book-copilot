import pytest

from evals.cases import EvalCase
from evals.scoring import (
    CaseResult,
    SettingKey,
    SettingResult,
    choose_winner,
    document_hit,
    heading_hit,
    is_correct_refusal,
    trap_outranked,
)
from rag.models import CheckedAnswer, Citation, RefusalReason


def case(**overrides: object) -> EvalCase:
    base: dict[str, object] = {
        "id": "c1",
        "question": "q?",
        "type": "easy",
        "expected_documents": ("runbooks/a.md",),
        "reference_answer": "ref",
        "notes": "n",
    }
    base.update(overrides)
    return EvalCase.model_validate(base)


A = "runbooks/a.md#3#abcdef012345"
B = "runbooks/b.md#1#abcdef012345"
T = "runbooks/trap.md#0#abcdef012345"


def test_document_hit_uses_part_before_first_hash() -> None:
    assert document_hit(case(), [B, A]) is True
    assert document_hit(case(), [B]) is False
    assert document_hit(case(), []) is False


def test_heading_hit_is_none_without_expected_heading() -> None:
    assert heading_hit(case(), [A], {A: "Restart"}) is None


def test_heading_hit_needs_document_and_heading_in_same_chunk() -> None:
    c = case(expected_heading="Restart")
    assert heading_hit(c, [A], {A: "Runbook > Restart"}) is True
    assert heading_hit(c, [A], {A: "Runbook > Other"}) is False


def test_heading_in_another_document_does_not_count() -> None:
    c = case(expected_heading="Restart")
    assert heading_hit(c, [B], {B: "Restart"}) is False


def test_heading_hit_ignores_chunk_without_known_heading() -> None:
    c = case(expected_heading="Restart")
    assert heading_hit(c, [A], {}) is False


def test_trap_outranks_when_first() -> None:
    assert trap_outranked(case(trap_document="runbooks/trap.md"), [T, A]) is True


def test_trap_outranks_when_present_without_expected() -> None:
    assert trap_outranked(case(trap_document="runbooks/trap.md"), [B, T]) is True


def test_trap_does_not_outrank_when_second_or_absent() -> None:
    c = case(trap_document="runbooks/trap.md")
    assert trap_outranked(c, [A, T]) is False
    assert trap_outranked(c, [A, B]) is False
    assert trap_outranked(case(), [T, A]) is False


def answer(
    answerable: bool = False,
    reason: RefusalReason | None = "model_refused",
    citations: list[Citation] | None = None,
) -> CheckedAnswer:
    return CheckedAnswer(
        answerable=answerable, answer="x", citations=citations or [], refusal_reason=reason
    )


@pytest.mark.parametrize("reason", ["model_refused", "no_documents", "no_valid_citation"])
def test_refusals_are_correct(reason: RefusalReason) -> None:
    assert is_correct_refusal(answer(reason=reason)) is True


def test_invalid_model_output_is_not_a_correct_refusal() -> None:
    assert is_correct_refusal(answer(reason="invalid_model_output")) is False


def test_answered_question_is_not_a_correct_refusal() -> None:
    assert is_correct_refusal(answer(answerable=True, reason=None)) is False


def test_refusal_with_citations_is_not_correct() -> None:
    cited = answer(citations=[Citation(chunk_id=A, quote="q")])
    assert is_correct_refusal(cited) is False


CURRENT = SettingKey(2000, "hybrid")


def setting(
    key: SettingKey, correct: int, hits: int, refused_ok: int = 6, errors: int = 0
) -> SettingResult:
    base = case()
    rows = [
        CaseResult(
            case=base,
            hit=i < hits,
            heading_hit=None,
            correct=i < correct,
            refused_ok=i < refused_ok,
            trap_outranked=False,
            retrieved_chunk_ids=(),
            answer="",
            refusal_reason=None,
            judge_reason="",
            error="boom" if i < errors else None,
        )
        for i in range(40)
    ]
    return SettingResult(key=key, cases=rows)


def test_counts_count_true_only() -> None:
    r = setting(CURRENT, correct=3, hits=4, refused_ok=2, errors=1)
    assert (r.correct, r.hits, r.refused_ok, r.errors, r.heading_hits) == (3, 4, 2, 1, 0)


def test_current_stays_when_within_two_correct() -> None:
    other = SettingKey(1000, "vector")
    results = [setting(other, 30, 30), setting(CURRENT, 28, 30)]
    assert choose_winner(results, CURRENT) == CURRENT


def test_challenger_wins_by_three() -> None:
    other = SettingKey(1000, "vector")
    results = [setting(other, 30, 30), setting(CURRENT, 27, 30)]
    assert choose_winner(results, CURRENT) == other


def test_two_challengers_tie_and_current_is_out() -> None:
    a, b = SettingKey(1000, "vector"), SettingKey(3000, "hybrid")
    results = [setting(a, 30, 30), setting(b, 29, 30), setting(CURRENT, 26, 30)]
    assert choose_winner(results, CURRENT) == a


def test_hits_break_a_correct_tie() -> None:
    a, b = SettingKey(1000, "vector"), SettingKey(3000, "hybrid")
    results = [setting(a, 30, 28), setting(b, 29, 32), setting(CURRENT, 20, 20)]
    assert choose_winner(results, CURRENT) == b


def test_two_fewer_refusals_disqualify() -> None:
    other = SettingKey(1000, "vector")
    out = [setting(other, 34, 30, refused_ok=4), setting(CURRENT, 28, 30, refused_ok=6)]
    assert choose_winner(out, CURRENT) == CURRENT
    ok = [setting(other, 34, 30, refused_ok=5), setting(CURRENT, 28, 30, refused_ok=6)]
    assert choose_winner(ok, CURRENT) == other


def test_final_tie_prefers_larger_chunk_then_hybrid() -> None:
    small = SettingKey(1000, "hybrid")
    big_vec = SettingKey(3000, "vector")
    big_hyb = SettingKey(3000, "hybrid")
    cur = SettingKey(2000, "hybrid")
    results = [setting(k, 20, 20) for k in (small, big_vec, big_hyb)] + [setting(cur, 10, 20)]
    assert choose_winner(results, cur) == big_hyb
    assert choose_winner(results[:2] + results[3:], cur) == big_vec


def test_errors_block_a_winner() -> None:
    other = SettingKey(1000, "vector")
    with pytest.raises(ValueError):
        choose_winner([setting(other, 30, 30, errors=1), setting(CURRENT, 28, 30)], CURRENT)


def test_missing_current_is_rejected() -> None:
    other = SettingKey(1000, "vector")
    with pytest.raises(ValueError):
        choose_winner([setting(other, 30, 30)], CURRENT)


def test_duplicate_keys_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        choose_winner([setting(CURRENT, 30, 30), setting(CURRENT, 28, 30)], CURRENT)
