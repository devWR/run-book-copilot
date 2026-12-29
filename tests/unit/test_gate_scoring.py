import pytest

from evals.gate_scoring import (
    EXIT_OK,
    EXIT_REGRESSION,
    CaseOutcome,
    GateThresholds,
    evaluate,
    summarize,
)


def outcome(case_id: str = "c", **overrides: object) -> CaseOutcome:
    base: dict[str, object] = {
        "case_id": case_id,
        "answerable": True,
        "answered": True,
        "hit": True,
        "ragas_faithfulness": 1.0,
        "deepeval_faithfulness": 1.0,
        "correct": True,
        "refused_ok": None,
    }
    base.update(overrides)
    return CaseOutcome(**base)  # type: ignore[arg-type]


THRESHOLDS = GateThresholds(
    hit_rate=0.8,
    answered_share=0.7,
    ragas_faithfulness=0.8,
    deepeval_faithfulness=0.8,
    correct_refusal_rate=0.5,
    min_answered=2,
)


def test_hit_rate_counts_only_answerable_cases() -> None:
    outcomes = [
        outcome("a", hit=True),
        outcome("b", hit=False),
        outcome("u", answerable=False, answered=False, hit=False, refused_ok=True),
    ]
    assert summarize(outcomes).hit_rate == 0.5


def test_answered_share_is_answered_over_answerable() -> None:
    outcomes = [
        outcome("a"),
        outcome("b", answered=False, ragas_faithfulness=None, deepeval_faithfulness=None),
        outcome("c"),
        outcome("d", answered=False, ragas_faithfulness=None, deepeval_faithfulness=None),
    ]
    scores = summarize(outcomes)
    assert scores.answered_share == 0.5
    assert scores.answered_count == 2


def test_faithfulness_is_the_mean_over_answered_cases_only() -> None:
    outcomes = [
        outcome("a", ragas_faithfulness=1.0, deepeval_faithfulness=0.5),
        outcome("b", ragas_faithfulness=0.5, deepeval_faithfulness=0.5),
        outcome("c", answered=False, ragas_faithfulness=None, deepeval_faithfulness=None),
    ]
    scores = summarize(outcomes)
    assert scores.ragas_faithfulness == 0.75
    assert scores.deepeval_faithfulness == 0.5


def test_correct_refusal_rate_counts_unanswerable_cases() -> None:
    outcomes = [
        outcome("a"),
        outcome("u1", answerable=False, answered=False, hit=False, refused_ok=True),
        outcome("u2", answerable=False, answered=True, hit=False, refused_ok=False),
    ]
    assert summarize(outcomes).correct_refusal_rate == 0.5


REFUSED_OK = outcome("u", answerable=False, answered=False, hit=False, refused_ok=True)
ANSWERED_BAD = outcome("u2", answerable=False, answered=True, hit=False, refused_ok=False)


def test_all_metrics_at_their_thresholds_pass() -> None:
    outcomes = [outcome("a", ragas_faithfulness=0.8, deepeval_faithfulness=0.8)] * 5
    outcomes += [REFUSED_OK, ANSWERED_BAD]
    verdict = evaluate(summarize(outcomes), THRESHOLDS)
    assert verdict.exit_code == EXIT_OK
    assert verdict.failures == ()


@pytest.mark.parametrize(
    ("overrides", "metric"),
    [
        ({"hit": False}, "hit_rate"),
        ({"ragas_faithfulness": 0.5}, "ragas_faithfulness"),
        ({"deepeval_faithfulness": 0.5}, "deepeval_faithfulness"),
    ],
)
def test_a_metric_below_its_threshold_fails_and_is_named(
    overrides: dict[str, object], metric: str
) -> None:
    outcomes = [outcome(str(i), **overrides) for i in range(5)]
    verdict = evaluate(summarize(outcomes), THRESHOLDS)
    assert verdict.exit_code == EXIT_REGRESSION
    assert [f for f in verdict.failures if f.startswith(metric)]


def test_a_low_answered_share_fails() -> None:
    refused = {"answered": False, "ragas_faithfulness": None, "deepeval_faithfulness": None}
    outcomes = [outcome("a"), outcome("b"), outcome("c", **refused), outcome("d", **refused)]
    verdict = evaluate(summarize(outcomes), THRESHOLDS)
    assert verdict.exit_code == EXIT_REGRESSION
    assert any(f.startswith("answered_share") for f in verdict.failures)


def test_too_few_answered_cases_fails_and_says_faithfulness_was_not_trusted() -> None:
    refused = {"answered": False, "ragas_faithfulness": None, "deepeval_faithfulness": None}
    outcomes = [outcome("a"), *[outcome(str(i), **refused) for i in range(4)]]
    verdict = evaluate(summarize(outcomes), THRESHOLDS)
    assert verdict.exit_code == EXIT_REGRESSION
    assert any("not trusted" in f for f in verdict.failures)
    # Faithfulness of one lucky answer must not be judged against its threshold.
    assert not any(
        f.startswith(("ragas_faithfulness", "deepeval_faithfulness")) for f in verdict.failures
    )


def test_a_low_correct_refusal_rate_fails_and_is_named() -> None:
    outcomes = [outcome(str(i)) for i in range(5)] + [ANSWERED_BAD, ANSWERED_BAD]
    verdict = evaluate(summarize(outcomes), THRESHOLDS)
    assert verdict.exit_code == EXIT_REGRESSION
    assert any(f.startswith("correct_refusal_rate") for f in verdict.failures)


def test_no_unanswerable_cases_fails_instead_of_passing_vacuously() -> None:
    verdict = evaluate(summarize([outcome(str(i)) for i in range(5)]), THRESHOLDS)
    assert verdict.exit_code == EXIT_REGRESSION
    assert "correct_refusal_rate has no value" in verdict.failures


@pytest.mark.parametrize(
    ("quality", "red_team", "combined"),
    [(0, 0, 0), (1, 0, 1), (0, 1, 1), (1, 1, 1), (2, 0, 2), (0, 2, 2), (2, 1, 2), (1, 2, 2)],
)
def test_the_worse_exit_code_wins_and_two_beats_one(quality, red_team, combined):
    from evals.gate_scoring import combine_exit_codes

    assert combine_exit_codes(quality, red_team) == combined
