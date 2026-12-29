"""Pure scoring and pass/fail logic of the eval gate. No model calls, no I/O."""

from dataclasses import dataclass
from statistics import fmean

EXIT_OK = 0
EXIT_REGRESSION = 1
# Not produced here: the runner returns it when a run did not finish, so a broken run
# is never mistaken for a score regression.
EXIT_INCOMPLETE = 2


def combine_exit_codes(quality: int, red_team: int) -> int:
    """An unfinished part outranks a failed one: a score of a part that did not finish is not
    trusted, and so the other part's failure is not the whole story."""
    return max(quality, red_team)


@dataclass(frozen=True)
class CaseOutcome:
    case_id: str
    answerable: bool
    # False when the final answer is a refusal, including one made from an invalid citation.
    answered: bool
    hit: bool
    ragas_faithfulness: float | None
    deepeval_faithfulness: float | None
    correct: bool | None
    refused_ok: bool | None


@dataclass(frozen=True)
class GateThresholds:
    hit_rate: float
    answered_share: float
    ragas_faithfulness: float
    deepeval_faithfulness: float
    # A looser prompt shows up first as answers to unanswerable questions: the faithfulness
    # judges did not catch it in the break-it demo, this metric did.
    correct_refusal_rate: float
    # Below this many answers, a faithfulness mean says too little to compare with a threshold.
    min_answered: int


@dataclass(frozen=True)
class GateScores:
    hit_rate: float
    answered_share: float
    answered_count: int
    ragas_faithfulness: float | None
    deepeval_faithfulness: float | None
    correct_refusal_rate: float | None
    # Reported, never gated.
    correctness: float | None


@dataclass(frozen=True)
class Verdict:
    exit_code: int
    failures: tuple[str, ...]


def _share(flags: list[bool]) -> float | None:
    return sum(flags) / len(flags) if flags else None


def _mean(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    return fmean(present) if present else None


def summarize(outcomes: list[CaseOutcome]) -> GateScores:
    answerable = [o for o in outcomes if o.answerable]
    answered = [o for o in answerable if o.answered]
    unanswerable = [o for o in outcomes if not o.answerable]
    return GateScores(
        hit_rate=_share([o.hit for o in answerable]) or 0.0,
        answered_share=len(answered) / len(answerable) if answerable else 0.0,
        answered_count=len(answered),
        ragas_faithfulness=_mean([o.ragas_faithfulness for o in answered]),
        deepeval_faithfulness=_mean([o.deepeval_faithfulness for o in answered]),
        correctness=_share([o.correct for o in answerable if o.correct is not None]),
        correct_refusal_rate=_share(
            [o.refused_ok for o in unanswerable if o.refused_ok is not None]
        ),
    )


def _below(name: str, value: float, threshold: float) -> str | None:
    return f"{name} {value:.3f} is below {threshold:.3f}" if value < threshold else None


def evaluate(scores: GateScores, thresholds: GateThresholds) -> Verdict:
    checks: list[str | None] = [
        _below("hit_rate", scores.hit_rate, thresholds.hit_rate),
        _below("answered_share", scores.answered_share, thresholds.answered_share),
    ]
    if scores.correct_refusal_rate is None:
        checks.append("correct_refusal_rate has no value")
    else:
        checks.append(
            _below(
                "correct_refusal_rate", scores.correct_refusal_rate, thresholds.correct_refusal_rate
            )
        )
    if scores.answered_count < thresholds.min_answered:
        checks.append(
            f"faithfulness not trusted: {scores.answered_count} answered, "
            f"at least {thresholds.min_answered} needed"
        )
    else:
        for name, value, threshold in (
            ("ragas_faithfulness", scores.ragas_faithfulness, thresholds.ragas_faithfulness),
            (
                "deepeval_faithfulness",
                scores.deepeval_faithfulness,
                thresholds.deepeval_faithfulness,
            ),
        ):
            if value is None:
                checks.append(f"{name} has no value")
            else:
                checks.append(_below(name, value, threshold))
    failures = tuple(c for c in checks if c is not None)
    return Verdict(EXIT_REGRESSION if failures else EXIT_OK, failures)
