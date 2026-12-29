"""Decides which traces are worth a look."""

import random
from collections.abc import Sequence, Set

from pydantic import BaseModel, ConfigDict

from evals.feedback.traces import FeedbackTrace

EVAL_ENVIRONMENT = "eval"


class Picked(BaseModel):
    model_config = ConfigDict(frozen=True)

    trace_id: str
    flagged: bool
    random: bool


def normalise_question(text: str) -> str:
    return " ".join(text.casefold().split())


def is_flagged(trace: FeedbackTrace) -> bool:
    # Invalid model output is one of the refusal reasons.
    return (
        trace.error is not None
        or trace.refusal_reason is not None
        or trace.stop_reason not in (None, "answered")
    )


def candidates(
    traces: Sequence[FeedbackTrace], *, reviewed: Set[str], known_questions: Set[str]
) -> list[FeedbackTrace]:
    """The traces that are not skipped, newest first."""
    known = {normalise_question(q) for q in known_questions}
    kept = [
        t
        for t in traces
        if t.environment != EVAL_ENVIRONMENT
        and t.trace_id not in reviewed
        and normalise_question(t.question) not in known
    ]
    return sorted(kept, key=lambda t: (t.started_at, t.trace_id), reverse=True)


def pick(
    traces: Sequence[FeedbackTrace],
    *,
    reviewed: Set[str],
    known_questions: Set[str],
    flagged_max: int,
    random_size: int,
    seed: int,
) -> list[Picked]:
    # Sorted, so the seed alone decides the sample and not the order the traces arrived in.
    pool = candidates(traces, reviewed=reviewed, known_questions=known_questions)
    ids = [t.trace_id for t in pool]
    flagged = [t.trace_id for t in pool if is_flagged(t)][:flagged_max]
    # Drawn from the whole pool: without the flagged ones the failure rate would be too low.
    drawn = set(random.Random(seed).sample(ids, min(random_size, len(ids))))
    order = [*flagged, *(i for i in ids if i in drawn and i not in flagged)]
    return [Picked(trace_id=i, flagged=i in flagged, random=i in drawn) for i in order]
